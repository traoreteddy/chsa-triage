"""Application FastAPI. En production : uvicorn chsa_triage.api.application:creer --factory"""

import hmac
import logging
import time
import uuid
from collections import Counter as Compteur
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

from ..data.identifiants import anonymiser
from .audit import Journal
from .modele import ClientModele, ModeleIndisponible
from .reglages import Reglages
from .regles import VERSION_REGLES, questions_utiles, signes_alerte
from .schemas import Decision, Demande, ReponseQuestionnaire, ReponseTriage

logger = logging.getLogger(__name__)
PAGE = Path(__file__).parent / "demo.html"


class Limiteur:
    """Fenêtre glissante d'une minute, par client."""

    def __init__(self, maximum: int) -> None:
        self.maximum = maximum
        self.passages: dict[str, deque[float]] = defaultdict(deque)

    def autorise(self, client: str) -> bool:
        maintenant, file = time.monotonic(), self.passages[client]
        while file and maintenant - file[0] > 60:
            file.popleft()
        if len(file) >= self.maximum:
            return False
        file.append(maintenant)
        return True


def masquer(d: Demande) -> tuple[Demande, dict[str, int]]:
    """Retire les identifiants directs avant l'appel du modèle et l'écriture au journal."""
    compte: Compteur[str] = Compteur()
    propre = d.model_copy(
        update={"symptomes": anonymiser(d.symptomes, compte), "antecedents": anonymiser(d.antecedents, compte)}
    )
    return propre, dict(+compte)


def creer(reglages: Reglages | None = None, transport: Any = None) -> FastAPI:
    r = reglages or Reglages.lire()
    journal = Journal(r.journal)
    client = ClientModele(r.url_vllm, r.cle_vllm, r.modele, r.delai_modele_s, transport)
    limiteur = Limiteur(r.requetes_par_minute)
    registre = CollectorRegistry()
    triages = Counter("chsa_triages_total", "Triages rendus", ["niveau", "origine"], registry=registre)
    releves = Counter("chsa_niveaux_releves_total", "Niveaux relevés par une règle", registry=registre)
    pannes = Counter("chsa_modele_indisponible_total", "Appels du modèle en échec", registry=registre)
    decisions = Counter("chsa_decisions_total", "Décisions des soignants", ["accord"], registry=registre)
    duree = Histogram(
        "chsa_requete_secondes",
        "Durée des requêtes",
        ["route", "code"],
        registry=registre,
        buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30),
    )

    @asynccontextmanager
    async def cycle(_: FastAPI) -> AsyncIterator[None]:
        journal.ecrire("demarrage", str(uuid.uuid4()), {"modele": r.version_modele, "regles": VERSION_REGLES})
        yield
        await client.fermer()

    app = FastAPI(
        title="CHSA Triage",
        version="0.4.0",
        description="Prototype de recherche : ne pas utiliser pour soigner.",
        lifespan=cycle,
        docs_url="/docs" if r.documentation else None,
        redoc_url=None,
        openapi_url="/openapi.json" if r.documentation else None,
    )

    @app.middleware("http")
    async def mesurer(requete: Request, suite: Any) -> Response:
        debut = time.perf_counter()
        reponse = await suite(requete)
        route = getattr(requete.scope.get("route"), "path", "inconnue")
        duree.labels(route, reponse.status_code).observe(time.perf_counter() - debut)
        reponse.headers["X-Content-Type-Options"] = "nosniff"
        reponse.headers["Cache-Control"] = "no-store"
        return reponse

    def acces(requete: Request, x_api_key: Annotated[str, Header()] = "") -> None:
        # La limite passe avant la clé : elle freine aussi les essais de clés au hasard.
        if not limiteur.autorise(requete.client.host if requete.client else "inconnu"):
            raise HTTPException(429, "Trop de requêtes, réessayez dans une minute", {"Retry-After": "60"})
        if not hmac.compare_digest(x_api_key.encode(), r.cle_api.encode()):
            raise HTTPException(401, "Clé d'accès absente ou incorrecte")

    protege = [Depends(acces)]

    @app.exception_handler(OSError)
    async def journal_inaccessible(_: Request, e: OSError) -> JSONResponse:
        # Sans trace, pas de réponse : l'audit n'est pas facultatif.
        logger.error("Journal d'audit inaccessible : %s", e)
        return JSONResponse({"detail": "Journal d'audit inaccessible. Évaluez le patient sans l'outil."}, 503)

    @app.get("/", include_in_schema=False)
    async def demonstration() -> FileResponse:
        return FileResponse(PAGE)

    @app.get("/sante")
    async def sante() -> dict[str, str]:
        """L'API est en vie."""
        return {"etat": "ok"}

    @app.get("/pret")
    async def pret(reponse: Response) -> dict[str, Any]:
        """L'API et le modèle peuvent répondre."""
        ok = await client.disponible()
        reponse.status_code = 200 if ok else 503
        return {"pret": ok, "modele": r.version_modele, "regles": VERSION_REGLES}

    @app.get("/metriques", dependencies=protege, include_in_schema=False)
    async def metriques() -> Response:
        return Response(generate_latest(registre), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/questionnaire", dependencies=protege)
    async def questionnaire(d: Demande) -> ReponseQuestionnaire:
        """Questions à poser ensuite, selon ce qui est déjà connu."""
        return ReponseQuestionnaire(questions=questions_utiles(d))

    @app.post("/v1/triage", dependencies=protege)
    async def triage(d: Demande) -> ReponseTriage:
        """Évalue la priorité. Les règles de sécurité peuvent relever l'avis du modèle, jamais le baisser."""
        id_, debut = str(uuid.uuid4()), time.perf_counter()
        d, masques = masquer(d)
        signes = signes_alerte(d)
        avis, erreur = None, None
        try:
            avis = await client.evaluer(d)
        except ModeleIndisponible as e:
            erreur = str(e)
            pannes.inc()
        trace: dict[str, Any] = {
            "demande": d.model_dump(),
            "masques": masques,
            "signes_alerte": signes,
            "avis_modele": avis.model_dump() if avis else None,
            "erreur_modele": erreur,
            "version_modele": r.version_modele,
            "version_regles": VERSION_REGLES,
            "duree_ms": round(1000 * (time.perf_counter() - debut)),
        }
        if avis is None and not signes:
            journal.ecrire("triage_impossible", id_, trace)
            raise HTTPException(503, "Modèle indisponible. Évaluez le patient sans l'outil.")

        texte = avis.explication if avis else "Le modèle est indisponible."
        if not signes:
            assert avis is not None
            niveau, origine = avis.niveau, "modele"
        else:
            niveau, origine = "urgence maximale", "regle" if avis else "regle_sans_modele"
            if avis is None or avis.niveau != niveau:
                # L'explication du modèle défendait un autre niveau : on ne l'affiche pas.
                texte = (
                    f"Signe d'alerte détecté : {', '.join(signes)}. Une évaluation médicale immédiate est nécessaire."
                )
                releves.inc()
            else:
                origine = "modele"
        reponse = ReponseTriage.model_validate(
            {
                "id": id_,
                "niveau": niveau,
                "explication": texte,
                "signes_alerte": signes,
                "origine": origine,
                "niveau_modele": avis.niveau if avis else None,
                "questions": questions_utiles(d),
                "version_modele": r.version_modele,
            }
        )
        journal.ecrire("triage", id_, trace | {"reponse": reponse.model_dump()})
        triages.labels(niveau, origine).inc()
        return reponse

    @app.post("/v1/triage/{id_}/decision", dependencies=protege, status_code=201)
    async def decision(id_: uuid.UUID, choix: Decision) -> dict[str, str]:
        """Décision du soignant : c'est elle qui compte, et elle est tracée."""
        if journal.niveau(str(id_)) is None:
            raise HTTPException(404, "Triage inconnu")
        propre = choix.model_copy(update={"commentaire": anonymiser(choix.commentaire, Compteur())})
        journal.ecrire("decision", str(id_), propre.model_dump())
        decisions.labels("oui" if journal.niveau(str(id_)) == choix.niveau_final else "non").inc()
        return {"etat": "enregistrée"}

    return app
