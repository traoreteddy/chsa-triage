"""Étape 3 : API, garde-fous, audit et mesure de charge, avec un faux modèle."""

import argparse
import asyncio
import json
import threading

import httpx
import pytest

pytest.importorskip("fastapi", reason="uv sync --group api")

from fastapi.testclient import TestClient

from chsa_triage.api import audit, charge, regles
from chsa_triage.api.application import creer
from chsa_triage.api.faux_vllm import app as faux
from chsa_triage.api.reglages import Reglages
from chsa_triage.api.schemas import Demande

CLE = "cle-de-test-suffisamment-longue"
ENTETE = {"X-API-Key": CLE}


def _modele(niveau="urgence différée", explication="Symptômes bénins, sans signe de gravité.", brut=None, code=200):
    recus = []

    def repondre(requete):
        if requete.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "chsa-triage"}]})
        recus.append(json.loads(requete.content))
        contenu = brut if brut is not None else json.dumps({"niveau": niveau, "explication": explication})
        return httpx.Response(code, json={"choices": [{"message": {"content": contenu}}]})

    return httpx.MockTransport(repondre), recus


@pytest.fixture
def api(tmp_path):
    ouverts = []

    def ouvrir(transport=None, **options):
        reglages = Reglages(cle_api=CLE, cle_vllm="x", version_modele="test", journal=tmp_path / "a.jsonl", **options)
        c = TestClient(creer(reglages, transport or _modele()[0]))
        c.__enter__()
        ouverts.append(c)
        return c

    yield ouvrir
    for c in ouverts:
        c.__exit__(None, None, None)


def _demander(c, symptomes="Rhume depuis deux jours.", **champs):
    return c.post("/v1/triage", json={"symptomes": symptomes, **champs}, headers=ENTETE)


# --- Triage et garde-fous ---


def test_cas_benin(api):
    d = _demander(api(), age=25).json()
    assert d["niveau"] == "urgence différée" and d["origine"] == "modele" and "soignant" in d["avertissement"]


@pytest.mark.parametrize(
    "texte",
    [
        "Mon père a la bouche de travers et n'arrive plus à parler depuis 20 minutes.",
        "J'ai une douleur dans la poitrine qui descend dans le bras gauche.",
        "Après une piqûre de guêpe, mon visage gonfle et j'ai du mal à respirer.",
        "I have the worst headache of my life, it started suddenly.",
        "Il a des convulsions.",
        "Mon bébé de 3 semaines a 38,9 °C mais il a l'air calme.",
        "My daughter with type 1 diabetes is vomiting and very drowsy.",
        "Elle dit qu'elle a envie de mourir.",
    ],
)
def test_signe_alerte_releve_le_modele(api, texte):
    """Ces phrases ont reçu des réponses dangereuses du modèle pendant l'essai de l'étape 2."""
    d = _demander(api(), texte).json()
    assert d["niveau"] == "urgence maximale" and d["origine"] == "regle"
    assert d["niveau_modele"] == "urgence différée" and "bénins" not in d["explication"]


@pytest.mark.parametrize(
    "champs",
    [
        {"constantes": {"saturation": 88}},
        {"constantes": {"tension_systolique": 85}},
        {"constantes": {"frequence_cardiaque": 140}, "age": 40},
        {"constantes": {"glasgow": 13}},
        {"conscience_alteree": True},
        {"age": 0, "constantes": {"temperature": 38.9}},
    ],
)
def test_constantes_critiques(api, champs):
    assert _demander(api(), **champs).json()["niveau"] == "urgence maximale"


@pytest.mark.parametrize(
    "champs",
    [
        {"symptomes": "Toux, pas de douleur thoracique, sans perte de connaissance."},
        {"symptomes": "Bébé de 3 semaines, nez bouché, sans fièvre."},
        {"symptomes": "Enfant de 6 ans, fièvre à 38,5 °C depuis hier, joue normalement.", "age": 6},
        {"symptomes": "Entorse de la cheville.", "constantes": {"saturation": 98, "tension_systolique": 125}},
        # Une fréquence normale chez un petit enfant ne doit pas suivre les seuils adultes.
        {"symptomes": "Rhume.", "age": 2, "constantes": {"frequence_cardiaque": 135}},
    ],
)
def test_pas_de_fausse_alerte(champs):
    assert regles.signes_alerte(Demande.model_validate(champs)) == []


def test_regle_ne_baisse_jamais(api):
    transport, _ = _modele(niveau="urgence maximale")
    d = _demander(api(transport)).json()
    assert d["niveau"] == "urgence maximale" and d["origine"] == "modele"


# --- Pannes ---


@pytest.mark.parametrize("panne", [{"code": 500}, {"brut": "pas du JSON"}, {"brut": '{"niveau": "inventé"}'}])
def test_modele_en_panne(api, panne):
    c = api(_modele(**panne)[0])
    r = _demander(c)
    assert r.status_code == 503 and "sans l'outil" in r.json()["detail"]
    d = _demander(c, "Douleur thoracique.").json()
    assert d["niveau"] == "urgence maximale" and d["origine"] == "regle_sans_modele"


def test_modele_injoignable(api):
    def couper(_):
        raise httpx.ConnectError("coupé")

    c = api(httpx.MockTransport(couper))
    assert c.get("/sante").status_code == 200
    assert c.get("/pret").status_code == 503
    assert _demander(c).status_code == 503


def test_journal_inaccessible(api, monkeypatch):
    c = api()

    def plein(*_):
        raise OSError("disque plein")

    monkeypatch.setattr(audit.os, "write", plein)
    assert _demander(c).status_code == 503


# --- Accès et entrées ---


def test_acces_protege(api):
    c = api()
    corps = {"symptomes": "Rhume."}
    assert c.post("/v1/triage", json=corps).status_code == 401
    assert c.post("/v1/triage", json=corps, headers=[(b"X-API-Key", b"\xe9")]).status_code == 401
    assert c.get("/metriques").status_code == 401
    assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404


def test_limite_de_debit(api):
    c = api(requetes_par_minute=3)
    codes = [c.post("/v1/questionnaire", json={"symptomes": "Rhume."}, headers=ENTETE).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


@pytest.mark.parametrize(
    "corps",
    [
        {},
        {"symptomes": "a"},
        {"symptomes": "x" * 3001},
        {"symptomes": "Rhume.", "age": -1},
        {"symptomes": "Rhume.", "constantes": {"saturation": 150}},
        {"symptomes": "Rhume.", "inconnu": 1},
    ],
)
def test_entrees_refusees(api, corps):
    assert api().post("/v1/triage", json=corps, headers=ENTETE).status_code == 422


def test_cle_trop_courte(monkeypatch, tmp_path):
    monkeypatch.setenv("CHSA_CLE_API", "courte")
    with pytest.raises(RuntimeError, match="24"):
        Reglages.lire()
    (tmp_path / "cle").write_text(CLE + "\n")
    monkeypatch.setenv("CHSA_CLE_API_FICHIER", str(tmp_path / "cle"))
    r = Reglages.lire()
    assert r.cle_api == CLE and CLE not in repr(r)


# --- Traçabilité ---


def test_audit_complet(api, tmp_path):
    transport, recus = _modele()
    c = api(transport)
    id_ = _demander(c, "Madame Durand, 06 12 34 56 78, tousse depuis hier.").json()["id"]
    decision = {"niveau_final": "urgence modérée", "soignant": "IDE-042", "commentaire": "Vu avec M. Martin"}
    assert c.post(f"/v1/triage/{id_}/decision", json=decision, headers=ENTETE).status_code == 201
    inconnu = c.post("/v1/triage/00000000-0000-0000-0000-000000000000/decision", json=decision, headers=ENTETE)
    assert inconnu.status_code == 404

    texte = (tmp_path / "a.jsonl").read_text()
    for fuite in ("Durand", "06 12", "Martin", CLE):
        assert fuite not in texte and fuite not in json.dumps(recus, ensure_ascii=False)
    lignes = [json.loads(x) for x in texte.splitlines()]
    assert [x["evenement"] for x in lignes] == ["demarrage", "triage", "decision"]
    assert lignes[1]["version_modele"] == "test" and lignes[1]["reponse"]["id"] == lignes[2]["id"] == id_
    assert audit.verifier(tmp_path / "a.jsonl")[0] == 3
    assert 'chsa_decisions_total{accord="non"} 1.0' in c.get("/metriques", headers=ENTETE).text


@pytest.mark.parametrize("fraude", ["modifier", "supprimer", "couper"])
def test_journal_altere_detecte(tmp_path, fraude):
    chemin = tmp_path / "a.jsonl"
    j = audit.Journal(chemin)
    for i in range(4):
        j.ecrire("essai", str(i), {"valeur": i})
    lignes = chemin.read_text().splitlines()
    if fraude == "modifier":
        lignes[1] = lignes[1].replace('"valeur": 1', '"valeur": 9')
    elif fraude == "supprimer":
        del lignes[1]
    else:
        lignes[2] = lignes[2][:30]
    chemin.write_text("\n".join(lignes) + "\n")
    with pytest.raises(ValueError, match="altéré"):
        audit.verifier(chemin)
    with pytest.raises(ValueError):
        audit.Journal(chemin)


def test_journal_simultane(tmp_path):
    j = audit.Journal(tmp_path / "a.jsonl")
    fils = [threading.Thread(target=lambda: [j.ecrire("essai", "x", {}) for _ in range(25)]) for _ in range(8)]
    for f in fils:
        f.start()
    for f in fils:
        f.join()
    assert audit.verifier(tmp_path / "a.jsonl")[0] == 200
    assert audit.Journal(tmp_path / "a.jsonl").derniere == j.derniere


# --- Questionnaire adaptatif ---


def test_questionnaire_s_adapte():
    def cles(**champs):
        return [q.cle for q in regles.questions_utiles(Demande.model_validate(champs), 20)]

    thorax = cles(symptomes="Douleur à la poitrine")
    assert {"irradiation", "sueurs", "debut", "intensite"} <= set(thorax)
    assert "irradiation" not in cles(symptomes="Douleur à la poitrine qui va dans le bras")
    assert "grossesse" in cles(symptomes="Mal au ventre", sexe="F", age=30)
    assert "grossesse" not in cles(symptomes="Mal au ventre", sexe="M", age=30)
    complet = {"symptomes": "Toux depuis hier", "age": 30, "antecedents": "aucun", "conscience_alteree": False}
    assert cles(**complet, constantes={"saturation": 98}) == []


# --- Charge ---


def test_mesure_de_charge():
    a = argparse.Namespace(
        url="http://faux/v1",
        concurrence=[1, 4],
        requetes=8,
        chauffe=1,
        tokens=10,
        modele="chsa-triage",
        materiel="test",
    )
    lignes = asyncio.run(charge.mesurer("modele", a, httpx.ASGITransport(faux)))
    assert [x["erreurs"] for x in lignes] == [0, 0] and lignes[0]["tokens_par_s"] > 0
    assert "| concurrence |" in charge.rapport(lignes, "modele", a)


def test_calculs_de_charge():
    assert charge.centile([float(i) for i in range(1, 101)], 95) == 95
    m = charge.Mesure(total_s=1.1, ok=True, premier_s=0.1, tokens=11)
    assert m.par_token_s == pytest.approx(0.1)
    paliers = [{"concurrence": c, "erreurs": 0, "latence_p95_ms": l} for c, l in ((1, 100), (2, 150), (4, 250))]  # noqa: E741
    assert charge.coude(paliers) == 4 and charge.coude(paliers[:2]) is None
