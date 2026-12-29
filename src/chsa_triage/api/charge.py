"""Mesure de charge : latence, débit et saturation.

Le modèle (vLLM), avec le temps jusqu'au premier token et le temps par token :
    python -m chsa_triage.api.charge modele --concurrence 1 2 4 8 16 32 64

L'API complète (règles, modèle, audit) :
    python -m chsa_triage.api.charge api --concurrence 1 2 4 8 16

Les cas envoyés sont fictifs. Pour l'API, relevez CHSA_REQUETES_PAR_MINUTE pendant la mesure.
"""

import argparse
import asyncio
import csv
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .modele import FORMAT, decrire
from .reglages import secret
from .schemas import Demande

CAS = [
    "Toux et fièvre à 38,2 depuis deux jours, respire normalement.",
    "Cheville gonflée après une marche, peut poser le pied.",
    "Douleur au flanc droit depuis ce matin, cotée 6 sur 10.",
    "Brûlure de la main avec de l'eau chaude, petite cloque.",
    "Vomissements depuis hier soir, boit un peu d'eau.",
    "Renouvellement d'ordonnance, aucun symptôme nouveau.",
]


@dataclass
class Mesure:
    total_s: float
    ok: bool
    premier_s: float | None = None
    tokens: int = 0

    @property
    def par_token_s(self) -> float | None:
        if self.premier_s is None or self.tokens < 2:
            return None
        return (self.total_s - self.premier_s) / (self.tokens - 1)


def centile(valeurs: list[float], p: float) -> float:
    """Centile au plus proche rang : toujours une valeur réellement mesurée."""
    if not valeurs:
        return float("nan")
    v = sorted(valeurs)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)]


async def appel_modele(http: httpx.AsyncClient, i: int, modele: str, tokens: int) -> Mesure:
    corps: dict[str, Any] = {
        "model": modele,
        "messages": [{"role": "user", "content": decrire(Demande.model_validate({"symptomes": CAS[i % len(CAS)]}))}],
        "temperature": 0,
        "max_tokens": tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tokens < 0:
        corps |= {"max_tokens": 300, "response_format": FORMAT}
    else:
        corps["ignore_eos"] = True  # longueur de sortie fixe : les paliers sont comparables
    debut, premier, recus, usage = time.perf_counter(), None, 0, 0
    try:
        async with http.stream("POST", "/chat/completions", json=corps) as r:
            r.raise_for_status()
            async for ligne in r.aiter_lines():
                if not ligne.startswith("data: ") or ligne == "data: [DONE]":
                    continue
                bloc = json.loads(ligne[6:])
                if bloc.get("usage"):
                    usage = bloc["usage"]["completion_tokens"]
                if bloc["choices"] and bloc["choices"][0]["delta"].get("content"):
                    premier = premier or time.perf_counter() - debut
                    recus += 1
    except (httpx.HTTPError, ValueError, KeyError):
        return Mesure(time.perf_counter() - debut, False)
    return Mesure(time.perf_counter() - debut, premier is not None, premier, usage or recus)


async def appel_api(http: httpx.AsyncClient, i: int) -> Mesure:
    debut = time.perf_counter()
    try:
        r = await http.post("/v1/triage", json={"symptomes": CAS[i % len(CAS)], "age": 30 + i % 40})
    except httpx.HTTPError:
        return Mesure(time.perf_counter() - debut, False)
    return Mesure(time.perf_counter() - debut, r.status_code == 200)


async def palier(http: httpx.AsyncClient, cible: str, concurrence: int, requetes: int, a: Any) -> dict[str, Any]:
    """Charge fermée : `concurrence` clients qui enchaînent leurs requêtes."""
    file = iter(range(requetes))
    mesures: list[Mesure] = []

    async def ouvrier() -> None:
        for i in file:
            mesures.append(
                await (appel_modele(http, i, a.modele, a.tokens) if cible == "modele" else appel_api(http, i))
            )

    debut = time.perf_counter()
    await asyncio.gather(*(ouvrier() for _ in range(concurrence)))
    duree = time.perf_counter() - debut
    bons = [m for m in mesures if m.ok]
    ligne: dict[str, Any] = {"concurrence": concurrence, "requetes": len(mesures), "erreurs": len(mesures) - len(bons)}
    ligne["requetes_par_s"] = len(bons) / duree
    for p in (50, 95, 99):
        ligne[f"latence_p{p}_ms"] = 1000 * centile([m.total_s for m in bons], p)
    if cible == "modele":
        ligne["tokens_par_s"] = sum(m.tokens for m in bons) / duree
        for p in (50, 95):
            ligne[f"premier_token_p{p}_ms"] = 1000 * centile([m.premier_s for m in bons if m.premier_s], p)
            ligne[f"par_token_p{p}_ms"] = 1000 * centile([m.par_token_s for m in bons if m.par_token_s], p)
    return ligne


def coude(lignes: list[dict[str, Any]]) -> int | None:
    """Premier palier avec des erreurs, ou dont le p95 dépasse le double de celui du premier palier."""
    reference = lignes[0]["latence_p95_ms"]
    for x in lignes:
        if x["erreurs"] or x["latence_p95_ms"] > 2 * reference:
            return int(x["concurrence"])
    return None


def rapport(lignes: list[dict[str, Any]], cible: str, a: Any) -> str:
    colonnes = list(lignes[0])
    corps = ["| " + " | ".join(colonnes) + " |", "|---" * len(colonnes) + "|"]
    for x in lignes:
        corps.append("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in x.values()) + " |")
    c = coude(lignes)
    fin = f"Coude : p95 doublé ou erreurs à partir de {c} requêtes simultanées." if c else "Aucun coude atteint."
    sortie = "JSON contraint" if a.tokens < 0 else f"{a.tokens} tokens fixes"
    conditions = [
        f"- Date : {time.strftime('%Y-%m-%d %H:%M %Z')}",
        f"- Cible : {cible}, {a.url}",
        f"- Requêtes par palier : {a.requetes}, après {a.chauffe} de chauffe",
        f"- Sortie : {sortie if cible == 'modele' else 'réponse complète de l API'}",
        f"- Matériel : {a.materiel}",
        "- Charge fermée : chaque client attend sa réponse avant d'envoyer la suivante",
    ]
    return "\n".join([f"# Mesure de charge : {cible}", "", *conditions, "", *corps, "", fin, ""])


async def mesurer(cible: str, a: Any, transport: Any = None) -> list[dict[str, Any]]:
    if cible == "modele":
        cle = secret("CHSA_CLE_VLLM")
        entetes = {"Authorization": f"Bearer {cle}"} if cle else {}
    else:
        entetes = {"X-API-Key": secret("CHSA_CLE_API")}
    limites = httpx.Limits(max_connections=None)
    async with httpx.AsyncClient(
        base_url=a.url, headers=entetes, timeout=120, limits=limites, transport=transport
    ) as http:
        await palier(http, cible, 1, a.chauffe, a)
        lignes = []
        for c in a.concurrence:
            lignes.append(await palier(http, cible, c, max(a.requetes, 2 * c), a))
            print({k: round(v, 1) if isinstance(v, float) else v for k, v in lignes[-1].items()}, flush=True)
        return lignes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cible", choices=["modele", "api"])
    p.add_argument("--url", help="par défaut : vLLM ou l'API du même réseau Docker")
    p.add_argument("--concurrence", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--requetes", type=int, default=100, help="par palier ; 100 au moins pour un p99 utile")
    p.add_argument("--chauffe", type=int, default=5)
    p.add_argument("--tokens", type=int, default=128, help="tokens générés ; -1 pour la vraie sortie JSON")
    p.add_argument("--modele", default=os.getenv("CHSA_MODELE", "chsa-triage"))
    p.add_argument("--materiel", default="non précisé", help="par exemple « RTX 4090, vLLM v0.36.0 »")
    p.add_argument("--sortie", type=Path, default=Path("."))
    a = p.parse_args()
    defaut = os.getenv("CHSA_URL_VLLM", "http://vllm:8000/v1") if a.cible == "modele" else "http://localhost:8080"
    a.url = a.url or defaut
    lignes = asyncio.run(mesurer(a.cible, a))
    a.sortie.mkdir(parents=True, exist_ok=True)
    with open(a.sortie / f"charge_{a.cible}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    texte = rapport(lignes, a.cible, a)
    (a.sortie / f"charge_{a.cible}.md").write_text(texte, encoding="utf-8")
    print("\n" + texte)
    if all(x["erreurs"] == x["requetes"] for x in lignes):
        sys.exit("Toutes les requêtes ont échoué")


if __name__ == "__main__":
    main()
