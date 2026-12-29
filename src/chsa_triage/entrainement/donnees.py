"""Chargement vérifié des jeux et retrait de la contamination."""

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

Exemple = dict[str, Any]
NOMS = (
    "sft/train",
    "sft/val",
    "sft/test",
    "dpo/train",
    "dpo/val",
    "dpo/test",
    "evaluation/qcm_fr",
    "evaluation/preferences_en",
    "evaluation/triage",
)
CONSIGNE_QCM = re.compile(r"\n\n(?:Plusieurs réponses peuvent être correctes|Une seule réponse est correcte)\.$")


def charger(dossier: Path) -> tuple[dict[str, list[Exemple]], dict[str, Any]]:
    """Lit les jeux et refuse tout fichier dont l'empreinte SHA-256 a changé."""
    chemin = dossier / "manifeste.json"
    if not chemin.exists():
        raise FileNotFoundError(f"Données introuvables dans {dossier}. Lancez d'abord : uv run chsa-data")
    manifeste = json.loads(chemin.read_text(encoding="utf-8"))
    jeux = {}
    for nom in NOMS:
        contenu = (dossier / f"{nom}.jsonl").read_bytes()
        if hashlib.sha256(contenu).hexdigest() != manifeste["sha256"][f"{nom}.jsonl"]:
            raise RuntimeError(f"{nom}.jsonl a été modifié depuis sa création")
        jeux[nom] = [json.loads(x) for x in contenu.decode("utf-8").splitlines()]
    return jeux, manifeste


def grammes(texte: str, n: int = 13) -> set[str]:
    mots = re.findall(r"\w+", texte.lower())
    return {" ".join(mots[i : i + n]) for i in range(len(mots) - n + 1)}


def question(x: Exemple) -> str:
    return CONSIGNE_QCM.sub("", x["prompt"][-1]["content"])


def texte_complet(x: Exemple) -> str:
    champs = ("completion", "chosen", "rejected")
    return "\n".join([question(x), *(m["content"] for c in champs for m in x.get(c, []))])


def decontaminer(jeux: dict[str, list[Exemple]]) -> dict[str, dict[str, int]]:
    """Retire de l'entraînement toute ligne qui partage 13 mots de suite avec la validation ou le test."""
    interdits = {
        g for nom, lignes in jeux.items() if not nom.endswith("/train") for x in lignes for g in grammes(question(x))
    }
    bilan = {}
    for nom in ("sft/train", "dpo/train"):
        propres = [x for x in jeux[nom] if interdits.isdisjoint(grammes(texte_complet(x)))]
        bilan[nom] = {"avant": len(jeux[nom]), "retirees": len(jeux[nom]) - len(propres), "apres": len(propres)}
        jeux[nom] = propres
    return bilan


def extrait(lignes: list[Exemple], n: int | None, graine: int = 0) -> list[Exemple]:
    """Échantillon stable, avec autant de français que d'anglais."""
    if n is None or n >= len(lignes):
        return lignes
    r = random.Random(graine)
    pris: list[Exemple] = []
    for langue, k in (("fr", n // 2), ("en", n - n // 2)):
        pris += r.sample([x for x in lignes if x["metadonnees"]["langue"] == langue], k)
    r.shuffle(pris)
    return pris
