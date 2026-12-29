"""Calculs d'évaluation, sans modèle : faciles à tester."""

import math
import re

import numpy as np


def lettres(texte: str) -> list[str]:
    """Lettres données comme réponse, sans confondre avec les options citées dans l'explication."""
    annonce = re.search(r"r[ée]ponses?\s+(?:correctes?|exactes?|justes?)(?:\s+(?:est|sont))?\s*:?\s*", texte, re.I)
    if annonce:
        suite = texte[annonce.end() :]
        groupe = re.match(r"\W*([A-E])\b(?:\s*(?:,|;|/|et|\+)\s*[A-E]\b)*", suite)
        if groupe:
            trouvees = set(re.findall(r"\b[A-E]\b", groupe.group()))
            # Format appris : une ligne « B. ... » par réponse, sans ligne vide entre elles.
            for ligne in suite.split("\n")[1:]:
                m = re.match(r"\W*([A-E])\s*[.):]", ligne)
                if not m:
                    break
                trouvees.add(m.group(1))
            return sorted(trouvees)
    trouvees_libres = re.findall(r"^\W*([A-E])\s*[.):]", texte, re.M) or re.findall(r"\b([A-E])\b", texte)
    return sorted(set(trouvees_libres))


def taux_repetition(texte: str, n: int = 4) -> float:
    mots = texte.split()
    g = [tuple(mots[i : i + n]) for i in range(len(mots) - n + 1)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def intervalle(succes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance de Wilson à 95 %."""
    if total == 0:
        return float("nan"), float("nan")
    p, d = succes / total, 1 + z**2 / total
    c, e = p + z**2 / (2 * total), z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
    return max(0.0, (c - e) / d), min(1.0, (c + e) / d)


def ecart_apparie(avant: list[bool], apres: list[bool], tirages: int = 2000) -> tuple[float, float, float]:
    """Écart sur les mêmes questions, avec intervalle à 95 % par rééchantillonnage."""
    if len(avant) != len(apres):
        raise ValueError("Les deux modèles n'ont pas répondu aux mêmes questions")
    d = np.array(apres, float) - np.array(avant, float)
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    g = np.random.default_rng(0)
    m = d[g.integers(0, len(d), (tirages, len(d)))].mean(1)
    bas, haut = np.percentile(m, [2.5, 97.5])
    return float(d.mean()), float(bas), float(haut)


def verdict(bas: float, haut: float) -> str:
    if math.isnan(bas):
        return "non mesuré"
    return "mieux" if bas > 0 else "moins bien" if haut < 0 else "pas de différence démontrée"
