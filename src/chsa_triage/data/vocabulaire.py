"""Construit `mots_courants.txt` : les mots que les corpus écrivent aussi en minuscules.

Un nom de famille n'apparaît presque jamais en minuscules, « thrombosis » si. Cette liste
évite de masquer « Deep Vein Thrombosis ». À relancer seulement si les sources changent :

    uv run python -m chsa_triage.data.vocabulaire
"""

import re
from collections import Counter

from . import sources
from .anonymisation import DOSSIER, sans_accent
from .nettoyage import nettoyer
from .preparation import lire_champs

MINIMUM = 3


def construire() -> None:
    compte: Counter[str] = Counter()
    for config in ("mcqu", "mcqm"):
        for x in sources.qcm("mediqal", "train", config):
            for t in lire_champs(x):
                compte.update(re.findall(r"(?<![\w'’-])[a-zà-ÿœæ]{3,}(?![\w-])", nettoyer(t)))
    for lecture in (sources.qcm("frenchmedmcqa", "train"), sources.medquad(), sources.ultramedical("train", 0.1)):
        for x in lecture:
            for t in lire_champs(x):
                compte.update(re.findall(r"(?<![\w'’-])[a-zà-ÿœæ]{3,}(?![\w-])", nettoyer(t)))
    mots = sorted({sans_accent(m) for m, n in compte.items() if n >= MINIMUM})
    (DOSSIER / "mots_courants.txt").write_text("\n".join(mots) + "\n", encoding="utf-8")
    print(f"{len(mots)} mots")


if __name__ == "__main__":
    construire()
