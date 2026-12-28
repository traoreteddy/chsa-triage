"""Journal d'audit : ce qui a été fait à chaque exemple, conservé ou écarté.

Le journal ne contient jamais les valeurs masquées, seulement des empreintes et des comptes.
"""

import hashlib
from collections import Counter, defaultdict


def empreinte(texte: str) -> str:
    return hashlib.sha256(texte.encode()).hexdigest()[:16]


class Journal:
    def __init__(self) -> None:
        self.etapes: dict[str, list[dict]] = defaultdict(list)
        self.rejets: Counter[str] = Counter()
        self.rejetes: list[dict] = []
        self.masques: Counter[str] = Counter()
        self.a_relire: list[dict] = []
        self._ids: Counter[str] = Counter()

    def id_unique(self, id_: str) -> str:
        """Certaines sources répètent un identifiant : on ajoute alors un numéro."""
        self._ids[id_] += 1
        return id_ if self._ids[id_] == 1 else f"{id_}#{self._ids[id_]}"

    def noter(self, id_: str, etape: str, avant: str, apres: str, compte: Counter[str] | None = None) -> None:
        ligne: dict = {"etape": etape, "avant": empreinte(avant), "apres": empreinte(apres), "modifie": avant != apres}
        if compte:
            ligne["masques"] = dict(+compte)
            self.masques.update(+compte)
        self.etapes[id_].append(ligne)

    def rejeter(self, id_: str, motif: str) -> None:
        self.rejets[motif] += 1
        self.rejetes.append({"id": id_, "statut": "ecarte", "motif": motif, "etapes": self.etapes.pop(id_, [])})

    def lignes(self, retenus: dict[str, str]) -> list[dict]:
        """`retenus` : id -> nom du jeu."""
        gardes = [
            {"id": i, "statut": "retenu", "jeu": jeu, "etapes": self.etapes.get(i, [])} for i, jeu in retenus.items()
        ]
        return gardes + self.rejetes
