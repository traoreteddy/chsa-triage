"""Journal d'audit : une ligne JSON par événement, chaînée à la précédente par son empreinte.

Modifier ou supprimer une ligne casse la chaîne, ce que `verifier` détecte. La suppression des
dernières lignes ne se voit qu'en comparant avec l'empreinte notée ailleurs (voir docs/06).

    python -m chsa_triage.api.audit /donnees/audit.jsonl
"""

import hashlib
import json
import os
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ORIGINE = "0" * 64


def _empreinte(ligne: dict[str, Any]) -> str:
    contenu = json.dumps({k: v for k, v in ligne.items() if k != "empreinte"}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(contenu.encode()).hexdigest()


def verifier(chemin: Path) -> tuple[int, str]:
    """(nombre de lignes, dernière empreinte). Lève ValueError à la première anomalie."""
    precedente, n = ORIGINE, 0
    if chemin.exists():
        with open(chemin, encoding="utf-8") as f:
            for n, brute in enumerate(f, 1):  # noqa: B007
                try:
                    ligne = json.loads(brute)
                    valide = ligne["precedente"] == precedente and ligne["empreinte"] == _empreinte(ligne)
                except (json.JSONDecodeError, KeyError):
                    valide = False
                if not valide:
                    raise ValueError(f"Journal altéré à la ligne {n}")
                precedente = ligne["empreinte"]
    return n, precedente


class Journal:
    """Un seul processus doit écrire dans un même fichier."""

    def __init__(self, chemin: Path) -> None:
        self.chemin = chemin
        chemin.parent.mkdir(parents=True, exist_ok=True)
        self.lignes, self.derniere = verifier(chemin)
        self._niveaux = self._lire_niveaux()
        self._verrou = threading.Lock()

    def _lire_niveaux(self) -> dict[str, str]:
        if not self.chemin.exists():
            return {}
        with open(self.chemin, encoding="utf-8") as f:
            return {x["id"]: x["reponse"]["niveau"] for x in map(json.loads, f) if x["evenement"] == "triage"}

    def niveau(self, id_: str) -> str | None:
        """Niveau rendu pour ce triage, ou None s'il est inconnu."""
        return self._niveaux.get(id_)

    def ecrire(self, evenement: str, id_: str, contenu: dict[str, Any]) -> None:
        with self._verrou:
            ligne = {
                "date": datetime.now(UTC).isoformat(timespec="milliseconds"),
                "evenement": evenement,
                "id": id_,
                **contenu,
                "precedente": self.derniere,
            }
            ligne["empreinte"] = _empreinte(ligne)
            descripteur = os.open(self.chemin, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(descripteur, (json.dumps(ligne, ensure_ascii=False) + "\n").encode())
                os.fsync(descripteur)
            finally:
                os.close(descripteur)
            self.derniere, self.lignes = ligne["empreinte"], self.lignes + 1
            if evenement == "triage":
                self._niveaux[id_] = contenu["reponse"]["niveau"]


if __name__ == "__main__":
    try:
        total, derniere = verifier(Path(sys.argv[1]))
    except ValueError as e:
        sys.exit(str(e))
    print(f"Journal intact : {total} lignes, dernière empreinte {derniere}")
