"""Nettoyage, anonymisation et détection de doublons."""

import re
import unicodedata

from datasketch import MinHash, MinHashLSH

from .config import SEUIL_DOUBLON
from .identifiants import MOTIFS, NOM, anonymiser, identifiants_restants

__all__ = [
    "IMAGE",
    "MOTIFS",
    "NOM",
    "Doublons",
    "anonymiser",
    "cle",
    "identifiants_restants",
    "nettoyer",
    "reparer_encodage",
]

IMAGE = re.compile(
    r"ci-(?:joint|contre|dessous)|\b(?:figure|photo(?:graphie)?|image|cliché|tracé) (?:suivante?|n°|\d)", re.I
)


# Une partie de MediQAl a été convertie depuis un encodage Mac : « Ïdème », « bržlure ».
_MAC = {"Ï": "œ", "Î": "Œ", "š": "ö", "ž": "û", "Ÿ": "ü"}
_MAC_MOTIF = re.compile(r"Ï(?=[a-zà-ÿ])|Î(?=d)|(?<=[A-Za-z])[šžŸ](?=[a-z])|¬(?=\w)")


def reparer_encodage(texte):
    return _MAC_MOTIF.sub(lambda m: _MAC.get(m.group(), ""), texte or "")


def nettoyer(texte):
    texte = unicodedata.normalize("NFC", texte or "").replace("\u00a0", " ").replace("\u202f", " ")
    texte = re.sub(r"<[a-zA-Z/][^>]{0,80}>", " ", texte)
    texte = re.sub(r"[ \t]+", " ", texte)
    return re.sub(r"\s*\n\s*\n\s*", "\n\n", texte).strip()


def cle(texte):
    texte = unicodedata.normalize("NFKD", texte.lower())
    return " ".join(re.findall(r"[a-z0-9]+", "".join(c for c in texte if not unicodedata.combining(c))))


class Doublons:
    """Retrouve les textes identiques ou presque identiques."""

    def __init__(self):
        self.exacts, self.lsh, self.n = set(), MinHashLSH(threshold=SEUIL_DOUBLON, num_perm=64), 0

    @staticmethod
    def _empreinte(k):
        mots, m = k.split(), MinHash(num_perm=64)
        m.update_batch([" ".join(mots[i : i + 3]).encode() for i in range(max(1, len(mots) - 2))])
        return m

    def ajouter(self, texte):
        k = cle(texte)
        if k and k not in self.exacts:
            self.exacts.add(k)
            self.lsh.insert(self.n, self._empreinte(k))
            self.n += 1

    def contient(self, texte):
        k = cle(texte)
        return not k or k in self.exacts or bool(self.lsh.query(self._empreinte(k)))
