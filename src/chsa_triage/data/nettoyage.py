"""Nettoyage, anonymisation et détection de doublons."""

import re
import unicodedata

from datasketch import MinHash, MinHashLSH

from .config import SEUIL_DOUBLON

MOIS = (
    "janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre|"
    "January|February|March|April|May|June|July|August|September|October|November|December"
)

# L'ordre compte : les motifs les plus précis passent d'abord.
MOTIFS = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "NIR": re.compile(
        r"\b[12][ .]?\d{2}[ .]?(?:0[1-9]|1[0-2])[ .]?(?:\d{2}|2[AB])[ .]?\d{3}[ .]?\d{3}(?:[ .]?\d{2})?\b"
    ),
    "TELEPHONE": re.compile(
        r"(?<![\d.,])(?:(?:\+33|0033)[ .-]?[1-9]|0[1-9])(?:[ .-]?\d{2}){4}(?![\d])"
        r"|(?<![\d.,-])(?:\+?1[ .-])?(?:\(\d{3}\)[ ]?|\d{3}[.-])\d{3}[.-]\d{4}(?!\d)"
    ),
    "DATE": re.compile(
        rf"\b\d{{1,2}}[/.-]\d{{1,2}}[/.-](?:19|20)\d{{2}}\b"
        rf"|\b\d{{1,2}}(?:er)? (?:{MOIS}) (?:19|20)\d{{2}}\b"
        rf"|\b(?:{MOIS}) \d{{1,2}}, (?:19|20)\d{{2}}\b",
        re.I,
    ),
    "ADRESSE": re.compile(
        r"\b\d{1,4}(?: ?(?:bis|ter))?,? (?:rue|avenue|boulevard|allée|impasse) "
        r"(?:(?:de|du|des|la|le|les|l'|d') ?)*[A-ZÀ-Ý][\w'-]+"
    ),
}
_MOT = r"(?:[A-ZÀ-Ý]['’])?(?:[A-ZÀ-Ý][a-zà-ÿ'-]{2,}|[A-ZÀ-Ý]{3,})"
NOM = re.compile(
    r"\b(M\.|Mr\.?|Mrs\.?|Ms\.?|Mme|Mlle|Monsieur|Madame|Mademoiselle|Dr\.?|Docteur|Pr\.?|Professeur|[Nn]urse|[Ii]nfirmi(?:er|ère))"
    rf" ({_MOT}(?: {_MOT}){{0,2}})"
)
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


def anonymiser(texte, compteur):
    """Remplace les identifiants directs et compte chaque remplacement."""
    avant = None
    while texte != avant:  # un remplacement peut révéler un autre motif
        avant = texte
        for nom, motif in MOTIFS.items():
            texte, n = motif.subn(f"[{nom}]", texte)
            compteur[nom] += n
        texte, n = NOM.subn(r"\1 [NOM]", texte)
        compteur["NOM"] += n
    return texte


def identifiants_restants(texte):
    return [nom for nom, motif in {**MOTIFS, "NOM": NOM}.items() if motif.search(texte)]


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
