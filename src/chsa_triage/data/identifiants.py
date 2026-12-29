"""Masquage des identifiants à format fixe. Sans dépendance : l'API l'utilise aussi."""

import re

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
