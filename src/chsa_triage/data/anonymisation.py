"""Anonymisation des noms de personnes avec Presidio.

Les identifiants à format fixe (e-mail, téléphone, NIR...) sont déjà traités par
`nettoyage.anonymiser`. Ici, Presidio repère les noms grâce à spaCy. Utilisé seul, il
confond des termes médicaux avec des personnes (« Parkinson », « Augmentin ») : chaque
détection passe donc par `decider`, qui masque, conserve ou demande une vérification.
"""

import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

from presidio_analyzer import AnalyzerEngine, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

from .config import MODELES_SPACY, STRATEGIE_MASQUAGE

SEPARATEUR = "\n¤\n"
ENTITES = ["PERSON", "EMAIL_ADDRESS", "IBAN_CODE"]
ETIQUETTES = {"PERSON": "[NOM]", "EMAIL_ADDRESS": "[EMAIL]", "IBAN_CODE": "[IBAN]"}

DOSSIER = Path(__file__).parent


def sans_accent(mot: str) -> str:
    mot = unicodedata.normalize("NFKD", mot.lower().replace("œ", "oe").replace("æ", "ae"))
    return "".join(c for c in mot if not unicodedata.combining(c))


def _liste(nom: str) -> frozenset[str]:
    return frozenset(sans_accent(m) for m in (DOSSIER / nom).read_text(encoding="utf-8").split())


EPONYMES = _liste("eponymes.txt")  # à compléter après lecture de noms_a_relire.csv
PRENOMS = _liste("prenoms.txt")
MOTS_COURANTS = _liste("mots_courants.txt")  # produit par vocabulaire.py
_TERMES = (
    "maladies?|syndromes?|signes?|scores?|triades?|man(?:œ|oe)uvres?|critères?|classifications?|échelles?|colorations?|"
    "tests?|épreuves?|réflexes?|cellules?|corps|anémies?|lymphomes?|tumeurs?|sarcomes?|purpuras?|ligaments?|canal|"
    "artères?|virus|bacilles?|fractures?|paralysies?|chorées?|thyroïdites?|œdèmes?|stades?|indices?|sondes?|points?|"
    "disease|syndrome|sign|score|criteria|scale|stain"
)
AVANT_MEDICAL = re.compile(rf"\b(?:{_TERMES})\s+(?:de |d'|du |des |of )?(?:la |l')?(?:[\w-]+ (?:et|and) )?$", re.I)
APRES_MEDICAL = re.compile(
    r"^(?:'s)?[\s-]+(?:disease|syndrome|sign|test|score|scale|lymphoma|sarcoma|tumou?r|palsy|criteria|stain|agar|virus|angina|fissure|grass|operation)\b",
    re.I,
)
AVANT_PERSONNE = re.compile(
    r"\b(?:patiente?|nommée?|appelée?|prénommée?|named|called|fils|fille|frère|sœur|soeur|mère|père|mari|femme|compagn(?:e|on)|épou(?:x|se)|"
    r"brother|sister|son|daughter|wife|husband|mother|father|nurse|infirmi(?:er|ère)|médecin|doctor|monsieur|madame|mr|mrs|ms|smt|dear|hello|hi|bonjour|regards|thanks|"
    r"i am|i'm|my name is|je m'appelle)"
    r"(?: du patient| de la patiente)?\s*[.,:]?\s*$",
    re.I,
)
APRES_PERSONNE = re.compile(r"^,? (?:an? |âgée? de )?\d{1,3}[ -](?:ans|years?)\b", re.I)
CIVILITES = {"mme", "mlle", "monsieur", "madame", "mademoiselle", "mrs", "docteur", "professeur", "patient", "patiente"}
MOT_NOM = re.compile(r"^[A-ZÀ-Ý](?:[a-zà-ÿ'’]{2,}|[A-ZÀ-Ý]{2,})(?:-[A-ZÀ-Ý][A-Za-zà-ÿ'’]+)*$")


@lru_cache(maxsize=1)
def analyseur() -> AnalyzerEngine:
    modeles = [{"lang_code": langue, "model_name": nom} for langue, nom in MODELES_SPACY.items()]
    moteur = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy", "models": modeles}).create_engine()
    return AnalyzerEngine(nlp_engine=moteur, supported_languages=list(MODELES_SPACY))


@lru_cache(maxsize=1)
def masqueur() -> AnonymizerEngine:
    return AnonymizerEngine()  # type: ignore[no-untyped-call]


def operateurs(strategie: str) -> dict[str, OperatorConfig]:
    """replace -> [NOM] ; mask -> ******** ; redact -> suppression."""
    if strategie == "replace":
        return {e: OperatorConfig("replace", {"new_value": v}) for e, v in ETIQUETTES.items()}
    if strategie == "mask":
        reglages = {"masking_char": "*", "chars_to_mask": 100, "from_end": False}
        return {"DEFAULT": OperatorConfig("mask", reglages)}
    if strategie == "redact":
        return {"DEFAULT": OperatorConfig("redact")}
    raise ValueError(f"Stratégie inconnue : {strategie}")


def decider(texte: str, debut: int, fin: int) -> str:
    """Pour une détection PERSON : « masquer », « conserver » ou « verifier »."""
    extrait, avant, apres = texte[debut:fin], texte[max(0, debut - 60) : debut], texte[fin : fin + 30]
    if "\n" in extrait or "NOM" in extrait or avant.endswith("["):
        return "conserver"
    if re.match(rf"(?:{_TERMES})\b", extrait, re.I) or "®" in extrait + apres[:1] or re.match(r"\W*et al\b", apres):
        return "conserver"
    extrait = re.sub(r"^[A-E]\. ", "", extrait)  # lettre d'une option de QCM
    mots = [m.strip(".,;:()*®") for m in extrait.split()]
    noms = [m for m in mots if MOT_NOM.match(m) and m.lower() not in CIVILITES]
    if not noms:
        return "conserver"  # initiale, sigle court ou mot en minuscules
    morceaux = [m for m in [[sans_accent(p) for p in re.split(r"['’-]", m) if len(p) > 1] for m in noms] if m]
    if not morceaux:
        return "conserver"
    if AVANT_MEDICAL.search(avant) or APRES_MEDICAL.search(apres) or all(p in EPONYMES for m in morceaux for p in m):
        return "conserver"
    prenom = morceaux[0][0] in PRENOMS
    courants = [all(p in MOTS_COURANTS for p in m) for m in morceaux]
    contexte = bool(AVANT_PERSONNE.search(avant) or APRES_PERSONNE.search(apres))
    seul = extrait.istitle() and not re.search(r"\b(?:de|du|d'|of)\s*$", avant)
    if prenom and (contexte or len(noms) >= 2 or seul):
        return "masquer"
    if not any(courants) and (contexte or (len(noms) >= 2 and len(noms) == len(mots))):
        return "masquer"
    return "conserver" if all(courants) and not prenom else "verifier"


def _noms_propres(extrait: str) -> set[str]:
    mots = (m.strip(".,;:()*") for m in extrait.split())
    return {
        m
        for m in mots
        if len(m) >= 4 and MOT_NOM.match(m) and not {sans_accent(m)} & (EPONYMES | MOTS_COURANTS | CIVILITES)
    }


def prioritaire(extrait: str) -> bool:
    """Un prénom connu ou plusieurs mots : à relire en premier."""
    mots = [m.strip(".,;:()*") for m in extrait.split()]
    noms = [m for m in mots if MOT_NOM.match(m)]
    return any(sans_accent(m) in PRENOMS for m in mots) or (len(noms) >= 2 and extrait.istitle())


def masquer_noms(texte: str, langue: str, strategie: str = STRATEGIE_MASQUAGE) -> tuple[str, Counter[str], list[dict]]:
    """Renvoie le texte masqué, le nombre de masquages et les décisions à relire."""
    retenus: list[RecognizerResult] = []
    compte: Counter[str] = Counter()
    a_relire = []
    noms: set[str] = set()
    for r in analyseur().analyze(texte, language=langue, entities=ENTITES):
        decision = decider(texte, r.start, r.end) if r.entity_type == "PERSON" else "masquer"
        if decision == "masquer":
            retenus.append(r)
            compte[r.entity_type] += 1
            if r.entity_type == "PERSON":
                noms |= _noms_propres(texte[r.start : r.end])
        if decision != "conserver":
            contexte = texte[max(0, r.start - 50) : r.end + 50].replace("\n", " ")
            a_relire.append({"decision": decision, "extrait": texte[r.start : r.end], "contexte": contexte})
    # Un nom masqué une fois l'est partout dans le texte, même là où spaCy l'a manqué.
    for nom in sorted(noms):
        for m in re.finditer(rf"\b{re.escape(nom)}\b", texte):
            if not any(r.start <= m.start() < r.end for r in retenus):
                retenus.append(RecognizerResult("PERSON", m.start(), m.end(), 1.0))
                compte["PERSON"] += 1
    if retenus:
        resultat = masqueur().anonymize(text=texte, analyzer_results=retenus, operators=operateurs(strategie))  # type: ignore[arg-type]
        texte = resultat.text
    return texte, compte, a_relire


def masquer_champs(textes: list[str], langue: str) -> tuple[list[str], Counter[str], list[dict]]:
    """Traite plusieurs champs en un seul passage de spaCy."""
    resultat, compte, a_relire = masquer_noms(SEPARATEUR.join(textes), langue)
    champs = resultat.split(SEPARATEUR)
    if len(champs) != len(textes):
        raise RuntimeError("Le masquage a modifié le découpage des champs")
    return champs, compte, a_relire
