"""Schéma des métadonnées et extraction par règles.

L'extraction est volontairement simple et prudente : elle ne lit que les textes qui
décrivent un patient et laisse un champ vide en cas de doute.
"""

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import RACINE


class Constantes(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frequence_cardiaque: int | None = Field(None, ge=20, le=300, description="battements/min")
    tension_systolique: int | None = Field(None, ge=30, le=300, description="mmHg")
    tension_diastolique: int | None = Field(None, ge=10, le=200, description="mmHg")
    frequence_respiratoire: int | None = Field(None, ge=4, le=90, description="cycles/min")
    saturation: int | None = Field(None, ge=30, le=100, description="SpO2, %")
    temperature: float | None = Field(None, ge=25, le=44, description="°C")
    glasgow: int | None = Field(None, ge=3, le=15, description="score de 3 à 15")


class Metadonnees(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(description="corpus d'origine")
    source_commit: str | None = Field(None, description="version exacte du corpus d'origine")
    licence: str
    langue: Literal["fr", "en"]
    specialite: str | None = Field(None, description="spécialité ou type de question donné par la source")
    age: int | None = Field(None, ge=0, le=120, description="en années")
    sexe: Literal["F", "M"] | None = None
    symptomes: list[str] = Field(default_factory=list, description="symptômes présents, libellés normalisés")
    antecedents: list[str] = Field(default_factory=list, description="antécédents, libellés normalisés")
    constantes: Constantes = Field(default_factory=lambda: Constantes())
    niveau_triage: Literal["urgence maximale", "urgence modérée", "urgence différée"] | None = Field(
        None, description="rempli seulement pour les cas de triage"
    )
    origine_annotation: Literal["clinicien", "examen_officiel", "expert", "institution", "ia"] = Field(
        description="qui garantit la bonne réponse"
    )
    niveau_confiance: Literal["eleve", "moyen", "faible"]
    valide_par: str | None = Field(None, description="fonction ou code du relecteur, jamais son nom")


CONFIANCE: dict[str, Literal["eleve", "moyen", "faible"]] = {
    "clinicien": "eleve",
    "examen_officiel": "eleve",
    "expert": "eleve",
    "institution": "moyen",
    "ia": "faible",
}

SYMPTOMES = {
    "douleur thoracique": r"douleurs? thoraciques?|chest pains?",
    "dyspnée": r"dyspnées?|essoufflements?|difficultés? (?:à respirer|respiratoires?)|dyspno?ea|shortness of breath",
    "fièvre": r"fièvre|fébrile|fever|febrile",
    "céphalée": r"céphalées?|maux? de tête|headaches?",
    "douleur abdominale": r"douleurs? abdominales?|abdominal pains?",
    "vomissements": r"vomissements?|vomiting",
    "nausées": r"nausées?|nausea",
    "diarrhée": r"diarrhées?|diarrh(?:o)?ea",
    "toux": r"toux|cough(?:ing)?",
    "hémoptysie": r"hémoptysies?|h(?:a)?emoptysis",
    "syncope": r"syncopes?|perte de connaissance|fainting|loss of consciousness",
    "convulsions": r"convulsions?|crises? convulsives?|seizures?",
    "confusion": r"confusion|désorientation",
    "vertiges": r"vertiges?|dizziness|vertigo",
    "palpitations": r"palpitations?",
    "éruption cutanée": r"éruptions? cutanées?|(?:skin )?rash",
    "ictère": r"ictères?|jaunisse|jaundice",
    "asthénie": r"asthénie|fatigue",
    "amaigrissement": r"amaigrissement|perte de poids|weight loss",
    "déficit moteur": r"hémiplégie|hémiparésie|déficit moteur|hemiplegia|hemiparesis",
}
ANTECEDENTS = {
    "hypertension artérielle": r"hypertension(?: artérielle)?|hypertendue?|HTA|hypertensive",
    "diabète": r"diabète|diabétique|diabetes|diabetic",
    "asthme": r"asthme|asthmatique|asthma",
    "BPCO": r"BPCO|bronchite chronique|COPD",
    "coronaropathie": r"infarctus(?: du myocarde)?|coronaropathie|angor|coronary artery disease|myocardial infarction",
    "AVC": r"AVC|accident vasculaire cérébral|stroke",
    "insuffisance cardiaque": r"insuffisance cardiaque|heart failure",
    "fibrillation atriale": r"fibrillation (?:atriale|auriculaire)|atrial fibrillation",
    "insuffisance rénale": r"insuffisance rénale|kidney disease|renal failure",
    "épilepsie": r"épilepsie|épileptique|epilepsy",
    "tabagisme": r"tabagisme|tabagique|fume(?:ur|use)|smok(?:er|ing)",
    "cancer": r"cancer|carcinome|carcinoma",
}
_NEGATION = re.compile(
    r"\b(?:pas|sans|absence|aucune?|ni|nie|no|not|denies|without)\b(?:\W+(?:d'|de|of|any|signe|signs))*\W+(?:\w+\W+){0,2}$",
    re.I,
)
_DEBUT_ANTECEDENT = re.compile(
    r"antécédents?|\bATCD\b|connue?s? pour|suivie? pour|traitée? pour|history of|known (?:for|to have)", re.I
)
_PATIENT = re.compile(
    r"\b(?:patiente?|homme|femme|enfant|nourrisson|garçon|fillette|monsieur|madame|mme|âgée? de|years?[ -]old|"
    r"(?:man|woman|boy|girl) (?:presents|comes|is brought))\b|\bM\.",
    re.I,
)
_AGE = re.compile(r"\b(\d{1,3})[ -](?:ans\b|years?[ -]old\b|year[ -]old\b)", re.I)
_SEXE = {
    "F": re.compile(r"\b(?:femme|patiente|fillette|madame|mme|woman|girl|female)\b", re.I),
    "M": re.compile(r"\b(?:homme|garçon|monsieur|man|boy|male)\b|\bM\. ", re.I),
}
_CONSTANTES = {
    "frequence_cardiaque": r"(?:\bFC|fréquence cardiaque|\bpouls|heart rate|\bpulse|\bHR)\D{0,25}?(\d{2,3})\b(?! ?mm)",
    "frequence_respiratoire": r"(?:\bFR|fréquence respiratoire|respiratory rate|respirations|\bRR)\D{0,25}?(\d{1,2})\b",
    "saturation": r"(?:SpO2|SaO2|saturation|oxygen saturation)\D{0,25}?(\d{2,3}) ?%",
    "temperature": r"(?:températures?|temperature|\bT°?|fièvre)\D{0,25}?(\d{2}(?:[.,]\d)?) ?°",
    "glasgow": r"(?:glasgow|\bGCS)\D{0,25}?(\d{1,2})\b",
}
_TENSION = re.compile(
    r"(?:\bTA|\bPA|(?:tension|pression) artérielle|blood pressure|\bBP)\D{0,25}?(\d{2,3})(?:[.,]\d)? ?/ ?(\d{1,3})",
    re.I,
)


def _presents(texte: str, lexique: dict[str, str]) -> list[str]:
    trouves = []
    for libelle, motif in lexique.items():
        for m in re.finditer(rf"\b(?:{motif})\b", texte, re.I):
            if not _NEGATION.search(texte[max(0, m.start() - 40) : m.start()]):
                trouves.append(libelle)
                break
    return trouves


def _constantes(texte: str) -> Constantes:
    valeurs: dict[str, float] = {}
    for champ, motif in _CONSTANTES.items():
        if m := re.search(motif, texte, re.I):
            valeurs[champ] = float(m.group(1).replace(",", "."))
    if m := _TENSION.search(texte):
        haute, basse = int(m.group(1)), int(m.group(2))
        if haute < 30:  # « 12/8 » est en cmHg
            haute, basse = haute * 10, basse * 10
        if basse < haute:
            valeurs |= {"tension_systolique": haute, "tension_diastolique": basse}
    resultat = Constantes()
    for champ, valeur in valeurs.items():
        try:
            Constantes.model_validate({champ: valeur})
        except ValueError:
            continue  # valeur impossible : on préfère un champ vide
        setattr(resultat, champ, valeur if champ == "temperature" else int(valeur))
    return resultat


def extraire(texte: str) -> dict:
    """Champs cliniques d'un texte ; vide si le texte ne décrit pas un patient."""
    if not texte or not _PATIENT.search(texte):
        return {}
    phrases = re.split(r"(?<=[.;\n])\s+", texte)
    passe = " ".join(p for p in phrases if _DEBUT_ANTECEDENT.search(p))
    actuel = " ".join(p for p in phrases if not _DEBUT_ANTECEDENT.search(p))
    m = _AGE.search(texte)
    premier = {s: r.search(texte) for s, r in _SEXE.items()}
    sexes = sorted((x.start(), s) for s, x in premier.items() if x)
    return {
        "age": int(m.group(1)) if m and int(m.group(1)) <= 120 else None,
        "sexe": sexes[0][1] if sexes else None,
        "symptomes": _presents(actuel, SYMPTOMES),
        "antecedents": _presents(passe, ANTECEDENTS),
        "constantes": _constantes(texte),
    }


def ecrire_schema() -> None:
    schema = json.dumps(Metadonnees.model_json_schema(), ensure_ascii=False, indent=2) + "\n"
    (RACINE / "docs" / "schema_metadonnees.json").write_text(schema, encoding="utf-8")


if __name__ == "__main__":
    ecrire_schema()
