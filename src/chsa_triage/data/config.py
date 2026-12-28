"""Tous les réglages du pipeline sont ici."""

from pathlib import Path

RACINE = Path(__file__).resolve().parents[3]
BRUT = RACINE / "data" / "raw"
SORTIE = RACINE / "data" / "processed"
MANUEL = RACINE / "data_manuel"
AUDIT = RACINE / "data" / "audit"
GRAINE = 42

# À augmenter dès que le contenu des jeux change (voir docs/02).
VERSION_JEU = "1.1.0"

# Hugging Face publie une copie Parquet de chaque jeu sur cette branche.
REVISION = "refs/convert/parquet"

SOURCES = {
    "mediqal": {"repo": "ANR-MALADES/MediQAl", "langue": "fr", "licence": "CC-BY-4.0"},
    "frenchmedmcqa": {
        "repo": "nthngdy/frenchmedmcqa",
        "langue": "fr",
        "licence": "Apache-2.0 selon qanastek/frenchmedmcqa ; à confirmer pour cette copie",
    },
    "medquad": {
        "repo": "keivalya/MedQuad-MedicalQnADataset",
        "langue": "en",
        "licence": "non indiquée sur la fiche ; à vérifier",
    },
    "ultramedical": {"repo": "TsinghuaC3I/UltraMedical-Preference", "langue": "en", "licence": "MIT"},
}

# SFT : 5 000 paires d'entraînement (50 % FR, 50 % EN) + 500 de validation + 500 de test.
# Si une source manque de lignes, mediqal_mcqu complète le français.
SFT_TRAIN = {"frenchmedmcqa": 450, "mediqal_mcqu": 1250, "mediqal_mcqm": 800, "medquad": 2500}
SFT_VAL = {"frenchmedmcqa": 45, "mediqal_mcqu": 125, "mediqal_mcqm": 80, "medquad": 250}
SFT_TEST = dict(SFT_VAL)

# DPO : le français est construit à partir de QCM absents du SFT.
DPO_TRAIN = {"fr": 2000, "en": 2000}
DPO_VAL = {"fr": 200, "en": 200}
DPO_TEST = dict(DPO_VAL)
# "length" est écarté par prudence : on ne veut pas apprendre « plus long = mieux ».
ULTRAMEDICAL_LABELS = {"easy", "hard", "human"}

# Sous-corpus d'UltraMedical écartés : ils contiennent de vrais messages de patients.
ULTRAMEDICAL_EXCLUS = {"ChatDoctor", "MedInstruct-52k", "Medical-Instruct-120k"}
ULTRAMEDICAL_PART = 0.3  # fraction du train examinée

# MediQAl partage la plupart de ses cas cliniques entre train et test. On réserve cette part
# des cas à l'évaluation ; les questions de test sur les autres cas sont écartées.
PART_CAS_EVALUATION = 0.4

LONGUEUR_REPONSE = (80, 2500)  # MedQuAD, en caractères
LONGUEUR_MAX_DPO = 4000  # prompt et chaque réponse, en caractères
# Anonymisation : replace ([NOM]), mask (****) ou redact (suppression).
STRATEGIE_MASQUAGE = "replace"
MODELES_SPACY = {"fr": "fr_core_news_md", "en": "en_core_web_md"}

SEUIL_DOUBLON = 0.8  # similarité de Jaccard estimée

SYSTEME = {
    "fr": "Tu es un assistant médical. Réponds de façon exacte, claire et prudente. "
    "Tu aides les soignants, tu ne remplaces pas leur jugement.",
    "en": "You are a medical assistant. Answer accurately, clearly and cautiously. "
    "You support clinicians, you do not replace their judgement.",
}
