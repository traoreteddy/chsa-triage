"""Extraction des métadonnées cliniques."""

import json

from chsa_triage.data.config import RACINE
from chsa_triage.data.metadonnees import Metadonnees, extraire


def test_cas_francais():
    m = extraire(
        "Une femme de 67 ans consulte pour une douleur thoracique et une dyspnée, sans fièvre. "
        "Elle a pour antécédents une HTA et un diabète. "
        "TA 85/50 mmHg, FC 118/min, FR 28/min, SpO2 89 %, température 37,2 °C, score de Glasgow à 14."
    )
    assert (m["age"], m["sexe"]) == (67, "F")
    assert m["symptomes"] == ["douleur thoracique", "dyspnée"]
    assert m["antecedents"] == ["hypertension artérielle", "diabète"]
    assert m["constantes"].model_dump() == {
        "frequence_cardiaque": 118,
        "tension_systolique": 85,
        "tension_diastolique": 50,
        "frequence_respiratoire": 28,
        "saturation": 89,
        "temperature": 37.2,
        "glasgow": 14,
    }


def test_cas_anglais():
    m = extraire("A 45-year-old man presents with headache and no fever. History of asthma. BP 120/80 mmHg, HR 72/min.")
    assert (m["age"], m["sexe"], m["symptomes"], m["antecedents"]) == (45, "M", ["céphalée"], ["asthme"])
    assert m["constantes"].tension_systolique == 120 and m["constantes"].frequence_cardiaque == 72


def test_tension_en_cmhg_et_valeur_impossible():
    c = extraire("Patient fébrile, TA 12/8, SpO2 12 %.")["constantes"]
    assert (c.tension_systolique, c.tension_diastolique, c.saturation) == (120, 80, None)


def test_texte_sans_patient():
    assert extraire("Quels sont les symptômes de l'asthme ?") == {}


def test_schema_publie_a_jour():
    publie = json.loads((RACINE / "docs" / "schema_metadonnees.json").read_text(encoding="utf-8"))
    assert publie == Metadonnees.model_json_schema()
