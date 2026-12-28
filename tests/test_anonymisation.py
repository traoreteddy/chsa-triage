"""Qualité du masquage avec les vrais modèles spaCy."""

from chsa_triage.data.anonymisation import masquer_champs
from chsa_triage.data.qualite import mesurer, traiter


def test_qualite_minimale():
    m = mesurer()
    assert m["rappel_identifiants"] >= 0.95, m["oublis"]
    assert m["phrases_medicales_intactes"] == 1, m["alterees"]


def test_strategies():
    phrase = "Le patient Jean Martin tousse."
    assert traiter(phrase, "fr", "replace") == "Le patient [NOM] tousse."
    assert traiter(phrase, "fr", "mask") == "Le patient *********** tousse."
    assert traiter(phrase, "fr", "redact") == "Le patient  tousse."


def test_decoupage_des_champs():
    champs, compte, _ = masquer_champs(["Fatou Koné tousse.", "", "Signe de Babinski"], "fr")
    assert champs == ["[NOM] tousse.", "", "Signe de Babinski"]
    assert compte == {"PERSON": 1}


def test_nom_masque_partout():
    texte = "Patiente Aminata Traoré, 30 ans. Traoré refuse le traitement."
    assert "Traoré" not in traiter(texte, "fr")
