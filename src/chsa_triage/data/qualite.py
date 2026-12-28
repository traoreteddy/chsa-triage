"""Mesure la qualité de l'anonymisation sur des phrases inventées et étiquetées.

uv run chsa-qualite
"""

from collections import Counter

from .anonymisation import masquer_noms
from .nettoyage import anonymiser

# (langue, phrase, valeurs qui doivent disparaître)
PERSONNELLES = [
    ("fr", "Le patient Jean Martin, 54 ans, consulte pour une douleur thoracique.", ["Jean", "Martin"]),
    ("fr", "Fatou Koné se plaint de céphalées depuis trois jours.", ["Fatou", "Koné"]),
    ("fr", "Mme Dupont présente une dyspnée.", ["Dupont"]),
    ("fr", "Patiente nommée Amélie Rousseau, asthmatique.", ["Amélie", "Rousseau"]),
    ("fr", "Le fils du patient, Lucas, signale une chute.", ["Lucas"]),
    ("fr", "Hier, Koffi Kouassi a été admis pour une fièvre à 39 °C.", ["Koffi", "Kouassi"]),
    ("fr", "Aminata Traoré, enceinte de 32 semaines, a des contractions.", ["Aminata", "Traoré"]),
    ("fr", "Douleur abdominale chez Mohamed Benali depuis ce matin.", ["Mohamed", "Benali"]),
    ("fr", "Le Dr Lefèvre a prescrit une radiographie.", ["Lefèvre"]),
    ("fr", "Compte rendu adressé à Sophie Bernard-Leroy.", ["Sophie", "Bernard"]),
    ("fr", "Contact : 06 12 34 56 78 ou jean.martin@exemple.fr.", ["06 12", "jean.martin"]),
    ("fr", "NIR 1 85 05 78 006 084 36, vu le 12/03/2019.", ["1 85 05", "12/03/2019"]),
    ("fr", "Nguyen Thi Lan tousse depuis une semaine.", ["Nguyen", "Lan"]),
    ("fr", "Sa femme, Claire, a appelé le SAMU.", ["Claire"]),
    ("en", "The patient John Smith, 54, reports chest pain.", ["John", "Smith"]),
    ("en", "Mary Johnson was admitted yesterday with fever.", ["Mary", "Johnson"]),
    ("en", "Her brother Kevin called the nurse.", ["Kevin"]),
    ("en", "Mr. O'Connor has a history of asthma.", ["Connor"]),
    ("en", "Dr. Emily Chen ordered a chest X-ray.", ["Emily", "Chen"]),
    ("en", "Priya Patel, 29, complains of severe headache.", ["Priya", "Patel"]),
    ("en", "Call 301-496-3583 or write to a.brown@example.org.", ["301-496", "a.brown"]),
    # Tournures relevées dans les corpus, avec des noms changés.
    ("fr", "Comme son frère, Damien est né prématurément. Damien va bien.", ["Damien"]),
    ("fr", "Lucette, 42 ans, consulte pour des palpitations.", ["Lucette"]),
    ("en", "Hello! I am Rakesh Verma aged 35 years. Regards, Rakesh.", ["Rakesh", "Verma"]),
    ("en", "One of the climbers, Sarah, a 28-year-old, is affected.", ["Sarah"]),
    ("en", "Seen on March 12, 2019 by nurse Olivia.", ["March 12", "Olivia"]),
]
# (langue, phrase) : rien ne doit changer
MEDICALES = [
    ("fr", "Un homme atteint de la maladie de Parkinson prend du Modopar."),
    ("fr", "Syndrome de Guillain-Barré suspecté."),
    ("fr", "Le signe de Babinski est positif à droite."),
    ("fr", "On prescrit Augmentin et Doliprane."),
    ("fr", "Staphylococcus aureus résistant, coloration de Gram."),
    ("fr", "Maladie de Crohn iléale, score de Glasgow à 15."),
    ("fr", "A. Hépatite B\nB. Lévothyroxine\nC. Purpura rhumatoïde"),
    ("fr", "Monsieur X, 60 ans, hypertendu traité par Amlor."),
    ("fr", "Triade de Charcot, manœuvre de Lasègue négative."),
    ("fr", "Cirrhose Child-Pugh B, critères de Framingham."),
    ("fr", "TA 120/80 mmHg, FC 110/min, SpO2 94 %, température 38,5 °C."),
    ("fr", "Tétralogie de Fallot opérée, maladie de Horton probable."),
    ("fr", "Le virus d'Epstein-Barr donne la mononucléose."),
    ("fr", "Traitement par Lasilix, Kardégic et Tahor."),
    ("en", "Parkinson disease is treated with Levodopa."),
    ("en", "Guillain-Barre syndrome and Hodgkin lymphoma."),
    ("en", "What are the symptoms of Ehlers-Danlos syndrome ?"),
    ("en", "Babinski sign is positive; Glasgow Coma Scale 15."),
    ("en", "Tylenol and Augmentin were prescribed."),
    ("en", "What is (are) Wilson disease ?"),
    ("en", "Klebsiella pneumoniae was isolated on MacConkey agar."),
    ("en", "Von Willebrand disease causes bleeding."),
    # Erreurs réelles de la version 1.0.0.
    ("en", "How to prevent Deep Vein Thrombosis ?"),
    ("en", "2. **Healthy Diet:** eat fruits and vegetables."),
    ("en", "What are the treatments for Developmental Dyspraxia ?"),
    ("en", "Leukocyte Count is high. Pelvic Inflammatory Disease is possible."),
    ("fr", "Recherche d'une protéinurie de Bence Jones"),
    ("fr", "Waaler Rose latex\nEnregistrement Holter des 24 H\nEscherichia Coli"),
    ("fr", "Syndrome de Peutz Jeghers, syndrome de Pierre Robin."),
    ("en", "Ewing sarcoma and Wilms tumor occur in children."),
]


def traiter(texte: str, langue: str, strategie: str = "replace") -> str:
    return masquer_noms(anonymiser(texte, Counter()), langue, strategie)[0]


def mesurer() -> dict:
    total = masques = 0
    oublis, alterees = [], []
    for langue, phrase, valeurs in PERSONNELLES:
        resultat = traiter(phrase, langue)
        for v in valeurs:
            total += 1
            if v in resultat:
                oublis.append(f"{v} -> {resultat}")
            else:
                masques += 1
    for langue, phrase in MEDICALES:
        resultat = traiter(phrase, langue)
        if resultat != phrase:
            alterees.append(f"{phrase} -> {resultat}")
    return {
        "rappel_identifiants": round(masques / total, 3),
        "identifiants": total,
        "phrases_medicales_intactes": round(1 - len(alterees) / len(MEDICALES), 3),
        "phrases_medicales": len(MEDICALES),
        "oublis": oublis,
        "alterees": alterees,
    }


def main() -> None:
    m = mesurer()
    print(f"Identifiants masqués        : {m['rappel_identifiants']:.1%} de {m['identifiants']}")
    print(f"Phrases médicales intactes  : {m['phrases_medicales_intactes']:.1%} de {m['phrases_medicales']}")
    for titre in ("oublis", "alterees"):
        for x in m[titre]:
            print(f"  {titre} : {x}")
    langue, phrase, _ = PERSONNELLES[0]
    print("\nStratégies de masquage")
    for s in ("replace", "mask", "redact"):
        print(f"  {s:8}: {traiter(phrase, langue, s)}")


if __name__ == "__main__":
    main()
