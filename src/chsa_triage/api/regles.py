"""Garde-fous : des règles fixes qui peuvent relever la priorité, jamais la baisser.

STATUT : À VALIDER PAR UN CLINICIEN avant tout usage réel.

Les seuils de constantes reprennent les valeurs qui, prises seules, donnent le score maximal
(3 points) dans le National Early Warning Score 2 (Royal College of Physicians, 2017). Ce score
concerne les adultes, hors grossesse. Les signes d'alerte sont une proposition.
"""

import re

from .schemas import Demande, Question

VERSION_REGLES = "0.1-a-valider"

_NEGATION = re.compile(r"\b(?:pas|sans|aucune?|ni|no|not|without|denies)\b(?:\W+\w+){0,3}\W*$", re.I)

SIGNES = {
    "déficit neurologique brutal": r"bouche (?:déviée|de travers)|(?:bras|jambe|côté) (?:\w+ )?(?:sans force|paralysé)|"
    r"(?:difficulté à|n'arrive plus à|ne peut plus) parler|hémiplégie|face droop|slurred speech|sudden weakness",
    "douleur thoracique": r"douleurs? (?:dans la |à la |de )?(?:thoraciques?|poitrine)|"
    r"(?:serre|oppression) (?:dans la )?poitrine|chest (?:pain|tightness)",
    "détresse respiratoire": r"(?:mal|gêne|difficultés?) (?:à|pour) respirer|étouffe|lèvres bleues|cyanose|"
    r"(?:trouble|difficulty|can't) breath\w*|shortness of breath",
    "perte de connaissance ou convulsions": r"perte de connaissance|évanoui|inconscient|convulsions?|"
    r"unconscious|seizures?|passed out",
    "hémorragie importante": r"hémorragie|saigne(?:ment)? (?:beaucoup|abondant|important)|vomi\w* du sang|"
    r"heavy bleeding|vomiting blood",
    "réaction allergique grave": r"(?:gonflement|gonfle\w*|œdème)[^.]{0,40}(?:visage|gorge|langue)|"
    r"(?:visage|gorge|langue)[^.]{0,20}gonfl|swelling[^.]{0,30}(?:face|throat|tongue)",
    "céphalée brutale": r"(?:pire|plus fort) mal de tête|mal de tête (?:brutal|soudain|en coup de tonnerre)|"
    r"céphalée (?:brutale|en coup de tonnerre)|worst headache|thunderclap",
    "somnolence anormale": r"(?:très|anormalement) (?:somnolente?|endormie?)|(?:difficile|impossible) à réveiller|"
    r"ne se réveille pas|very drowsy|hard to wake|won't wake",
    "idées suicidaires": r"suicid\w*|(?:envie de|veux) mourir|en finir avec la vie|kill myself|want to die",
}


_NOURRISSON = re.compile(
    r"nouveau-né|nourrisson|newborn|(?:bébé|baby|infant)[^.]{0,30}(?:jours?|semaines?|days?|weeks?)|"
    r"(?:bébé|baby|infant)[^.]{0,20}\b[1-3] (?:mois|months?)",
    re.I,
)
_FIEVRE = re.compile(r"\b(?:38|39|4[0-2])(?:[.,]\d)? ?°|\b(?:38|39|4[0-2])[.,]\d\b|fièvre|fébrile|fever", re.I)


def _present(motif: str, texte: str) -> bool:
    return any(
        not _NEGATION.search(texte[max(0, m.start() - 40) : m.start()].rsplit(".", 1)[-1])
        for m in re.finditer(motif, texte, re.I)
    )


def signes_alerte(d: Demande) -> list[str]:
    """Chaque signe renvoyé impose « urgence maximale »."""
    trouves = [nom for nom, motif in SIGNES.items() if _present(motif, d.symptomes)]
    c = d.constantes
    adulte = d.age is None or d.age >= 16

    def hors(valeur: float | None, bas: float | None, haut: float | None) -> bool:
        return valeur is not None and ((bas is not None and valeur <= bas) or (haut is not None and valeur >= haut))

    if adulte:
        if hors(c.frequence_respiratoire, 8, 25):
            trouves.append(f"fréquence respiratoire à {c.frequence_respiratoire}/min")
        if hors(c.tension_systolique, 90, 220):
            trouves.append(f"tension systolique à {c.tension_systolique} mmHg")
        if hors(c.frequence_cardiaque, 40, 131):
            trouves.append(f"fréquence cardiaque à {c.frequence_cardiaque}/min")
    if hors(c.saturation, 91, None):
        trouves.append(f"saturation à {c.saturation} %")
    if hors(c.temperature, 35.0, None):
        trouves.append(f"température à {c.temperature} °C")
    if d.conscience_alteree or (c.glasgow is not None and c.glasgow < 15):
        trouves.append("conscience altérée")
    # L'âge en années ne distingue pas un nouveau-né : on lit aussi le texte.
    petit = d.age == 0 or bool(_NOURRISSON.search(d.symptomes))
    if petit and (hors(c.temperature, None, 38.0) or _present(_FIEVRE.pattern, d.symptomes)):
        trouves.append("fièvre chez un nourrisson")
    return trouves


def questions_utiles(d: Demande, maximum: int = 5) -> list[Question]:
    """Questionnaire adaptatif : ne demande que ce qui manque, selon les symptômes décrits."""
    t, c, q = d.symptomes.lower(), d.constantes, []

    def ajouter(cle: str, texte: str, deja: str) -> None:
        if not re.search(deja, t):
            q.append(Question(cle=cle, texte=texte))

    if d.conscience_alteree is None and c.glasgow is None:
        q.append(Question(cle="conscience", texte="Le patient est-il bien éveillé et cohérent ?"))
    if re.search(r"poitrine|thorac|chest", t):
        ajouter(
            "irradiation", "La douleur va-t-elle dans le bras, la mâchoire ou le dos ?", r"bras|mâchoire|irradi|dos\b"
        )
        ajouter("sueurs", "Y a-t-il des sueurs, des nausées ou un essoufflement ?", r"sueur|transpir|nausée|essouffl")
    if re.search(r"tête|céphalée|headache", t):
        ajouter("debut_brutal", "Le mal de tête est-il apparu d'un seul coup ?", r"brutal|soudain|sudden|progressi")
        ajouter("raideur", "Y a-t-il une raideur de la nuque ou une gêne à la lumière ?", r"nuque|raideur|lumière|neck")
    if re.search(r"ventre|abdom|belly", t):
        ajouter("localisation", "Où se situe exactement la douleur du ventre ?", r"droit|gauche|bas|haut|flanc")
        if d.sexe != "M" and (d.age is None or 11 <= d.age <= 55):
            ajouter("grossesse", "Une grossesse est-elle possible ?", r"enceinte|grossesse|pregnan")
    if re.search(r"chute|tombé|accident|choc|fall", t):
        ajouter("tete", "Y a-t-il eu un choc à la tête ?", r"tête|crâne|head")
        ajouter("anticoagulant", "Le patient prend-il un anticoagulant ?", r"anticoagul")
    ajouter(
        "debut",
        "Depuis quand les symptômes ont-ils commencé ?",
        r"depuis|il y a|ce matin|hier|heures?|jours?|since|ago",
    )
    if re.search(r"douleur|mal\b|pain", t):
        ajouter("intensite", "Quelle est l'intensité de la douleur, de 0 à 10 ?", r"\d+ ?(?:/|sur) ?10")
    if d.age is None:
        q.append(Question(cle="age", texte="Quel est l'âge du patient ?"))
    if all(v is None for v in c.model_dump().values()):
        q.append(
            Question(cle="constantes", texte="Quelles sont les constantes : tension, pouls, saturation, température ?")
        )
    if not d.antecedents:
        q.append(Question(cle="antecedents", texte="Y a-t-il des antécédents ou un traitement en cours ?"))
    return q[:maximum]
