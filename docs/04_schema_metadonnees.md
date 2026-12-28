# Schéma des métadonnées

Chaque ligne contient `id`, les messages et un objet `metadonnees`. La définition de référence est `src/chsa_triage/data/metadonnees.py`, et le schéma JSON `schema_metadonnees.json` en est généré (`uv run python -m chsa_triage.data.metadonnees`).

| Champ | Type | Contenu |
|---|---|---|
| source | texte | Corpus d'origine |
| source_commit | texte | Version exacte du corpus |
| licence | texte | Licence de la source |
| langue | fr, en | |
| specialite | texte ou vide | Spécialité (MediQAl) ou type de question (MedQuAD) |
| age, sexe | entier ; F, M | Vide si inconnu |
| symptomes | liste | 20 symptômes normalisés en français |
| antecedents | liste | 12 antécédents normalisés |
| constantes | objet | FC, tension, FR, SpO2, température, Glasgow |
| niveau_triage | 3 niveaux ou vide | Seulement pour les cas de triage |
| origine_annotation | voir ci-dessous | Qui garantit la réponse |
| niveau_confiance | eleve, moyen, faible | Déduit de l'origine |
| valide_par | texte ou vide | Fonction du relecteur, jamais son nom |

## Niveau de confiance

| Origine | Exemple | Confiance |
|---|---|---|
| clinicien | Cas relu ou écrit pour le projet | eleve |
| examen_officiel | Corrigé d'examen (MediQAl, FrenchMedMCQA) | eleve |
| expert | Test UltraMedical | eleve |
| institution | MedQuAD | moyen |
| ia | Préférences classées par GPT-4 | faible |

## Extraction

Les champs cliniques sont remplis par règles, sans modèle de langage. Un texte qui ne décrit pas un patient les laisse vides. Les négations simples sont gérées (« sans fièvre »), et une constante impossible est ignorée. Limites : vocabulaire réduit, négations complexes et valeurs successives non gérées.
