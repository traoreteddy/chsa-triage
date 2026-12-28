# Étape 1 : préparation des données

Voir aussi : [justification RGPD](03_rgpd.md) et [schéma des métadonnées](04_schema_metadonnees.md).

## Lancer

```bash
make install
make qualite     # mesure l'anonymisation
make data        # télécharge et construit
```

Pour reconstruire sans télécharger : `uv run chsa-data`. Les réglages sont dans `src/chsa_triage/data/config.py`.

## Sources

| Corpus | Langue | Usage | Licence |
|---|---|---|---|
| [ANR-MALADES/MediQAl](https://huggingface.co/datasets/ANR-MALADES/MediQAl) | FR | SFT, DPO, évaluation | CC-BY-4.0 (citer les auteurs) |
| [nthngdy/frenchmedmcqa](https://huggingface.co/datasets/nthngdy/frenchmedmcqa) | FR | SFT, évaluation | Apache-2.0 selon qanastek/frenchmedmcqa, à confirmer pour cette copie |
| [keivalya/MedQuad-MedicalQnADataset](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset) | EN | SFT | Non indiquée sur la fiche, à vérifier |
| [TsinghuaC3I/UltraMedical-Preference](https://huggingface.co/datasets/TsinghuaC3I/UltraMedical-Preference) | EN | DPO, évaluation | MIT |

## Volumes visés

| Jeu | Train | Val | Test |
|---|---|---|---|
| SFT (50 % FR, 50 % EN) | 5 000 | 500 | 500 |
| DPO (50 % FR, 50 % EN) | 4 000 | 400 | 400 |

Évaluations cliniques séparées, jamais utilisées à l'entraînement :

- `evaluation/qcm_fr` : questions tirées des tests de MediQAl et FrenchMedMCQA (5 850) ;
- `evaluation/preferences_en` : test UltraMedical, corrigé par des experts (367) ;
- `evaluation/triage` : cas de triage validés par un clinicien, vide au départ.

## Chaîne de traitement

1. Lecture des jeux d'évaluation, en premier.
2. Nettoyage : Unicode, espaces, balises HTML.
3. Masquage des identifiants à format fixe par expressions régulières.
4. Rejets : réponse absente, simple tableau de fréquences, question fondée sur une image, longueur hors limites, préférence non nette.
5. Sélection sans doublon ni cas clinique partagé entre jeux (MinHash, seuil 0,8), avec masquage des noms par Presidio.
6. Mise en forme, métadonnées et contrôle final.

**DPO français :** *chosen* est la bonne réponse du QCM, *rejected* la même avec une seule option fausse.
**DPO anglais :** UltraMedical, sans les paires « length » ni les sous-corpus de messages de patients.

## Fichiers produits

```
data/processed/v1.1.0/     Jeux en JSONL et Parquet, README.md, manifeste.json
data/audit/v1.1.0/         journal.jsonl, noms_a_relire.csv, relecture.csv
```

Chargement : `load_dataset("data/processed/v1.1.0", "sft")`, ou `"dpo"`, `"eval_qcm_fr"`...

## Traçabilité et versions

- `journal.jsonl` décrit chaque exemple examiné et passé au nettoyage : étapes, empreintes avant et après, nombre de masquages, motif de rejet. Il ne contient aucune valeur masquée. Les paires UltraMedical non tirées au sort ou de type « length » sont ignorées à la lecture et n'y figurent pas.
- `manifeste.json` fixe la version de chaque source, les outils, les réglages et l'empreinte SHA-256 de chaque fichier.
- Le pipeline refuse de remplacer une version par un contenu différent. Il faut augmenter `VERSION_JEU`.

## Ce que la version 1.0.0 a appris

La relecture des vraies données a révélé des défauts que les tests sur faux corpus ne montraient pas.

| Constat | Mesure | Correction en 1.1.0 |
|---|---|---|
| Termes médicaux masqués comme des noms | 331 textes distincts masqués, beaucoup à tort | Listes de mots courants, prénoms et éponymes |
| Messages de patients dans UltraMedical | ChatDoctor, MedInstruct-52k, Medical-Instruct-120k | Sous-corpus exclus |
| Cas cliniques communs au train et au test de MediQAl | 3 105 questions MCQU d'entraînement sur 3 935 avec cas | 40 % des cas réservés à l'évaluation |
| Réponse préférée plus longue en DPO anglais | 85 % des paires | Équilibrage : 52 % |
| Caractères abîmés dans MediQAl | « Ïdème », « bržlure » | Réparation |
| Peu de cas cliniques en SFT français | 3 % | 29 % |

**Conséquences.** L'évaluation française n'est plus le test officiel complet : les scores ne sont pas comparables à ceux publiés. Les questions ouvertes (OEQ) de MediQAl ne sont pas protégées contre les fuites et ne doivent pas servir à évaluer.

## Validation clinique

1. Ouvrir `data/audit/v1.1.0/relecture.csv` : jusqu'à 300 exemples, dont 200 paires DPO.
2. Le clinicien remplit `decision` (`valide` ou `exclure`) et `relu_par` (une fonction, pas un nom).
3. Enregistrer le fichier sous `data_manuel/relecture.csv`, au format CSV avec séparateur point-virgule.
4. Augmenter `VERSION_JEU` et relancer `uv run chsa-data`.

Un exemple exclu est remplacé. Un exemple validé passe en confiance élevée, sauf si son texte a changé depuis la relecture.

## Cas de triage

Les corpus publics n'en contiennent pas. Les fichiers `data_manuel/triage_*.jsonl` (sft, dpo, eval) reçoivent les cas écrits à la main. Les exemples fournis sont des brouillons **non validés** : ils sont ignorés tant que `statut` ne vaut pas `valide` et que `valide_par` est vide.
