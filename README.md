# CHSA Triage

POC d'agent IA d'aide au triage pour les urgences du Centre Hospitalier Saint-Aurélien : Qwen3-1.7B-Base, spécialisé par SFT avec LoRA, puis aligné par DPO.

> Prototype de recherche. Il n'est pas validé cliniquement et ne doit pas servir à prendre en charge des patients.

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/), Git et `make`.

```bash
make install
```

## Commandes

| Commande | Effet |
|---|---|
| `make data` | Télécharge les corpus (environ 1 Go) et construit les jeux |
| `make qualite` | Mesure la qualité de l'anonymisation |
| `make notebook` | Ouvre le notebook SFT et DPO |
| `make mlflow` | Ouvre le suivi des entraînements |
| `make essai` | Étape 2 par les scripts, en quelques pas |
| `make complet` | Étape 2 par les scripts, entraînement complet |
| `make api-test` | Lance l'API avec un modèle simulé (Docker) |
| `make check` | Style, types et tests, comme la CI |
| `make format` | Corrige le style |
| `uv run chsa-data` | Reconstruit les jeux sans télécharger |

## Structure

```
src/chsa_triage/data/   Pipeline de données
  config.py             Réglages : sources, volumes, version
  sources.py            Téléchargement et lecture
  nettoyage.py          Nettoyage, identifiants à format fixe, doublons
  anonymisation.py      Masquage des noms avec Presidio
  metadonnees.py        Schéma et extraction clinique
  preparation.py        Filtres, sélection, relecture
  formats.py            Mise en forme des exemples
  construire.py         Assemblage et contrôles
  export.py             JSONL, Parquet, fiche, manifeste, audit
  journal.py            Trace de chaque transformation
  qualite.py            Banc d'essai de l'anonymisation
  cli.py                Commande chsa-data
src/chsa_triage/entrainement/   SFT, DPO et évaluation, en scripts
src/chsa_triage/api/    API de triage, garde-fous, audit, mesure de charge
deploiement/            Docker, Compose, scripts de déploiement
configs/                Réglages d'entraînement
notebooks/              SFT avec LoRA, DPO et évaluation (étape 2), vLLM sur Colab (étape 3)
tests/                  Tests sur de faux corpus
data_manuel/            Cas de triage à faire valider par un clinicien
docs/                   Théorie, données et RGPD
data/                   Données générées (hors Git)
```

## Avancement

- [x] Pipeline de données : code et tests
- [x] Jeux de données générés (v1.1.0)
- [x] SFT avec LoRA, puis DPO : trois graines, réglages choisis sur la validation
- [x] API et vLLM testés avec le vrai modèle sur un GPU loué, latences mesurées
- [x] CI, image Docker et scripts de déploiement
- [x] Rapport technique
- [ ] Déploiement continu exécuté sur un vrai serveur
- [ ] Relecture humaine et validation clinique

## Documentation

- [Base théorique](docs/01_base_theorique.md)
- [Préparation des données](docs/02_donnees.md)
- [Justification RGPD](docs/03_rgpd.md)
- [Schéma des métadonnées](docs/04_schema_metadonnees.md)
- [Entraînement](docs/05_entrainement.md)
- [Déploiement](docs/06_deploiement.md)
