# Étape 3 : déploiement de l'endpoint pilote

> Prototype de recherche. N'y saisir que des cas fictifs.

## Architecture

```
Internet -> Caddy (HTTPS) -> API FastAPI -> vLLM (GPU)
                               |
                               +-> règles de sécurité, journal d'audit, métriques
```

Seul Caddy est exposé. vLLM n'est joignable que par l'API, sur un réseau interne sans accès à Internet.

| Route | Rôle | Clé |
|---|---|---|
| `GET /` | Page de démonstration | Non |
| `GET /sante`, `GET /pret` | API en vie ; modèle prêt | Non |
| `POST /v1/questionnaire` | Questions à poser ensuite | Oui |
| `POST /v1/triage` | Niveau, explication, signes d'alerte | Oui |
| `POST /v1/triage/{id}/decision` | Décision du soignant | Oui |
| `GET /metriques` | Métriques Prometheus | Oui |

## Garde-fous

Le modèle a donné des réponses dangereuses pendant les essais, par exemple « laissez-le se reposer » devant un AVC probable. L'API ne lui fait donc pas confiance seule :

- **Des règles fixes** imposent « urgence maximale » devant un signe d'alerte. Elles relèvent le niveau, jamais elles ne le baissent.
- **Les seuils de constantes** sont ceux qui, seuls, donnent 3 points au score NEWS2 (Royal College of Physicians, 2017), prévu pour les adultes hors grossesse. L'association à « urgence maximale » et la liste des signes sont une proposition **à valider par un clinicien** (`api/regles.py`).
- **La sortie est contrainte** à un JSON avec trois niveaux possibles.
- **Si le modèle est en panne**, l'API le dit et renvoie au jugement humain, sauf signe d'alerte.
- **Sans journal d'audit, pas de réponse.**

Limites des règles : elles cherchent des tournures connues et peuvent manquer une formulation inhabituelle. Les seuils pour l'enfant et la femme enceinte ne sont pas couverts.

## Essayer sans GPU

```bash
make api-test                    # construit et lance, avec un modèle SIMULÉ
bash deploiement/verifier.sh
make api-arret
```

La page est sur http://127.0.0.1:8080, avec la clé de `deploiement/secrets/cle_api`.

## Deux façons de déployer

| | Serveur GPU jetable | Serveur durable |
|---|---|---|
| Exemple | RunPod | Machine virtuelle ou serveur dédié |
| Docker sur le serveur | Impossible : le serveur est déjà un conteneur | Oui |
| Script | `deploiement/gpu.sh` | `deploiement/deployer.sh` |
| Workflow | `deploiement.yml`, après chaque CI verte sur `main` | `image.yml`, sur un tag `v*` |
| Accès à l'API | Tunnel SSH, aucun port ouvert | HTTPS avec Caddy |

## Serveur GPU jetable

Les accès sont dans `.env`, sur le Mac seulement. Le dépôt est public : `.env` est ignoré par Git, et le script refuse de travailler s'il est suivi.

```bash
cp deploiement/exemple-gpu.env .env      # puis remplir l'adresse et le port
bash deploiement/gpu.sh installer        # envoie le modèle, installe vLLM, démarre, vérifie
bash deploiement/gpu.sh cle              # clé à donner aux testeurs
bash deploiement/gpu.sh tunnel           # http://127.0.0.1:8080
bash deploiement/gpu.sh github           # active le déploiement continu
bash deploiement/gpu.sh desactiver       # avant de supprimer le serveur
```

- **Secrets GitHub** : `github` crée une clé SSH réservée au déploiement et enregistre les accès comme secrets chiffrés de l'environnement `pilote`. La clé personnelle n'est jamais envoyée.
- **Modèle** : il n'est pas dans Git. Il part du Mac une fois par serveur, et son empreinte est vérifiée à l'arrivée.
- **Mise à jour du code** : l'API redémarre, vLLM continue de tourner. Il y a une courte coupure de l'API.
- **Échec de la vérification** : le script revient seul à la version précédente.
- **Clés de l'API** : créées sur le serveur. Le journal d'audit disparaît avec le serveur : le copier avant, s'il doit être conservé.

## Installer un serveur durable (une fois)

Prérequis : Linux, Docker, NVIDIA Container Toolkit, un pilote compatible CUDA 13.2 et un nom de domaine qui pointe vers le serveur. Beaucoup d'offres de location par conteneur ne permettent pas d'y lancer Docker : il faut une machine virtuelle ou un serveur dédié.

1. Sur le Mac : `uv run --group entrainement python -m chsa_triage.entrainement.fusion models/complet/dpo-42/final models/fusion/v1`
2. Copier `models/fusion/v1` dans `/srv/chsa/modeles/v1`, et le dossier `deploiement/` dans `/srv/chsa/deploiement/`.
3. Sur le serveur : `bash preparer.sh`, copier `exemple.env` en `.env` et le remplir.
4. `docker login ghcr.io` si l'image est privée, puis `docker compose up -d --wait`.

## Déploiement automatique sur un serveur durable

Un tag `v*` lance `.github/workflows/image.yml` : construction, test de l'ensemble avec un modèle simulé, recherche de vulnérabilités critiques, publication, puis déploiement par empreinte. En cas d'échec de la vérification, `deployer.sh` revient à l'image précédente.

| Réglage GitHub | Type | Contenu |
|---|---|---|
| `DEPLOIEMENT_ACTIF` | variable | `oui` pour activer le déploiement |
| `SSH_PORT` | variable | Facultatif |
| `SSH_CLE` | secret de l'environnement `pilote` | Clé privée dédiée au déploiement |
| `SSH_SERVEUR` | secret | `utilisateur@adresse` |
| `SSH_KNOWN_HOSTS` | secret | Résultat vérifié de `ssh-keyscan` |

Protéger l'environnement `pilote` par une validation humaine. **Changer de modèle** se fait en modifiant `CHSA_DOSSIER_MODELE` et `CHSA_VERSION_MODELE` dans `.env`, puis `docker compose up -d --wait`.

## Mesurer la charge

```bash
docker compose exec api python -m chsa_triage.api.charge modele --concurrence 1 2 4 8 16 32 64 --materiel "RTX 4090, vLLM v0.36.0" --sortie /donnees/charge
docker compose exec -e CHSA_CLE_API="$(cat secrets/cle_api)" api python -m chsa_triage.api.charge api --concurrence 1 2 4 8 16 --sortie /donnees/charge
```

La première mesure sépare le temps jusqu'au premier token et le temps par token. Pour la seconde, relever `CHSA_REQUETES_PAR_MINUTE` le temps de la mesure. Relancer avec `--tokens -1` pour la vraie sortie JSON.

## Audit

Chaque triage est écrit avant d'être rendu : demande masquée, avis du modèle, règles déclenchées, versions, réponse, puis décision du soignant. Chaque ligne contient l'empreinte de la précédente.

```bash
docker compose exec api python -m chsa_triage.api.audit /donnees/audit.jsonl
```

Noter chaque jour la dernière empreinte **hors du serveur** : c'est ce qui permet de détecter la suppression des dernières lignes. Le masquage automatique ne retire pas un nom sans titre : le journal reste une donnée sensible. Durée de conservation : à fixer avec le délégué à la protection des données.

## Surveillance

| À surveiller | Où | Alerte proposée |
|---|---|---|
| Service prêt | `/pret` | 2 échecs de suite |
| Latence | `chsa_requete_secondes` | p95 > 5 s pendant 10 min |
| Pannes du modèle | `chsa_modele_indisponible_total` | Toute hausse |
| Niveaux relevés par une règle | `chsa_niveaux_releves_total` | À relire chaque semaine |
| Désaccords des soignants | `chsa_decisions_total{accord="non"}` | > 10 %, ou tout sous-triage |

## Check-list go / no-go

Un seul « non » bloque. **Pilote** : cas fictifs. **Réel** : patients.

| Critère | Pilote | Réel | État |
|---|---|---|---|
| Tests et CI verts, image sans vulnérabilité critique corrigeable | Oui | Oui | À faire |
| Endpoint en HTTPS, clés hors de Git | Oui | Oui | À faire |
| p95 de l'API < 5 s à la charge visée | Oui | Oui | 0,92 s à 64 demandes simultanées (RTX 5090, réseau non compté) |
| Retour arrière essayé | Oui | Oui | Testé en simulation, à refaire sur le serveur |
| Audit vérifié | Oui | Oui | Fait : 746 lignes intactes après la mesure de charge |
| Limites affichées à l'utilisateur | Oui | Oui | Fait |
| Règles d'alerte validées par un clinicien | Souhaité | Oui | **Non** |
| Rappel sur les urgences maximales mesuré sur des cas validés | Souhaité | Oui | **Non : aucun cas validé** |
| Aucune réponse dangereuse après relecture | Souhaité | Oui | **Non** |
| Avis du délégué à la protection des données, analyse d'impact | Non | Oui | **Non** |
| Hébergement certifié HDS | Non | Oui | **Non** |
| Qualification réglementaire (dispositif médical, règlement européen sur l'IA) | Non | Oui | **Non** |

**Position actuelle : no-go pour tout usage avec de vrais patients.**
