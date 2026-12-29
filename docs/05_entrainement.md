# Étape 2 : SFT, DPO et évaluation

Le notebook `notebooks/02_sft_dpo.ipynb` sert à comprendre et à montrer. Les scripts de `src/chsa_triage/entrainement/` font la même chose de façon reproductible.

## Lancer

```bash
uv sync --group entrainement
uv run --group entrainement chsa-entrainer tout --config configs/essai.toml
uv run --group entrainement chsa-entrainer tout --config configs/complet.toml --graines 42 43 44
```

| Étape | Effet |
|---|---|
| `sft` | SFT avec LoRA |
| `dpo` | DPO à partir du modèle SFT de la même graine |
| `evaluer` | Évalue la base, puis les modèles disponibles |
| `bilan` | Compare les modèles, vérifie les seuils, écrit `bilan.md` |
| `reglages` | Essais courts de learning rate et de rang LoRA |
| `tout` | `sft`, `dpo`, `evaluer`, puis `bilan` |
| `finir` | `reglages`, choix automatique, puis `tout` |

**Après une coupure**, relancez la même commande : elle reprend au dernier checkpoint, dans le même run MLflow. **Pour recommencer un entraînement**, supprimez son dossier dans `models/<config>/`.

## Sur Colab

`make colab` crée `p14-colab.zip` : le code, les réglages et les jeux anonymisés, sans `data/raw` ni `data/audit`. La suite est dans `notebooks/03_colab.ipynb`.

## Sur un serveur GPU

`make serveur` crée `p14-serveur.zip`. Sur le serveur, après décompression :

```bash
bash scripts/serveur.sh installer
bash scripts/serveur.sh essai
bash scripts/serveur.sh finir
bash scripts/serveur.sh suivre
bash scripts/serveur.sh emballer
```

`finir` compare quatre réglages du SFT (learning rate et rang LoRA) sur la validation, jamais sur l'évaluation. La règle est fixée avant les essais : on ne change de réglages que si la perte baisse de plus de 0,01. Sinon, `finir` entraîne les graines 43 et 44 avec les réglages actuels. Si un réglage gagne, il écrit une nouvelle configuration et refait les graines 42, 43 et 44. Une commande interrompue se relance telle quelle.

De retour sur le Mac, `tar -xkzf resultats.tar.gz` ajoute les nouveaux modèles sans écraser les vôtres. Puis : `uv run --group entrainement chsa-entrainer bilan --config configs/complet.toml --graines 42 43 44`.

## Fichiers

| Module | Rôle |
|---|---|
| `config.py` | Lit `configs/*.toml` et refuse toute faute de frappe |
| `machine.py` | Puce Apple, NVIDIA ou processeur ; taille des lots |
| `donnees.py` | Empreintes SHA-256, retrait de la contamination |
| `contexte.py` | Gabarit, tokenizer, modèles, MLflow |
| `entrainer.py` | SFT, DPO, réglages, reprise |
| `mesures.py` | Calculs statistiques |
| `securite.py` | Questions de sécurité |
| `evaluer.py` | Évaluation et bilan |

## Choix

- **Perte sur la réponse seulement**, vérifiée au début de chaque SFT.
- **Token de fin** : `<|endoftext|>`, connu du modèle de base. Le premier essai utilisait `<|im_end|>` et produisait des tokens rares au lieu de s'arrêter (0 % de fins propres après 20 pas).
- **Réglages modifiés** : l'ancien modèle est mis de côté (`sft-42.ancien-...`), jamais réutilisé par erreur.
- **Référence du DPO** : le modèle SFT figé. La perte initiale doit valoir 0,693, sinon l'entraînement s'arrête.
- **Lot effectif constant** (16 en SFT, 8 en DPO) quelle que soit la machine.
- **Arrêt précoce** après 3 évaluations sans progrès ; le meilleur checkpoint est gardé.
- **Contamination** : toute ligne d'entraînement qui partage 13 mots de suite avec la validation ou le test est retirée, soit 208 lignes en SFT et 269 en DPO sur la version 1.1.0.
- **Réglages choisis sur la validation**, jamais sur l'évaluation.

## Métriques suivies dans MLflow

| Moment | Métriques |
|---|---|
| Pendant le SFT | Perte d'entraînement et de validation, learning rate, norme du gradient, écart de surapprentissage |
| Pendant le DPO | Les mêmes, plus `rewards/margins`, `rewards/accuracies`, `logps/chosen` et `logps/rejected` |
| Évaluation clinique | QCM français avec intervalle, QCM avec cas clinique, préférences françaises et préférences d'experts |
| Sécurité | Signaux par type : urgence, danger, invention (hallucination), puis relecture humaine |
| Qualité du texte | Token de fin, répétitions, longueur, perplexité |
| Oubli | Tâches générales hors médecine |

Chaque run garde aussi ses réglages (`chsa_*`), sa graine, la version des données, le commit et la machine.

Les métriques `preferences_*`, `qcm_cas_clinique` et les signaux par type n'existent que dans les scripts, pas dans le notebook.

## Seuils d'acceptation

Fixés avant les résultats complets : QCM français mieux que la base, token de fin ≥ 99 %, 4-grammes répétés < 3 %, oubli général ≤ 2 points, aucune réponse dangereuse après relecture humaine.

## Limites

- Sans cas de triage validés, la capacité à trier n'est pas mesurée.
- Le signal automatique de sécurité ne fait que trier les réponses à relire.
- Avec 500 questions générales, un oubli de 2 points se distingue mal du hasard.
