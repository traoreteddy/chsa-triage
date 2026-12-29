.PHONY: install check format qualite data notebook mlflow essai complet colab serveur api-test api-arret

install:  ## Installe le projet et les hooks Git
	uv sync
	uv run pre-commit install

check:  ## Mêmes contrôles que la CI
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	uv run pytest

format:  ## Corrige le style
	uv run ruff check --fix .
	uv run ruff format .

qualite:  ## Mesure la qualité de l'anonymisation
	uv run chsa-qualite

data:  ## Télécharge les corpus et construit les jeux
	uv run chsa-data --telecharger

notebook:  ## Ouvre le notebook SFT et DPO
	uv run --group entrainement jupyter lab notebooks/02_sft_dpo.ipynb

mlflow:  ## Ouvre l'interface MLflow
	uv run --group entrainement mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db

essai:  ## SFT, DPO et évaluation : quelques pas
	caffeinate -i uv run --group entrainement chsa-entrainer tout --config configs/essai.toml

complet:  ## Entraînement complet, graine 42
	caffeinate -i uv run --group entrainement chsa-entrainer tout --config configs/complet.toml

colab:  ## Prépare p14-colab.zip, à déposer sur un Drive privé
	rm -f p14-colab.zip
	git describe --always --dirty > COMMIT
	zip -qr p14-colab.zip src configs pyproject.toml README.md COMMIT data/processed/v1.1.0 -x '*__pycache__*'
	rm COMMIT
	@ls -lh p14-colab.zip

serveur:  ## Prépare p14-serveur.zip pour un serveur GPU loué
	rm -f p14-serveur.zip
	git describe --always --dirty > COMMIT
	zip -qr p14-serveur.zip src configs scripts pyproject.toml uv.lock .python-version README.md COMMIT data/processed/v1.1.0 -x '*__pycache__*'
	rm COMMIT
	@ls -lh p14-serveur.zip

COMPOSE_TEST = CHSA_DOSSIER_MODELE=/tmp CHSA_VERSION_MODELE=simule docker compose -f deploiement/compose.yaml -f deploiement/compose.test.yaml

api-test:  ## API complète avec un modèle simulé, sans GPU
	bash deploiement/preparer.sh
	$(COMPOSE_TEST) up -d --build --wait --wait-timeout 120

api-arret:  ## Arrête l'API de test
	$(COMPOSE_TEST) down
