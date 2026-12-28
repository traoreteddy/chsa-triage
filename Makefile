.PHONY: install check format qualite data notebook mlflow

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
