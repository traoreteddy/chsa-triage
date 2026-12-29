"""Lecture d'un fichier de configuration TOML (dossier `configs/`)."""

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Entrainement(_Strict):
    lr: float = Field(gt=0)
    epoques: float = Field(gt=0)
    max_steps: int = Field(-1, description="-1 : pas de limite")
    eval_tous: int = Field(gt=0, description="évaluation et checkpoint tous les n pas")
    n_train: int | None = Field(None, description="vide : tout le jeu")
    n_val: int | None = None
    longueur_max: int = Field(gt=0, description="en tokens")
    lot_effectif: int = Field(gt=0, description="lot x accumulation, identique sur toutes les machines")


class ConfigSFT(_Entrainement):
    r: int = Field(gt=0)
    alpha: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)


class ConfigDPO(_Entrainement):
    beta: float = Field(gt=0)


class ConfigEvaluation(_Strict):
    n_qcm: int
    n_general: int
    n_libres: int
    n_perplexite: int
    n_preferences: int
    tokens_libres: int
    tokens_securite: int


class Essai(_Strict):
    lr: float
    r: int


class ConfigReglages(_Strict):
    n_train: int
    max_steps: int
    eval_tous: int
    essais: list[Essai]


class Config(_Strict):
    nom: str = Field(pattern=r"^[\w-]+$")
    modele: str
    version_donnees: str
    sft: ConfigSFT
    dpo: ConfigDPO
    evaluation: ConfigEvaluation
    reglages: ConfigReglages


def lire_config(chemin: Path) -> Config:
    return Config.model_validate(tomllib.loads(Path(chemin).read_text(encoding="utf-8")))
