"""Lecture d'un fichier de configuration TOML (dossier `configs/`)."""

import re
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


GAIN_MINIMAL = 0.01


def retenir(chemin: Path, resultats: list[dict[str, float]]) -> Path:
    """Règle fixée avant les essais : on ne change de réglages que si la perte de validation baisse de plus de 0,01.

    Renvoie la configuration à utiliser : celle de départ, ou une nouvelle, écrite à côté.
    """
    config = lire_config(chemin)
    depart = {"lr": config.sft.lr, "r": config.sft.r}
    actuel = next((x for x in resultats if x["lr"] == depart["lr"] and x["r"] == depart["r"]), None)
    if actuel is None:
        raise ValueError("Les réglages de départ doivent faire partie des essais")
    meilleur = min(resultats, key=lambda x: x["perte_validation"])
    if actuel["perte_validation"] - meilleur["perte_validation"] <= GAIN_MINIMAL:
        return chemin
    lr, r = meilleur["lr"], int(meilleur["r"])
    avant, sft, apres = re.split(r"(?ms)(^\[sft\]\n.*?)(?=^\[)", Path(chemin).read_text(encoding="utf-8"), maxsplit=1)
    for cle, valeur in (("lr", f"{lr:g}"), ("r", str(r)), ("alpha", str(2 * r))):
        sft = re.sub(rf"(?m)^{cle} = \S+", f"{cle} = {valeur}", sft)
    nom = f"{config.nom}-lr{lr:.0e}-r{r}"
    avant = re.sub(r'(?m)^nom = ".*"', f'nom = "{nom}"', avant)
    sortie = Path(chemin).with_name(f"{nom}.toml")
    sortie.write_text(avant + sft + apres, encoding="utf-8")
    lue = lire_config(sortie)
    assert (lue.nom, lue.sft.lr, lue.sft.r, lue.sft.alpha, lue.dpo) == (nom, lr, r, 2 * r, config.dpo)
    return sortie
