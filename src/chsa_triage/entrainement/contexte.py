"""Tout ce que partagent l'entraînement et l'évaluation : réglages, données, tokenizer, MLflow."""

import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # aucun envoi de statistiques d'usage
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# Sur Mac : échouer franchement plutôt que déborder sur le disque, ce qui rend l'entraînement interminable.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.8")

import mlflow
import torch
import transformers
from peft import AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import donnees
from .config import Config
from .machine import Machine, detecter, echange_utilise

logger = logging.getLogger(__name__)

# ChatML simple, sans le bloc <think> que peut ajouter le gabarit de Qwen3.
# La réponse se termine par <|endoftext|>, que le modèle de base connaît déjà. Avec <|im_end|>, qu'il n'a
# presque jamais vu, un entraînement LoRA court produit des tokens rares au lieu de s'arrêter.
# Enregistré avec l'adaptateur : vLLM utilisera le même gabarit.
FIN = "<|endoftext|>"
GABARIT = (
    "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] }}"
    "{% if m['role'] == 'assistant' %}{{ '<|endoftext|>' }}{% else %}{{ '<|im_end|>' + '\\n' }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def charger_tokenizer(modele: str) -> Any:
    t = AutoTokenizer.from_pretrained(modele)
    t.chat_template = GABARIT
    t.eos_token = FIN
    t.pad_token = FIN  # sans effet sur la perte : le remplissage est masqué
    return t


@dataclass
class Contexte:
    config: Config
    machine: Machine
    sorties: Path
    jeux: dict[str, list[donnees.Exemple]]
    tokenizer: Any
    etiquettes: dict[str, str]
    contamination: dict[str, dict[str, int]]

    def modele(self, adaptateur: Path | None = None, entrainable: bool = False) -> Any:
        dtype = self.machine.dtype
        if adaptateur is None:
            m = AutoModelForCausalLM.from_pretrained(self.config.modele, dtype=dtype)
        else:
            m = AutoPeftModelForCausalLM.from_pretrained(str(adaptateur), dtype=dtype, is_trainable=entrainable)
        m.config.use_cache = not entrainable
        return m.to(self.machine.appareil)

    def invite(self, prompt: list[dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)

    def final(self, nom: str) -> Path:
        return self.sorties / nom / "final"


def _commit(racine: Path) -> str:
    """Version du code : lue dans Git, ou dans le fichier COMMIT de l'archive Colab."""
    fichier = racine / "COMMIT"
    if not (racine / ".git").exists() and fichier.exists():
        return fichier.read_text(encoding="utf-8").strip()
    try:
        r = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=racine, capture_output=True, text=True)
    except OSError:
        return "inconnu"
    return r.stdout.strip() or "inconnu"


def preparer(config: Config, racine: Path) -> Contexte:
    jeux, manifeste = donnees.charger(racine / "data" / "processed" / f"v{config.version_donnees}")
    contamination = donnees.decontaminer(jeux)
    logger.info("Contamination retirée : %s", contamination)
    machine = detecter()
    logger.info("Machine : %s", machine)
    if machine.memoire_go < 14:
        logger.warning("Moins de 14 Go de mémoire : le DPO sera probablement impossible sur cette machine")

    echange = echange_utilise()
    if echange > 8:
        logger.warning(
            "%.0f Go de mémoire d'échange déjà utilisés : l'entraînement sera très lent. "
            "Fermez des applications et des notebooks, ou redémarrez le Mac.",
            echange,
        )

    (racine / "mlflow").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{racine / 'mlflow' / 'mlflow.db'}")
    experience = f"chsa-etape2-{config.nom}"
    if mlflow.get_experiment_by_name(experience) is None:
        mlflow.create_experiment(experience, artifact_location=(racine / "mlflow" / "artefacts").as_uri())
    mlflow.set_experiment(experience)

    sorties = racine / "models" / config.nom
    sorties.mkdir(parents=True, exist_ok=True)
    etiquettes = {
        "modele": config.modele,
        "machine": f"{machine.appareil} {machine.memoire_go} Go",
        "commit": _commit(racine),
        "donnees_version": manifeste["version"],
        "sha256_sft_train": manifeste["sha256"]["sft/train.jsonl"][:16],
        "sha256_dpo_train": manifeste["sha256"]["dpo/train.jsonl"][:16],
        "versions": f"torch {torch.__version__}, transformers {transformers.__version__}",
    }
    return Contexte(config, machine, sorties, jeux, charger_tokenizer(config.modele), etiquettes, contamination)
