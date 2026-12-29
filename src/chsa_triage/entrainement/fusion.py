"""Fusionne l'adaptateur final dans Qwen3 pour le servir avec vLLM.

uv run --group entrainement python -m chsa_triage.entrainement.fusion models/complet/dpo-42/final models/fusion/v1
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer


def fusionner(adaptateur: Path, sortie: Path) -> str:
    """Écrit le modèle complet et renvoie sa version, tirée de l'empreinte de l'adaptateur."""
    if sortie.exists() and any(sortie.iterdir()):
        raise FileExistsError(f"{sortie} n'est pas vide : choisissez un autre nom de version")
    modele = AutoPeftModelForCausalLM.from_pretrained(str(adaptateur), dtype=torch.bfloat16)
    base = modele.peft_config["default"].base_model_name_or_path
    complet = modele.merge_and_unload()
    tokenizer = AutoTokenizer.from_pretrained(str(adaptateur))
    # vLLM doit s'arrêter sur le token de fin appris pendant le SFT.
    complet.config.eos_token_id = complet.generation_config.eos_token_id = tokenizer.eos_token_id
    complet.save_pretrained(str(sortie), safe_serialization=True)
    tokenizer.save_pretrained(str(sortie))
    empreinte = hashlib.sha256((adaptateur / "adapter_model.safetensors").read_bytes()).hexdigest()
    nom = adaptateur.parent.name if adaptateur.name == "final" else adaptateur.name
    version = f"{nom}-{empreinte[:12]}"
    fiche = {"version": version, "base": base, "adaptateur": str(adaptateur), "sha256_adaptateur": empreinte}
    (sortie / "version.json").write_text(json.dumps(fiche, ensure_ascii=False, indent=2), encoding="utf-8")
    return version


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("adaptateur", type=Path)
    p.add_argument("sortie", type=Path)
    a = p.parse_args()
    print("Version à mettre dans CHSA_VERSION_MODELE :", fusionner(a.adaptateur, a.sortie))
