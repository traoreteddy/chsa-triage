"""SFT avec LoRA, DPO et essais de réglages, avec reprise après interruption."""

import hashlib
import json
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import transformers
from datasets import Dataset
from peft import LoraConfig
from transformers import EarlyStoppingCallback, TrainerCallback
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

from .config import ConfigDPO, ConfigSFT
from .contexte import FIN, GABARIT, Contexte
from .donnees import Exemple, extrait

logger = logging.getLogger(__name__)
COUCHES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PATIENCE = 3


class Chrono(TrainerCallback):
    """Mesure la durée d'un pas, sans compter les évaluations ni le premier pas."""

    def __init__(self) -> None:
        self.durees: list[float] = []
        self.debut = 0.0

    def on_step_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        self.debut = time.time()

    def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        self.durees.append(time.time() - self.debut)

    @property
    def par_pas(self) -> float:
        return float(np.median(self.durees[1:] or self.durees or [0.0]))


def _jeu(lignes: list[Exemple], colonnes: list[str]) -> Dataset:
    return Dataset.from_list([{c: x[c] for c in colonnes} for x in lignes])


def _arguments(ctx: Contexte, nom: str, r: ConfigSFT | ConfigDPO, lot: int, graine: int) -> dict[str, Any]:
    m = ctx.machine
    return {
        "output_dir": str(ctx.sorties / nom),
        "run_name": nom,
        "seed": graine,
        "data_seed": graine,
        "learning_rate": r.lr,
        "num_train_epochs": r.epoques,
        "max_steps": r.max_steps,
        "max_length": r.longueur_max,
        "per_device_train_batch_size": lot,
        "per_device_eval_batch_size": lot,
        "gradient_accumulation_steps": max(1, r.lot_effectif // lot),
        "activation_checkpointing": m.economie_memoire,
        "warmup_steps": 0.03,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "optim": "adamw_torch",
        "bf16": m.amp == "bf16",
        "fp16": m.amp == "fp16",
        "torch_empty_cache_steps": 1 if m.appareil == "mps" else None,
        "use_cpu": m.appareil == "cpu",
        "dataloader_pin_memory": m.appareil == "cuda",
        "logging_steps": min(10, max(1, r.eval_tous // 5)),
        "eval_strategy": "steps",
        "eval_steps": r.eval_tous,
        "save_strategy": "steps",
        "save_steps": r.eval_tous,
        "save_total_limit": 3,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "mlflow",
    }


def verifier_masque(trainer: Any, lignes: list[Exemple], tokenizer: Any, n: int = 8) -> None:
    """La perte ne doit porter que sur la réponse, token de fin compris."""
    n = min(n, len(lignes))
    lot = trainer.data_collator([trainer.train_dataset[i] for i in range(n)])
    for i in range(n):
        appris = tokenizer.decode(lot["labels"][i][lot["labels"][i] != -100].tolist()).strip()
        attendu = (lignes[i]["completion"][0]["content"] + FIN).strip()
        # Une réponse trop longue peut être coupée : elle doit au moins commencer au bon endroit.
        if appris != attendu and not (appris and attendu.startswith(appris)):
            raise RuntimeError(f"Masque de perte incorrect pour {lignes[i]['id']}")


def verifier_reference(trainer: Any) -> None:
    """Avant le DPO, le modèle et sa référence sont identiques : la perte vaut log 2."""
    perte = trainer.evaluate()["eval_loss"]
    logger.info("Perte DPO avant entraînement : %.3f (attendu : 0.693)", perte)
    if abs(perte - math.log(2)) > 0.02:
        raise RuntimeError("Le modèle de référence n'est pas le modèle SFT")


def creer_sft(ctx: Contexte, nom: str, r: ConfigSFT, graine: int, rappels: tuple[TrainerCallback, ...] = ()) -> Any:
    lignes = extrait(ctx.jeux["sft/train"], r.n_train)
    lora = LoraConfig(r=r.r, lora_alpha=r.alpha, lora_dropout=r.dropout, task_type="CAUSAL_LM", target_modules=COUCHES)
    transformers.set_seed(graine)
    trainer = SFTTrainer(
        model=ctx.modele(entrainable=True),
        args=SFTConfig(**_arguments(ctx, nom, r, ctx.machine.lot_sft, graine), completion_only_loss=True),
        processing_class=ctx.tokenizer,
        peft_config=lora,
        train_dataset=_jeu(lignes, ["prompt", "completion"]),
        eval_dataset=_jeu(extrait(ctx.jeux["sft/val"], r.n_val), ["prompt", "completion"]),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=PATIENCE), *rappels],
    )
    verifier_masque(trainer, lignes, ctx.tokenizer)
    return trainer


def creer_dpo(ctx: Contexte, nom: str, r: ConfigDPO, depart: Path, graine: int) -> Any:
    colonnes = ["prompt", "chosen", "rejected"]
    transformers.set_seed(graine)
    return DPOTrainer(
        model=ctx.modele(depart, entrainable=True),
        args=DPOConfig(**_arguments(ctx, nom, r, ctx.machine.lot_dpo, graine), beta=r.beta),
        processing_class=ctx.tokenizer,
        train_dataset=_jeu(extrait(ctx.jeux["dpo/train"], r.n_train), colonnes),
        eval_dataset=_jeu(extrait(ctx.jeux["dpo/val"], r.n_val), colonnes),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=PATIENCE)],
    )


def _run_existe(run_id: str) -> bool:
    """Faux si la base MLflow a été perdue : les checkpoints restent alors utilisables dans un nouveau run."""
    try:
        mlflow.get_run(run_id)
    except mlflow.exceptions.MlflowException:
        logger.warning("Run MLflow %s introuvable : la suite ira dans un nouveau run", run_id)
        return False
    return True


def lancer(
    ctx: Contexte,
    trainer: Any,
    nom: str,
    r: ConfigSFT | ConfigDPO,
    etape: str,
    controle: Callable[[Any], None] | None = None,
) -> Chrono:
    """Entraîne dans un run MLflow. Après une coupure, reprend au dernier checkpoint, dans le même run."""
    dossier = ctx.sorties / nom
    dossier.mkdir(parents=True, exist_ok=True)
    memo = dossier / "run_mlflow.txt"
    points = sorted(dossier.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    reprise = str(points[-1]) if points and memo.exists() else None
    options = {"run_name": nom}
    if reprise and _run_existe(memo.read_text().strip()):
        options = {"run_id": memo.read_text().strip()}
    chrono = Chrono()
    trainer.add_callback(chrono)
    mlflow.end_run()
    with mlflow.start_run(**options) as run:
        memo.write_text(run.info.run_id)
        mlflow.set_tags(ctx.etiquettes | {"etape": etape, "repris": str(bool(reprise))})
        mlflow.log_dict(
            {"reglages": r.model_dump(), "machine": ctx.machine.resume(), "contamination": ctx.contamination},
            "reglages.json",
        )
        # Paramètres filtrables dans MLflow, en plus de ceux que TRL enregistre déjà.
        mlflow.log_params({f"chsa_{k}": v for k, v in r.model_dump().items()})
        if reprise:
            logger.info("Reprise depuis %s", Path(reprise).name)
        elif controle:
            controle(trainer)
        trainer.train(resume_from_checkpoint=reprise)
        mlflow.log_metrics({"secondes_par_pas": chrono.par_pas, "pas_effectues": trainer.state.global_step})
        if trainer.state.best_metric is not None:
            mlflow.log_metric("meilleure_perte_validation", trainer.state.best_metric)
        ecart = ecart_surapprentissage(trainer.state.log_history)
        if ecart is not None:
            mlflow.log_metric("ecart_validation_entrainement", ecart)
        historique = dossier / "historique.json"
        historique.write_text(json.dumps(trainer.state.log_history, indent=2))
        tracer(historique, nom)
        mlflow.log_artifact(str(historique))
        mlflow.log_artifact(str(dossier / "courbes.png"))
    logger.info("%s : %.1f s par pas, %d pas", nom, chrono.par_pas, trainer.state.global_step)
    return chrono


def ecart_surapprentissage(historique: list[dict[str, float]]) -> float | None:
    """Perte de validation moins perte d'entraînement en fin de course : un écart qui grandit alerte."""
    train = [x["loss"] for x in historique if "loss" in x]
    val = [x["eval_loss"] for x in historique if "eval_loss" in x]
    return val[-1] - float(np.mean(train[-5:])) if train and val else None


def tracer(historique: Path, nom: str) -> None:
    h = json.loads(historique.read_text())
    fig, ax = plt.subplots(figsize=(7, 4))
    for cle, libelle, couleur, marque in (
        ("loss", "Entraînement", "#8a8f98", None),
        ("eval_loss", "Validation", "#1f5fbf", "o"),
    ):
        points = [(x["step"], x[cle]) for x in h if cle in x]
        ax.plot([p[0] for p in points], [p[1] for p in points], color=couleur, marker=marque, label=libelle)
    ax.set(title=nom, xlabel="Pas", ylabel="Perte")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(historique.parent / "courbes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _enregistrer(ctx: Contexte, trainer: Any, nom: str) -> Path:
    final = ctx.final(nom)
    # « default » seulement : le DPO ajoute une copie de référence qui ne sert plus.
    trainer.model.save_pretrained(str(final), selected_adapters=["default"])
    ctx.tokenizer.save_pretrained(str(final))
    return final


def _deja_fait(ctx: Contexte, nom: str, r: ConfigSFT | ConfigDPO, depart: Path | None = None) -> bool:
    """Vrai si ce modèle existe avec les mêmes réglages. Sinon, l'ancien dossier est mis de côté."""
    dossier = ctx.sorties / nom
    poids = "" if depart is None else hashlib.sha256((depart / "adapter_model.safetensors").read_bytes()).hexdigest()
    elements = [ctx.config.modele, r.model_dump_json(), GABARIT, poids]
    elements += [ctx.etiquettes["sha256_sft_train"], ctx.etiquettes["sha256_dpo_train"]]
    signature = hashlib.sha256("\n".join(elements).encode()).hexdigest()
    fichier = dossier / "signature.txt"
    if dossier.exists() and (not fichier.exists() or fichier.read_text() != signature):
        ancien = dossier.with_name(f"{nom}.ancien-{time.strftime('%Y%m%d-%H%M%S')}")
        dossier.rename(ancien)
        logger.warning("Réglages modifiés : l'ancien %s est conservé dans %s", nom, ancien.name)
    dossier.mkdir(parents=True, exist_ok=True)
    fichier.write_text(signature)
    fait = (ctx.final(nom) / "adapter_config.json").exists()
    if fait:
        logger.info("%s est déjà entraîné avec ces réglages", nom)
    return fait


def entrainer_sft(ctx: Contexte, graine: int) -> Path:
    nom = f"sft-{graine}"
    if _deja_fait(ctx, nom, ctx.config.sft):
        return ctx.final(nom)
    trainer = creer_sft(ctx, nom, ctx.config.sft, graine)
    lancer(ctx, trainer, nom, ctx.config.sft, "sft")
    final = _enregistrer(ctx, trainer, nom)
    del trainer
    ctx.machine.liberer()
    return final


def entrainer_dpo(ctx: Contexte, graine: int) -> Path:
    nom, depart = f"dpo-{graine}", ctx.final(f"sft-{graine}")
    if not (depart / "adapter_config.json").exists():
        raise FileNotFoundError(f"Modèle SFT introuvable dans {depart}. Lancez d'abord l'étape sft.")
    if _deja_fait(ctx, nom, ctx.config.dpo, depart):
        return ctx.final(nom)
    trainer = creer_dpo(ctx, nom, ctx.config.dpo, depart, graine)
    lancer(ctx, trainer, nom, ctx.config.dpo, "dpo", controle=verifier_reference)
    final = _enregistrer(ctx, trainer, nom)
    del trainer
    ctx.machine.liberer()
    return final


def essayer_reglages(ctx: Contexte, graine: int) -> list[dict[str, float]]:
    """Essais courts comparés sur la validation, jamais sur l'évaluation."""
    c = ctx.config.reglages
    resultats = []
    for e in c.essais:
        nom = f"reglage-lr{e.lr:g}-r{e.r}-{graine}"
        r = ctx.config.sft.model_copy(
            update={
                "lr": e.lr,
                "r": e.r,
                "alpha": 2 * e.r,
                "n_train": c.n_train,
                "max_steps": c.max_steps,
                "eval_tous": c.eval_tous,
            }
        )
        trainer = creer_sft(ctx, nom, r, graine)
        lancer(ctx, trainer, nom, r, "reglage")
        resultats.append({"lr": e.lr, "r": e.r, "perte_validation": trainer.state.best_metric})
        del trainer
        ctx.machine.liberer()
    return sorted(resultats, key=lambda x: x["perte_validation"])
