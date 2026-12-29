"""Commande `chsa-entrainer`."""

import argparse
import logging
from pathlib import Path

from ..data.config import RACINE
from .config import lire_config

ETAPES = {
    "sft": "SFT avec LoRA",
    "dpo": "DPO à partir du modèle SFT de la même graine",
    "evaluer": "évalue la base, puis les modèles SFT et DPO disponibles",
    "bilan": "compare les modèles et vérifie les seuils",
    "reglages": "essais courts de learning rate et de rang LoRA",
    "tout": "sft, dpo, evaluer, puis bilan",
}


def main() -> None:
    p = argparse.ArgumentParser(
        prog="chsa-entrainer",
        description="Étapes :\n" + "\n".join(f"  {k:9} {v}" for k, v in ETAPES.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("etape", choices=ETAPES)
    p.add_argument("--config", type=Path, default=RACINE / "configs" / "essai.toml")
    p.add_argument("--graines", type=int, nargs="+", default=[42])
    p.add_argument("--racine", type=Path, default=RACINE, help="dossier qui contient data/, models/ et mlflow/")
    p.add_argument("--refaire", action="store_true", help="recommence les évaluations déjà faites")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = lire_config(args.config)

    # Importés ici : l'aide et les erreurs de configuration restent immédiates.
    try:
        from . import contexte, entrainer, evaluer
    except ModuleNotFoundError as e:
        p.error(f"{e}. Installez les outils : uv sync --group entrainement")

    ctx = contexte.preparer(config, args.racine.resolve())
    for g in args.graines:
        if args.etape in ("sft", "tout"):
            entrainer.entrainer_sft(ctx, g)
        if args.etape in ("dpo", "tout"):
            entrainer.entrainer_dpo(ctx, g)
        if args.etape == "reglages":
            for x in entrainer.essayer_reglages(ctx, g):
                print(f"lr {x['lr']:g}, r {x['r']} : perte de validation {x['perte_validation']:.4f}")
    if args.etape in ("evaluer", "tout"):
        evaluer.evaluer(ctx, "base", None, args.refaire)
        for nom in (f"{e}-{g}" for g in args.graines for e in ("sft", "dpo")):
            if (ctx.final(nom) / "adapter_config.json").exists():
                evaluer.evaluer(ctx, nom, ctx.final(nom), args.refaire)
    if args.etape in ("bilan", "tout"):
        print(evaluer.bilan(ctx, args.graines))


if __name__ == "__main__":
    main()
