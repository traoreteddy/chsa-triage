"""Commande `chsa-data`."""

import argparse
import json
import logging

from . import construire, sources
from .config import SORTIE

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(prog="chsa-data", description="Construit les jeux SFT, DPO et évaluation.")
    parser.add_argument("--telecharger", action="store_true", help="récupère les corpus depuis Hugging Face")
    parser.add_argument("--ecraser", action="store_true", help="remplace une version déjà construite")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
    if args.telecharger:
        sources.telecharger()
    logger.info("Construction des jeux de données")
    rapport = construire.construire(ecraser=args.ecraser)
    logger.info("Rapport :\n%s", json.dumps(rapport, ensure_ascii=False, indent=2))
    if rapport["manques"]:
        logger.warning("Volumes inférieurs à la cible : %s", rapport["manques"])
    logger.info("Fichiers écrits dans %s", SORTIE / f"v{rapport['version']}")


if __name__ == "__main__":
    main()
