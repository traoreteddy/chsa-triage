"""Réglages lus dans l'environnement. Les secrets viennent de préférence d'un fichier (secrets Docker)."""

import os
from dataclasses import dataclass, field
from pathlib import Path


def secret(nom: str) -> str:
    """Valeur de `NOM_FICHIER` (chemin) ou, à défaut, de `NOM`."""
    fichier = os.getenv(f"{nom}_FICHIER")
    if fichier:
        return Path(fichier).read_text(encoding="utf-8").strip()
    return os.getenv(nom, "").strip()


@dataclass(frozen=True)
class Reglages:
    cle_api: str = field(repr=False)
    cle_vllm: str = field(repr=False)
    url_vllm: str = "http://vllm:8000/v1"
    modele: str = "chsa-triage"
    version_modele: str = "inconnue"
    journal: Path = Path("/donnees/audit.jsonl")
    delai_modele_s: float = 20.0
    requetes_par_minute: int = 60
    documentation: bool = False  # /docs, à n'ouvrir qu'en développement

    @classmethod
    def lire(cls) -> "Reglages":
        cle = secret("CHSA_CLE_API")
        if len(cle) < 24:
            raise RuntimeError("CHSA_CLE_API est absente ou trop courte (24 caractères au minimum)")
        return cls(
            cle_api=cle,
            cle_vllm=secret("CHSA_CLE_VLLM"),
            url_vllm=os.getenv("CHSA_URL_VLLM", cls.url_vllm),
            modele=os.getenv("CHSA_MODELE", cls.modele),
            version_modele=os.getenv("CHSA_VERSION_MODELE", cls.version_modele),
            journal=Path(os.getenv("CHSA_JOURNAL", str(cls.journal))),
            delai_modele_s=float(os.getenv("CHSA_DELAI_MODELE_S", cls.delai_modele_s)),
            requetes_par_minute=int(os.getenv("CHSA_REQUETES_PAR_MINUTE", cls.requetes_par_minute)),
            documentation=os.getenv("CHSA_DOCUMENTATION", "non") == "oui",
        )
