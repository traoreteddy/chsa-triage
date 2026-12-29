"""Détection de la machine : puce Apple, GPU NVIDIA ou processeur."""

import gc
import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class Machine:
    appareil: str
    nom: str
    memoire_go: float
    precision: str  # précision des poids
    amp: str | None  # précision mixte, sur NVIDIA seulement

    @property
    def dtype(self) -> torch.dtype:
        return torch.float16 if self.precision == "float16" else torch.bfloat16

    @property
    def memoire_utile(self) -> float:
        """Sur Mac, la mémoire est partagée avec le système et les applications : on compte sur la moitié."""
        return self.memoire_go if self.appareil == "cuda" else self.memoire_go / 2

    # Les lots changent avec la mémoire, mais lot x accumulation reste constant.
    @property
    def lot_sft(self) -> int:
        return 1 if self.memoire_utile < 14 else 2 if self.memoire_utile < 22 else 4

    @property
    def lot_dpo(self) -> int:
        return 1 if self.memoire_utile < 22 else 2

    @property
    def economie_memoire(self) -> bool:
        return self.memoire_utile < 22

    def resume(self) -> dict[str, str]:
        return {k: str(v) for k, v in asdict(self).items()}

    def liberer(self) -> None:
        gc.collect()
        if self.appareil == "cuda":
            torch.cuda.empty_cache()
        elif self.appareil == "mps":
            torch.mps.empty_cache()


def lire_echange(sortie: str) -> float:
    """Go de mémoire d'échange utilisés, d'après `sysctl vm.swapusage`."""
    m = re.search(r"used = ([\d.]+)M", sortie)
    return float(m.group(1)) / 1024 if m else 0.0


def echange_utilise() -> float:
    if platform.system() != "Darwin":
        return 0.0
    r = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True)
    return lire_echange(r.stdout)


def detecter() -> Machine:
    if torch.cuda.is_available():
        memoire = torch.cuda.get_device_properties(0).total_memory / 2**30
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        precision, amp = ("bfloat16", "bf16") if bf16 else ("float16", "fp16")
        return Machine("cuda", torch.cuda.get_device_name(0), round(memoire, 1), precision, amp)
    memoire = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    mps = torch.backends.mps.is_available()
    if mps:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return Machine("mps" if mps else "cpu", platform.machine(), round(memoire, 1), "bfloat16", None)
