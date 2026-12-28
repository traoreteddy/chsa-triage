"""Téléchargement des corpus et conversion vers un format commun."""

import json
import logging
import re
import zlib

import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download

from .config import BRUT, REVISION, SOURCES, ULTRAMEDICAL_EXCLUS, ULTRAMEDICAL_LABELS

LETTRES = "ABCDE"

logger = logging.getLogger(__name__)


def telecharger():
    """Télécharge les fichiers Parquet et note la version exacte de chaque jeu."""
    versions = {}
    for nom, s in SOURCES.items():
        logger.info("Téléchargement : %s", s["repo"])
        sha = HfApi().dataset_info(s["repo"], revision=REVISION).sha
        snapshot_download(
            s["repo"], repo_type="dataset", revision=sha, allow_patterns="*.parquet", local_dir=BRUT / nom
        )
        versions[nom] = {"repo": s["repo"], "commit": sha}
    (BRUT / "versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")


def fichiers(nom, split, config=None):
    """Fichiers rangés en <config>/<split>/0000.parquet."""
    trouves = [
        f
        for f in sorted((BRUT / nom).rglob("*.parquet"))
        if f.parent.name in (split, f"partial-{split}") and (config is None or config in f.parent.parent.name.lower())
    ]
    if not trouves:
        raise FileNotFoundError(
            f"Aucun Parquet pour {nom}/{config or '*'}/{split} dans {BRUT / nom}. Relancez avec --telecharger."
        )
    return trouves


def lignes(nom, split, config=None):
    for f in fichiers(nom, split, config):
        for lot in pq.ParquetFile(f).iter_batches(batch_size=1000):
            yield from lot.to_pylist()


def lettres_correctes(valeur):
    """« C,D » -> [2, 3] ; 2 -> [2] ; ["c", "d"] -> [2, 3]."""
    if isinstance(valeur, int):
        return [valeur] if 0 <= valeur <= 4 else []
    if isinstance(valeur, (list, tuple)):
        valeur = ",".join(map(str, valeur))
    return sorted({LETTRES.index(c) for c in re.findall(r"\b[A-E]\b", str(valeur or "").upper())})


def qcm(nom, split, config=None):
    """QCM au format commun. `groupe` réunit les questions d'un même cas clinique."""
    source = f"{nom}_{config}" if config else nom
    for i, ligne in enumerate(lignes(nom, split, config)):
        cas = (ligne.get("clinical_case") or "").strip()
        yield {
            "id": f"{source}:{split}:{ligne.get('id', i)}",
            "source": source,
            "langue": "fr",
            "specialite": ligne.get("medical_subject"),
            "cas": cas,
            "question": (ligne.get("question") or "").strip(),
            "options": [(ligne.get(f"answer_{c}") or "").strip() for c in "abcde"],
            "correctes": lettres_correctes(ligne.get("correct_answers")),
            "groupe": cas or f"{source}:{split}:{ligne.get('id', i)}",
        }


def medquad():
    for i, ligne in enumerate(lignes("medquad", "train")):
        yield {
            "id": f"medquad:{i}",
            "source": "medquad",
            "langue": "en",
            "type": ligne.get("qtype") or "?",
            "question": (ligne.get("Question") or "").strip(),
            "reponse": (ligne.get("Answer") or "").strip(),
        }


def ultramedical(split, part=1.0):
    """`part` garde une fraction stable du corpus, pour limiter la mémoire."""
    for ligne in lignes("ultramedical", split):
        if zlib.crc32(str(ligne["prompt_id"]).encode()) % 1000 >= part * 1000:
            continue
        if ligne["label_type"] not in ULTRAMEDICAL_LABELS or ligne["prompt_id"].split(",")[0] in ULTRAMEDICAL_EXCLUS:
            continue
        meta = ligne.get("metadata") or {}
        yield {
            "id": f"ultramedical:{split}:{ligne['prompt_id']}",
            "source": "ultramedical",
            "langue": "en",
            "prompt": ligne["chosen"][0]["content"].strip(),
            "chosen": ligne["chosen"][-1]["content"].strip(),
            "rejected": ligne["rejected"][-1]["content"].strip(),
            "score_chosen": (meta.get("chosen") or {}).get("score"),
            "score_rejected": (meta.get("rejected") or {}).get("score"),
        }
