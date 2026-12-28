"""Écriture d'une version : JSONL, Parquet, fiche, manifeste et fichiers d'audit."""

import csv
import hashlib
import json
import random
from collections import Counter
from importlib.metadata import version

import pyarrow as pa
import pyarrow.parquet as pq

from .anonymisation import prioritaire
from .config import AUDIT, GRAINE, MODELES_SPACY, SORTIE, SOURCES, STRATEGIE_MASQUAGE
from .formats import empreinte_ligne
from .journal import Journal

_MESSAGES = pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))
_LISTE = pa.list_(pa.string())
_META = pa.struct(
    [
        *[(c, pa.string()) for c in ("source", "source_commit", "licence", "langue", "specialite")],
        ("age", pa.int64()),
        ("sexe", pa.string()),
        ("symptomes", _LISTE),
        ("antecedents", _LISTE),
        (
            "constantes",
            pa.struct(
                [
                    ("frequence_cardiaque", pa.int64()),
                    ("tension_systolique", pa.int64()),
                    ("tension_diastolique", pa.int64()),
                    ("frequence_respiratoire", pa.int64()),
                    ("saturation", pa.int64()),
                    ("temperature", pa.float64()),
                    ("glasgow", pa.int64()),
                ]
            ),
        ),
        *[(c, pa.string()) for c in ("niveau_triage", "origine_annotation", "niveau_confiance", "valide_par")],
    ]
)
_TYPES = {
    "id": pa.string(),
    "prompt": _MESSAGES,
    "completion": _MESSAGES,
    "chosen": _MESSAGES,
    "rejected": _MESSAGES,
    "reponses_correctes": _LISTE,
    "niveau_attendu": pa.string(),
    "metadonnees": _META,
}
COLONNES_RELECTURE = [
    "jeu",
    "id",
    "empreinte",
    "langue",
    "confiance",
    "texte",
    "decision",
    "relu_par",
    "date",
    "remarque",
]


def resumer(lignes):
    m = [ligne["metadonnees"] for ligne in lignes]
    n = max(1, len(m))
    return {
        "lignes": len(m),
        "langues": dict(Counter(x["langue"] for x in m)),
        "sources": dict(Counter(x["source"] for x in m)),
        "confiance": dict(Counter(x["niveau_confiance"] for x in m)),
        "avec_cas_clinique": round(sum("Cas clinique :" in x["prompt"][-1]["content"] for x in lignes) / n, 3),
        "avec_symptomes": round(sum(bool(x["symptomes"]) for x in m) / n, 3),
        "avec_antecedents": round(sum(bool(x["antecedents"]) for x in m) / n, 3),
        "avec_constantes": round(sum(any(v is not None for v in x["constantes"].values()) for x in m) / n, 3),
    }


def _jsonl(lignes):
    return "".join(json.dumps(ligne, ensure_ascii=False) + "\n" for ligne in lignes)


def _csv(chemin, colonnes, lignes):
    with open(chemin, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, colonnes, delimiter=";")
        w.writeheader()
        w.writerows(lignes)


def fiche(rapport):
    """README lisible par Hugging Face (chargement avec load_dataset)."""
    configs = []
    for groupe in ("sft", "dpo"):
        configs.append(f"  - config_name: {groupe}\n    data_files:")
        for split, nom in (("train", "train"), ("validation", "val"), ("test", "test")):
            configs.append(f"      - split: {split}\n        path: {groupe}/{nom}.parquet")
    for jeu, r in rapport["jeux"].items():
        if jeu.startswith("evaluation/") and r["lignes"]:
            nom = jeu.split("/")[1]
            configs.append(
                f"  - config_name: eval_{nom}\n    data_files:\n      - split: test\n        path: {jeu}.parquet"
            )
    sources = "\n".join(
        f"| [{s['repo']}](https://huggingface.co/datasets/{s['repo']}) | {s['langue']} | {s['licence']} "
        f"| {rapport['sources'].get(n, {}).get('commit', 'inconnu')} |"
        for n, s in SOURCES.items()
    )
    jeux = "\n".join(
        f"| {j} | {r['lignes']} | {r['langues'].get('fr', 0)} | {r['langues'].get('en', 0)} |"
        for j, r in rapport["jeux"].items()
    )
    return (
        "---\nlanguage: [fr, en]\nlicense: other\npretty_name: CHSA Triage\nconfigs:\n"
        + "\n".join(configs)
        + "\n---\n\n"
        f"# CHSA Triage, version {rapport['version']}\n\n"
        "Corpus médical bilingue pour le SFT et le DPO d'un prototype d'aide au triage. "
        "Usage de recherche uniquement : ce corpus n'est pas validé pour le soin.\n\n"
        f"## Jeux\n\n| Jeu | Lignes | FR | EN |\n|---|---|---|---|\n{jeux}\n\n"
        f"## Sources et licences\n\n| Source | Langue | Licence | Version |\n|---|---|---|---|\n{sources}\n\n"
        "## Limites\n\n"
        "- Les préférences anglaises d'entraînement ont été classées par GPT-4, pas par des cliniciens.\n"
        "- Les métadonnées cliniques sont extraites par règles et peuvent être incomplètes.\n"
        "- Le masquage des noms est automatique et n'est pas infaillible.\n"
        f"- Cas de triage validés par un clinicien : {rapport['triage']['valides']}.\n"
    )


def ecrire(jeux, journal: Journal, rapport, ecraser=False):
    fichiers = {f"{nom}.jsonl": _jsonl(lignes) for nom, lignes in jeux.items()}
    empreintes = {nom: hashlib.sha256(t.encode()).hexdigest() for nom, t in fichiers.items()}
    dossier, audit = SORTIE / f"v{rapport['version']}", AUDIT / f"v{rapport['version']}"
    manifeste = dossier / "manifeste.json"
    if manifeste.exists() and not ecraser:
        ancien = json.loads(manifeste.read_text(encoding="utf-8"))["sha256"]
        if ancien != empreintes:
            raise RuntimeError(
                f"La version {rapport['version']} existe déjà avec un autre contenu. "
                "Augmentez VERSION_JEU dans config.py, ou utilisez --ecraser."
            )
    audit.mkdir(parents=True, exist_ok=True)
    for nom, t in fichiers.items():
        chemin = dossier / nom
        chemin.parent.mkdir(parents=True, exist_ok=True)
        chemin.write_text(t, encoding="utf-8")
        lignes = jeux[nom.removesuffix(".jsonl")]
        if lignes:
            schema = pa.schema([(c, _TYPES[c]) for c in lignes[0]])
            pq.write_table(pa.Table.from_pylist(lignes, schema=schema), chemin.with_suffix(".parquet"))
    contexte = {
        "strategie_masquage": STRATEGIE_MASQUAGE,
        "modeles_spacy": MODELES_SPACY,
        "outils": {p: version(p) for p in ("presidio-analyzer", "presidio-anonymizer", "spacy", "datasketch")},
    }
    manifeste.write_text(json.dumps(rapport | contexte | {"sha256": empreintes}, ensure_ascii=False, indent=2), "utf-8")
    (dossier / "README.md").write_text(fiche(rapport), encoding="utf-8")

    retenus = {ligne["id"]: nom for nom, lignes in jeux.items() for ligne in lignes}
    (audit / "journal.jsonl").write_text(_jsonl(journal.lignes(retenus)), encoding="utf-8")
    _csv(
        audit / "noms_a_relire.csv",
        ["decision", "priorite", "extrait", "occurrences", "id", "contexte"],
        _noms(journal.a_relire),
    )
    _csv(audit / "relecture.csv", COLONNES_RELECTURE, _echantillon(jeux))


def _priorite(r):
    return "haute" if r["decision"] == "masquer" or prioritaire(r["extrait"]) else "basse"


def _noms(a_relire):
    """Une ligne par nom : les masqués d'abord, puis les plus fréquents."""
    groupes: dict[tuple[str, str], dict] = {}
    for r in a_relire:
        g = groupes.setdefault(
            (r["decision"], r["extrait"].replace("\n", " ")), r | {"occurrences": 0, "priorite": _priorite(r)}
        )
        g["occurrences"] += 1
    return sorted(
        groupes.values(), key=lambda g: (g["decision"], g["priorite"] != "haute", -g["occurrences"], g["extrait"])
    )


def _echantillon(jeux):
    """Priorité au DPO : c'est le jeu dont les annotations sont les moins sûres."""
    rng, lignes = random.Random(GRAINE), []
    for jeu, n in (("dpo/train", 150), ("dpo/val", 25), ("dpo/test", 25), ("sft/train", 100)):
        for ligne in rng.sample(jeux[jeu], min(n, len(jeux[jeu]))):
            m = ligne["metadonnees"]
            texte = "\n\n".join(
                f"[{c.upper()}]\n{ligne[c][-1]['content']}"
                for c in ("prompt", "completion", "chosen", "rejected")
                if c in ligne
            )
            lignes.append(
                {
                    "jeu": jeu,
                    "id": ligne["id"],
                    "empreinte": empreinte_ligne(ligne),
                    "langue": m["langue"],
                    "confiance": m["niveau_confiance"],
                    "texte": texte,
                }
            )
    return lignes
