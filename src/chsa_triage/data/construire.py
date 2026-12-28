"""Assemblage des jeux SFT, DPO et évaluation."""

import json
import logging
import random
import zlib
from collections import Counter
from collections.abc import Iterator
from typing import Any

from . import export, sources
from .anonymisation import prioritaire
from .config import (
    BRUT,
    DPO_TEST,
    DPO_TRAIN,
    DPO_VAL,
    GRAINE,
    PART_CAS_EVALUATION,
    SFT_TEST,
    SFT_TRAIN,
    SFT_VAL,
    ULTRAMEDICAL_PART,
    VERSION_JEU,
)
from .formats import contenu, empreinte_ligne, ligne_dpo, ligne_eval, ligne_sft, texte, texte_qcm
from .journal import Journal
from .nettoyage import Doublons, cle, identifiants_restants
from .preparation import (
    alterner,
    choisir,
    lire_relecture,
    lire_triage,
    masquer_exemple,
    preparer,
)

logger = logging.getLogger(__name__)
CIBLES = {
    "sft/train": SFT_TRAIN,
    "sft/val": SFT_VAL,
    "sft/test": SFT_TEST,
    "dpo/train": DPO_TRAIN,
    "dpo/val": DPO_VAL,
    "dpo/test": DPO_TEST,
}


def cas_reserve(groupe: str) -> bool:
    """Tirage stable : ce cas clinique appartient-il à l'évaluation ?"""
    return zlib.crc32(groupe.encode()) % 1000 < PART_CAS_EVALUATION * 1000


class Selection:
    """Choisit les exemples en garantissant qu'aucun texte ni cas clinique n'est partagé entre jeux."""

    def __init__(self, journal: Journal, exclus: set[str]) -> None:
        self.journal, self.exclus = journal, exclus
        self.vus = Doublons()
        self.cas_pris: set[str] = set()
        self.piles: dict[str, Iterator[dict]] = {}

    def evaluation(self) -> dict[str, list[dict]]:
        """Lue en premier : ce qui ressemble à l'évaluation n'entrera nulle part ailleurs."""
        qcm = []
        for args in (("mediqal", "test", "mcqu"), ("mediqal", "test", "mcqm"), ("frenchmedmcqa", "test")):
            for q in preparer(sources.qcm(*args), self.journal):
                if q["cas"] and not cas_reserve(q["groupe"]):
                    self.journal.rejeter(q["id"], "évaluation : cas clinique laissé à l'entraînement")
                    continue
                if q["cas"]:
                    self.cas_pris.add(q["groupe"])
                self.vus.ajouter(texte_qcm(q))
                qcm.append(q)
        dpo = list(preparer(sources.ultramedical("test"), self.journal))
        for x in dpo:
            self.vus.ajouter(x["prompt"])
        for x in qcm + dpo:
            avant = texte(x)
            masquer_exemple(x, self.journal)
            if texte(x) != avant:
                self.vus.ajouter(texte(x))
        return {"evaluation/qcm_fr": qcm, "evaluation/preferences_en": dpo}

    def charger(self) -> None:
        rng = random.Random(GRAINE)
        for nom, source in {
            "frenchmedmcqa": ("frenchmedmcqa", "train"),
            "mediqal_mcqu": ("mediqal", "train", "mcqu"),
            "mediqal_mcqm": ("mediqal", "train", "mcqm"),
        }.items():
            liste = list(preparer(sources.qcm(*source), self.journal, self.exclus))
            rng.shuffle(liste)
            # Autant de questions avec cas clinique que sans, dans la limite du disponible.
            self.piles[nom] = alterner(liste, lambda q: bool(q["cas"]))
        mq = list(preparer(sources.medquad(), self.journal, self.exclus))
        rng.shuffle(mq)
        self.piles["medquad"] = alterner(mq, lambda x: x["type"])
        for nom, split, part in (("ultra_eval", "validation", 1.0), ("ultra_train", "train", ULTRAMEDICAL_PART)):
            liste = list(preparer(sources.ultramedical(split, part), self.journal, self.exclus))
            rng.shuffle(liste)
            # La bonne réponse est plus longue dans 8 paires sur 10 : on équilibre pour ne pas
            # apprendre au modèle que « plus long = mieux ».
            self.piles[nom] = alterner(liste, lambda x: len(x["chosen"]) > len(x["rejected"]))

    def prendre(self, pile: str, n: int) -> list[dict]:
        return choisir(self.piles[pile], n, self.vus, texte, self.journal, self.cas_pris)

    def reserver(self, xs: list[dict]) -> list[dict]:
        """Réserve les cas cliniques de ce jeu : les autres jeux ne pourront plus les utiliser."""
        self.cas_pris |= {x["groupe"] for x in xs if "groupe" in x}
        return xs

    def sft(self, quotas: dict[str, int]) -> list[dict]:
        pris = []
        for nom, n in quotas.items():
            pris += self.prendre(nom, n)
        manque_fr = sum(n for nom, n in quotas.items() if nom != "medquad") - sum(x["langue"] == "fr" for x in pris)
        return self.reserver(pris + self.prendre("mediqal_mcqu", manque_fr))

    def dpo(self, quotas: dict[str, int], pile_en: str) -> list[dict]:
        fr = self.prendre("mediqal_mcqm", quotas["fr"] // 2)
        fr += self.prendre("mediqal_mcqu", quotas["fr"] - len(fr))
        return self.reserver(fr + self.prendre(pile_en, quotas["en"]))


def appliquer_relecture(jeux: dict[str, list[dict]], relecture: dict[str, dict]) -> dict[str, int]:
    """Une validation ne compte que si le texte n'a pas changé depuis la relecture."""
    bilan = Counter(exclus=sum(r["decision"] == "exclure" for r in relecture.values()))
    for lignes in jeux.values():
        for ligne in lignes:
            r = relecture.get(ligne["id"])
            if not r or r["decision"] != "valide":
                continue
            if r.get("empreinte") != empreinte_ligne(ligne):
                bilan["perimes"] += 1
                continue
            bilan["valides"] += 1
            ligne["metadonnees"] |= {
                "origine_annotation": "clinicien",
                "niveau_confiance": "eleve",
                "valide_par": r["relu_par"].strip(),
            }
    return dict(bilan)


def controler(jeux: dict[str, list[dict]], journal: Journal) -> dict[str, list[dict]]:
    """Dernier filtre : écarte toute donnée identifiante restante et toute fuite entre jeux.

    L'évaluation passe en premier, donc une fuite est toujours retirée de l'entraînement.
    """
    vus: dict[str, str] = {}
    propres: dict[str, list[dict]] = {}
    for nom, lignes in jeux.items():
        propres[nom] = []
        for ligne in lignes:
            if identifiants_restants(contenu(ligne)):
                journal.rejeter(ligne["id"], "contrôle final : identifiant restant")
            elif vus.setdefault(cle(ligne["prompt"][-1]["content"]), nom) != nom:
                journal.rejeter(ligne["id"], "contrôle final : fuite entre jeux")
            else:
                propres[nom].append(ligne)
    return propres


def construire(ecraser: bool = False) -> dict[str, Any]:
    journal, relecture = Journal(), lire_relecture()
    versions = BRUT / "versions.json"
    infos_sources = json.loads(versions.read_text(encoding="utf-8")) if versions.exists() else {}
    commits = {nom: v["commit"] for nom, v in infos_sources.items()}

    logger.info("1/3 Lecture, sélection et masquage des noms : plusieurs minutes")
    s = Selection(journal, {i for i, r in relecture.items() if r["decision"] == "exclure"})
    exemples: dict[str, list[dict]] = s.evaluation() | {"evaluation/triage": []}
    logger.info("    évaluation prête")
    triage, attente = {}, 0
    for jeu, fichier, champs in (
        ("evaluation/triage", "triage_eval.jsonl", ("prompt", "niveau")),
        ("sft/train", "triage_sft.jsonl", ("prompt", "reponse", "niveau")),
        ("dpo/train", "triage_dpo.jsonl", ("prompt", "chosen", "rejected", "niveau")),
    ):
        lus, n = lire_triage(fichier, champs, journal)
        attente += n
        triage[jeu] = choisir(iter(lus), len(lus), s.vus, texte, journal)
    s.charger()
    # Test et validation d'abord : l'entraînement prend ce qui reste.
    for jeu, pile in (("test", "ultra_eval"), ("val", "ultra_eval"), ("train", "ultra_train")):
        exemples[f"sft/{jeu}"] = s.sft(CIBLES[f"sft/{jeu}"])
        exemples[f"dpo/{jeu}"] = s.dpo(CIBLES[f"dpo/{jeu}"], pile)
        logger.info("    %s prêt", jeu)
    for jeu, xs in triage.items():
        exemples[jeu] = exemples.get(jeu, []) + xs

    logger.info("2/3 Mise en forme et contrôles")
    faiseurs = {"sft": ligne_sft, "dpo": ligne_dpo}
    jeux: dict[str, list[dict]] = {}
    for nom, xs in exemples.items():
        faire = ligne_dpo if nom == "evaluation/preferences_en" else faiseurs.get(nom.split("/")[0], ligne_eval)
        jeux[nom] = [faire(x, commits) for x in xs]
        random.Random(f"{GRAINE}:{nom}").shuffle(jeux[nom])
    bilan_relecture = appliquer_relecture(jeux, relecture)
    jeux = controler(jeux, journal)

    cibles = {j: sum(q.values()) for j, q in CIBLES.items()}
    manques = {j: n - len(jeux[j]) for j, n in cibles.items() if len(jeux[j]) < n}

    logger.info("3/3 Écriture de la version %s", VERSION_JEU)
    rapport = {
        "version": VERSION_JEU,
        "graine": GRAINE,
        "sources": infos_sources,
        "jeux": {nom: export.resumer(lignes) for nom, lignes in jeux.items()},
        "manques": manques,
        "rejets": dict(journal.rejets),
        "masquages": dict(journal.masques),
        "noms_a_relire": len(
            {r["extrait"] for r in journal.a_relire if r["decision"] == "masquer" or prioritaire(r["extrait"])}
        ),
        "relecture": bilan_relecture,
        "triage": {"valides": sum(map(len, triage.values())), "en_attente": attente},
    }
    export.ecrire(jeux, journal, rapport, ecraser)
    return rapport
