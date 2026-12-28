"""Nettoyage des corpus, sélection des exemples et lecture des fichiers manuels."""

import csv
import json
from collections import Counter, defaultdict

from .anonymisation import masquer_champs
from .config import LONGUEUR_MAX_DPO, LONGUEUR_REPONSE, MANUEL, SYSTEME
from .journal import Journal
from .nettoyage import IMAGE, anonymiser, cle, nettoyer, reparer_encodage

NIVEAUX = {"urgence maximale", "urgence modérée", "urgence différée"}
CHAMPS_TEXTE = ("cas", "question", "reponse", "prompt", "chosen", "rejected")


def lire_champs(x):
    return [x[c] for c in CHAMPS_TEXTE if c in x] + list(x.get("options", []))


def ecrire_champs(x, valeurs):
    valeurs = list(valeurs)
    for c in CHAMPS_TEXTE:
        if c in x:
            x[c] = valeurs.pop(0)
    if "options" in x:
        x["options"] = valeurs


def nettoyer_exemple(x, journal: Journal):
    """Nettoyage puis masquage des identifiants à format fixe."""
    x["id"] = journal.id_unique(x["id"])
    brut = lire_champs(x)
    francais = x["langue"] == "fr"
    propre = [nettoyer(reparer_encodage(t) if francais else t) for t in brut]
    journal.noter(x["id"], "nettoyage", "\n".join(brut), "\n".join(propre))
    compte: Counter[str] = Counter()
    masque = [anonymiser(t, compte) for t in propre]
    journal.noter(x["id"], "identifiants_format_fixe", "\n".join(propre), "\n".join(masque), compte)
    ecrire_champs(x, masque)
    return x


def masquer_exemple(x, journal: Journal):
    """Masquage des noms avec Presidio (lent : réservé aux exemples retenus)."""
    avant = lire_champs(x)
    apres, compte, a_relire = masquer_champs(avant, x["langue"])
    journal.noter(x["id"], "presidio", "\n".join(avant), "\n".join(apres), compte)
    journal.a_relire += [{"id": x["id"], **r} for r in a_relire]
    ecrire_champs(x, apres)
    return x


def motif_rejet(x):
    """Raison d'écarter un exemple, ou None."""
    if "options" in x:
        remplies = {i for i, o in enumerate(x["options"]) if o}
        if not x["question"] or not x["correctes"] or not set(x["correctes"]) <= remplies:
            return "qcm : question ou réponse absente"
        if remplies <= set(x["correctes"]):
            return "qcm : aucune option fausse"
        if IMAGE.search(x["cas"] + " " + x["question"]):
            return "qcm : dépend d'une image"
    elif x["source"] == "medquad":
        if not x["question"] or not LONGUEUR_REPONSE[0] <= len(x["reponse"]) <= LONGUEUR_REPONSE[1]:
            return "medquad : réponse absente, trop courte ou trop longue"
        if "Human Phenotype Ontology provides" in x["reponse"]:
            return "medquad : simple tableau de fréquences"
    elif x["source"] == "ultramedical":
        a, b = x["score_chosen"], x["score_rejected"]
        if not all(0 < len(x[c]) <= LONGUEUR_MAX_DPO for c in ("prompt", "chosen", "rejected")):
            return "ultramedical : texte vide ou trop long"
        nette = x["id"].startswith("ultramedical:test") or a is None or b is None or a > b
        if x["chosen"] == x["rejected"] or not nette:
            return "ultramedical : préférence non nette"
    return None


def preparer(bruts, journal: Journal, exclus=frozenset()):
    for x in bruts:
        nettoyer_exemple(x, journal)
        motif = "écarté à la relecture humaine" if x["id"] in exclus else motif_rejet(x)
        if motif:
            journal.rejeter(x["id"], motif)
        else:
            if "groupe" in x:
                x["groupe"] = cle(x["cas"]) or x["id"]
            yield x


def alterner(elements, critere):
    """Prend tour à tour un élément de chaque catégorie, tant qu'il en reste."""
    piles = defaultdict(list)
    for x in elements:
        piles[critere(x)].append(x)
    while piles:
        for t in sorted(piles):
            yield piles[t].pop()
            if not piles[t]:
                del piles[t]


def choisir(candidats, n, vus, texte, journal: Journal, groupes_interdits=frozenset()):
    """Prend n éléments inédits, noms masqués, et consomme l'itérateur au passage."""
    pris: list[dict] = []
    while len(pris) < n and (x := next(candidats, None)) is not None:
        if x.get("groupe") in groupes_interdits:
            journal.rejeter(x["id"], "cas clinique déjà utilisé dans un autre jeu")
            continue
        avant = texte(x)
        if vus.contient(avant):
            journal.rejeter(x["id"], "doublon ou fuite vers un autre jeu")
            continue
        masquer_exemple(x, journal)
        if texte(x) != avant and vus.contient(texte(x)):
            journal.rejeter(x["id"], "doublon après masquage")
            continue
        vus.ajouter(texte(x))
        pris.append(x)
    return pris


def lire_triage(nom, champs, journal: Journal):
    """Cas de triage écrits à la main : seuls ceux validés par un clinicien entrent."""
    chemin, valides, attente = MANUEL / nom, [], 0
    if chemin.exists():
        for no, ligne in enumerate(chemin.read_text(encoding="utf-8").splitlines(), 1):
            if not ligne.strip():
                continue
            x = json.loads(ligne)
            if not (x.get("statut") == "valide" and str(x.get("valide_par") or "").strip()):
                attente += 1
                continue
            manque = [c for c in champs if not str(x.get(c) or "").strip()]
            if manque or x.get("niveau") not in NIVEAUX or x.get("langue") not in SYSTEME:
                raise ValueError(f"{nom}, ligne {no} : champs absents {manque}, niveau ou langue invalide")
            x |= {"id": f"{chemin.stem}:{no}", "source": "triage"}
            valides.append(nettoyer_exemple(x, journal))
    return valides, attente


def lire_relecture():
    """Décisions de `data_manuel/relecture.csv` : {id: ligne}."""
    chemin = MANUEL / "relecture.csv"
    if not chemin.exists():
        return {}
    with open(chemin, newline="", encoding="utf-8-sig") as f:
        lignes = [r for r in csv.DictReader(f, delimiter=";") if (r.get("decision") or "").strip()]
    for r in lignes:
        r["decision"] = r["decision"].strip().lower()
        if r["decision"] not in {"valide", "exclure"} or not (r.get("relu_par") or "").strip():
            raise ValueError(
                f"relecture.csv, {r.get('id')} : décision « valide » ou « exclure » et relu_par obligatoires"
            )
    return {r["id"]: r for r in lignes}
