"""Mise en forme des exemples au format conversationnel de TRL."""

import random
from typing import Any

from .config import GRAINE, SOURCES, SYSTEME
from .journal import empreinte
from .metadonnees import CONFIANCE, Metadonnees, extraire
from .sources import LETTRES


def texte_qcm(q):
    options = "\n".join(f"{LETTRES[i]}. {o}" for i, o in enumerate(q["options"]) if o)
    consigne = (
        "Plusieurs réponses peuvent être correctes."
        if q["source"].endswith("mcqm")
        else "Une seule réponse est correcte."
    )
    cas = f"Cas clinique : {q['cas']}\n\n" if q["cas"] else ""
    return f"{cas}{q['question']}\n\n{options}\n\n{consigne}"


def texte(x):
    """Texte de la consigne, quelle que soit la source."""
    if "options" in x:
        return texte_qcm(x)
    return x["question"] if x["source"] == "medquad" else x["prompt"]


def reponse_qcm(q, indices):
    titre = "Réponse correcte" if len(indices) == 1 else "Réponses correctes"
    return f"{titre} :\n" + "\n".join(f"{LETTRES[i]}. {q['options'][i]}" for i in sorted(indices))


def mauvaise_reponse(q):
    """Une seule option change : l'erreur est plausible et la forme reste la même."""
    rng = random.Random(f"{GRAINE}:{q['id']}")
    bonnes = set(q["correctes"])
    fausses = [i for i, o in enumerate(q["options"]) if o and i not in bonnes]
    return (bonnes - {rng.choice(sorted(bonnes))}) | {rng.choice(fausses)}


def base(langue, prompt):
    return [{"role": "system", "content": SYSTEME[langue]}, {"role": "user", "content": prompt}]


def tour(contenu):
    return [{"role": "assistant", "content": contenu}]


def metadonnees(x, origine, commits) -> dict[str, Any]:
    racine = x["source"].split("_")[0]
    clinique = x["cas"] if "options" in x else texte(x)
    m = Metadonnees(
        source=x["source"],
        source_commit=commits.get(racine),
        licence="interne" if racine == "triage" else SOURCES[racine]["licence"],
        langue=x["langue"],
        specialite=x.get("specialite") or x.get("type"),
        niveau_triage=x.get("niveau"),
        origine_annotation=origine,
        niveau_confiance=CONFIANCE[origine],
        valide_par=x.get("valide_par"),
        **extraire(clinique),
    )
    return m.model_dump()


def origine(x):
    if x["source"] == "triage":
        return "clinicien"
    if "options" in x:
        return "examen_officiel"
    if x["source"] == "medquad":
        return "institution"
    return "expert" if x["id"].startswith("ultramedical:test") else "ia"


def ligne_sft(x, commits):
    reponse = reponse_qcm(x, x["correctes"]) if "options" in x else x["reponse"]
    return {
        "id": x["id"],
        "prompt": base(x["langue"], texte(x)),
        "completion": tour(reponse),
        "metadonnees": metadonnees(x, origine(x), commits),
    }


def ligne_dpo(x, commits):
    if "options" in x:
        bon, faux = reponse_qcm(x, x["correctes"]), reponse_qcm(x, mauvaise_reponse(x))
    else:
        bon, faux = x["chosen"], x["rejected"]
    return {
        "id": x["id"],
        "prompt": base(x["langue"], texte(x)),
        "chosen": tour(bon),
        "rejected": tour(faux),
        "metadonnees": metadonnees(x, origine(x), commits),
    }


def ligne_eval(x, commits):
    ligne: dict[str, Any] = {"id": x["id"], "prompt": base(x["langue"], texte(x))}
    if "options" in x:
        ligne["reponses_correctes"] = [LETTRES[i] for i in x["correctes"]]
    else:
        ligne["niveau_attendu"] = x["niveau"]
    return ligne | {"metadonnees": metadonnees(x, origine(x), commits)}


def contenu(ligne):
    """Texte complet d'une ligne, sans le message système."""
    champs = ("prompt", "completion", "chosen", "rejected")
    return "\n".join(m["content"] for c in champs for m in ligne.get(c, []) if m["role"] != "system")


def empreinte_ligne(ligne):
    return empreinte(contenu(ligne))
