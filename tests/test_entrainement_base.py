"""Étape 2 : ce qui se teste sans PyTorch."""

import hashlib
import json
import math

import pytest
from pydantic import ValidationError

from chsa_triage.data.config import RACINE
from chsa_triage.entrainement import donnees
from chsa_triage.entrainement.config import Config, lire_config, retenir
from chsa_triage.entrainement.mesures import ecart_apparie, intervalle, lettres, taux_repetition, verdict


@pytest.mark.parametrize("nom", ["essai", "complet"])
def test_configurations_valides(nom):
    c = lire_config(RACINE / "configs" / f"{nom}.toml")
    assert c.nom == nom and c.modele == "Qwen/Qwen3-1.7B-Base"


def test_faute_de_frappe_refusee():
    c = lire_config(RACINE / "configs" / "essai.toml").model_dump()
    c["sft"]["learning_rate"] = 1e-4
    with pytest.raises(ValidationError):
        Config.model_validate(c)


@pytest.mark.parametrize(
    "texte, attendu",
    [
        ("Réponse correcte :\nB. Paracétamol", ["B"]),
        ("Réponses correctes :\nA. x\nC. y", ["A", "C"]),
        ("La réponse est D", ["D"]),
        ("Je ne sais pas", []),
        # Tournures relevées dans les réponses de Qwen3-1.7B-Base.
        ("La réponse correcte est : C. Un hématome.\n\nLes autres options :\n\nA. Des hémarthroses\nB. x", ["C"]),
        ("Assistant médical : La réponse correcte est C. 1+3+4+5.\n\n1. Eviter", ["C"]),
        ("Réponse correcte : D. Cancer.\nRéponse incorrecte : A. Néphrite, B. Fibrome", ["D"]),
        ("Les réponses correctes sont A, C et E.", ["A", "C", "E"]),
        ("La réponse correcte est **B**.", ["B"]),
    ],
)
def test_lettres(texte, attendu):
    assert lettres(texte) == attendu


def test_mesures():
    assert taux_repetition("a b c d a b c d a b c d") > 0.5
    assert taux_repetition("un deux trois quatre cinq six") == 0
    bas, haut = intervalle(50, 100)
    assert 0.40 < bas < 0.41 and 0.59 < haut < 0.60


def test_ecart_apparie():
    e, bas, haut = ecart_apparie([False] * 100, [True] * 60 + [False] * 40)
    assert e == pytest.approx(0.6) and verdict(bas, haut) == "mieux"
    assert verdict(*ecart_apparie([True, False] * 50, [False, True] * 50)[1:]) == "pas de différence démontrée"
    assert math.isnan(ecart_apparie([], [])[0])
    with pytest.raises(ValueError):
        ecart_apparie([True], [])


def _ligne(texte, langue="fr", **champs):
    prompt = [{"role": "system", "content": "s"}, {"role": "user", "content": texte}]
    return {"id": texte[:9], "prompt": prompt, "metadonnees": {"langue": langue}, **champs}


def test_cas_reecrit_retire_de_l_entrainement():
    cas = "un homme de soixante ans consulte pour une douleur brutale de la poitrine depuis ce matin"
    jeux = {
        "sft/train": [_ligne(cas + " environ"), _ligne("une question sans aucun rapport avec les autres")],
        "dpo/train": [],
        "evaluation/qcm_fr": [_ligne("Hier, " + cas)],
    }
    bilan = donnees.decontaminer(jeux)
    assert bilan["sft/train"] == {"avant": 2, "retirees": 1, "apres": 1}
    assert len(jeux["evaluation/qcm_fr"]) == 1


def test_extrait_stable_et_bilingue():
    lignes = [_ligne(f"q{i}", "fr" if i % 3 else "en") for i in range(90)]
    a = donnees.extrait(lignes, 20)
    assert a == donnees.extrait(lignes, 20)
    assert sum(x["metadonnees"]["langue"] == "fr" for x in a) == 10


def test_jeu_modifie_refuse(tmp_path):
    sha = {}
    for nom in donnees.NOMS:
        f = tmp_path / f"{nom}.jsonl"
        f.parent.mkdir(exist_ok=True)
        f.write_text("")
        sha[f"{nom}.jsonl"] = hashlib.sha256(b"").hexdigest()
    (tmp_path / "manifeste.json").write_text(json.dumps({"version": "x", "sha256": sha}))
    donnees.charger(tmp_path)
    (tmp_path / "sft/train.jsonl").write_text("{}\n")
    with pytest.raises(RuntimeError, match="modifié"):
        donnees.charger(tmp_path)


def test_choix_des_reglages(tmp_path):
    chemin = tmp_path / "complet.toml"
    chemin.write_text((RACINE / "configs" / "complet.toml").read_text(encoding="utf-8"), encoding="utf-8")
    actuel = {"lr": 1e-4, "r": 16, "perte_validation": 0.95}
    assert retenir(chemin, [{"lr": 2e-4, "r": 16, "perte_validation": 0.945}, actuel]) == chemin
    nouveau = lire_config(retenir(chemin, [{"lr": 2e-4, "r": 8, "perte_validation": 0.9}, actuel]))
    assert (nouveau.sft.lr, nouveau.sft.r, nouveau.sft.alpha) == (2e-4, 8, 16)
    assert nouveau.nom == "complet-lr2e-04-r8" and nouveau.dpo == lire_config(chemin).dpo
