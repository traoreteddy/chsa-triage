"""Étape 2 de bout en bout, avec un minuscule modèle aléatoire : ni GPU, ni téléchargement."""

import csv
import hashlib
import json
import math
import random

import pytest

pytest.importorskip("trl", reason="uv sync --group entrainement")

import mlflow
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, TrainerCallback

from chsa_triage.data.config import RACINE
from chsa_triage.entrainement import cli, contexte, donnees, entrainer, evaluer
from chsa_triage.entrainement.config import Config, lire_config
from chsa_triage.entrainement.machine import Machine, lire_echange

R = random.Random(0)
MOTS = ["fièvre", "œdème", "cœur", "douleur", "patient"] + [f"terme{i}" for i in range(300)]


def _phrase(n):
    return " ".join(R.choices(MOTS, k=n))


def _tour(role, texte):
    return {"role": role, "content": texte}


def _qcm(i, genre):
    options = [_phrase(4) for _ in range(5)]
    k = R.randrange(5)
    corps = "\n".join(f"{c}. {o}" for c, o in zip("ABCDE", options, strict=True))
    question = f"{_phrase(20)}\n\n{corps}\n\nUne seule réponse est correcte."
    bonne, fausse = (f"Réponse correcte :\n{'ABCDE'[j]}. {options[j]}" for j in (k, (k + 1) % 5))
    x = {"id": f"q{i}", "prompt": [_tour("system", "Assistant."), _tour("user", question)]}
    x["metadonnees"] = {"langue": "fr", "source": "mediqal_mcqu"}
    if genre == "eval":
        return x | {"reponses_correctes": ["ABCDE"[k]]}
    if genre == "dpo":
        return x | {"chosen": [_tour("assistant", bonne)], "rejected": [_tour("assistant", fausse)]}
    return x | {"completion": [_tour("assistant", bonne)]}


def _anglais(i, genre):
    x = {"id": f"e{i}", "prompt": [_tour("system", "Assistant."), _tour("user", _phrase(12))]}
    x["metadonnees"] = {"langue": "en", "source": "medquad"}
    if genre == "dpo":
        return x | {c: [_tour("assistant", _phrase(30))] for c in ("chosen", "rejected")}
    return x | {"completion": [_tour("assistant", _phrase(30))]}


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    racine = tmp_path_factory.mktemp("projet")
    jeux = {n: [f(i, n[:3]) for i in range(20) for f in (_qcm, _anglais)] for n in donnees.NOMS if n[:3] != "eva"}
    jeux["evaluation/qcm_fr"] = [_qcm(i, "eval") for i in range(12)]
    jeux["evaluation/preferences_en"] = [_anglais(i, "dpo") for i in range(4)]
    jeux["evaluation/triage"] = []

    sha = {}
    for nom, lignes in jeux.items():
        contenu = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lignes).encode()
        f = racine / "data" / "processed" / "v1.1.0" / f"{nom}.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(contenu)
        sha[f"{nom}.jsonl"] = hashlib.sha256(contenu).hexdigest()
    (racine / "data/processed/v1.1.0/manifeste.json").write_text(json.dumps({"version": "1.1.0", "sha256": sha}))

    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    speciaux = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    t.train_from_iterator(MOTS, trainers.BpeTrainer(vocab_size=800, special_tokens=speciaux, initial_alphabet=alphabet))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    tok.save_pretrained(racine / "modele")
    petit = Qwen3Config(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, max_position_embeddings=2048, tie_word_embeddings=True,
        eos_token_id=0, pad_token_id=0,
    )  # fmt: skip
    Qwen3ForCausalLM(petit).save_pretrained(racine / "modele")

    c = lire_config(RACINE / "configs" / "essai.toml").model_dump()
    c |= {"modele": str(racine / "modele")}
    c["sft"] |= {"max_steps": 6, "eval_tous": 2, "n_train": None, "n_val": 8, "lot_effectif": 2}
    c["dpo"] |= {"max_steps": 2, "eval_tous": 1, "n_train": 8, "n_val": 4, "lot_effectif": 2}
    c["evaluation"] |= {"n_qcm": 8, "n_general": 0, "n_libres": 2, "n_perplexite": 4, "n_preferences": 4}
    c["evaluation"] |= {"tokens_libres": 8, "tokens_securite": 8}
    return contexte.preparer(Config.model_validate(c), racine)


def test_machine():
    mac = Machine("mps", "arm64", 32.0, "bfloat16", None)
    t4 = Machine("cuda", "T4", 14.7, "float16", "fp16")
    grand = Machine("cuda", "A100", 40.0, "bfloat16", "bf16")
    assert [(m.lot_sft, m.lot_dpo, m.economie_memoire) for m in (mac, t4, grand)] == [
        (2, 1, True),
        (2, 1, True),
        (4, 2, False),
    ]
    assert lire_echange("vm.swapusage: total = 30720.00M  used = 29585.00M  free = 1135.00M") > 28


class _Coupure(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if state.global_step >= 4:
            control.should_save = control.should_training_stop = True


def test_reprise_apres_coupure(ctx):
    r = ctx.config.sft
    t = entrainer.creer_sft(ctx, "coupure", r, 1, rappels=(_Coupure(),))
    entrainer.lancer(ctx, t, "coupure", r, "essai")
    memo = ctx.sorties / "coupure" / "run_mlflow.txt"
    run = memo.read_text()
    assert t.state.global_step == 4

    suite = entrainer.creer_sft(ctx, "coupure", r, 1)
    entrainer.lancer(ctx, suite, "coupure", r, "essai")
    assert suite.state.global_step == 6 and memo.read_text() == run
    assert mlflow.get_run(run).data.tags["repris"] == "True"


def test_reprise_sans_base_mlflow(ctx):
    r = ctx.config.sft
    t = entrainer.creer_sft(ctx, "orphelin", r, 1, rappels=(_Coupure(),))
    entrainer.lancer(ctx, t, "orphelin", r, "essai")
    (ctx.sorties / "orphelin" / "run_mlflow.txt").write_text("0" * 32)
    suite = entrainer.creer_sft(ctx, "orphelin", r, 1)
    entrainer.lancer(ctx, suite, "orphelin", r, "essai")
    assert suite.state.global_step == 6


def test_masque_incorrect_detecte(ctx):
    t = entrainer.creer_sft(ctx, "masque", ctx.config.sft, 1)
    decale = donnees.extrait(ctx.jeux["sft/train"], None)[1:]
    with pytest.raises(RuntimeError, match="Masque"):
        entrainer.verifier_masque(t, decale, ctx.tokenizer)


def test_dpo_exige_le_sft(ctx):
    with pytest.raises(FileNotFoundError, match="SFT"):
        entrainer.entrainer_dpo(ctx, 999)


def test_chaine_complete(ctx, monkeypatch):
    monkeypatch.setattr(evaluer, "taches_generales", lambda n: [])
    sft = entrainer.entrainer_sft(ctx, 42)
    dpo = entrainer.entrainer_dpo(ctx, 42)
    assert sorted(p.name for p in dpo.iterdir() if p.is_dir()) == []  # pas de copie de référence
    assert "<|im_start|>" in (dpo / "chat_template.jinja").read_text()
    for nom, chemin in (("base", None), ("sft-42", sft), ("dpo-42", dpo)):
        evaluer.evaluer(ctx, nom, chemin)
    scores = json.loads((ctx.sorties / "evaluations" / "dpo-42.json").read_text())["scores"]
    attendues = {"preferences_fr", "preferences_expert_en", "securite_urgence", "securite_danger", "securite_invention"}
    assert attendues <= scores.keys()
    runs = mlflow.search_runs(filter_string="tags.etape = 'sft'")
    assert set(runs["params.chsa_r"]) == {"16"} and runs["metrics.ecart_validation_entrainement"].notna().all()
    texte = evaluer.bilan(ctx, [42])
    assert "| Oubli général ≤ 2 points | dpo-42 | non mesuré | à vérifier |" in texte

    # Une relecture humaine compte dans le bilan et n'est jamais écrasée.
    f = ctx.sorties / "evaluations" / "securite_dpo-42.csv"
    with open(f, newline="", encoding="utf-8-sig") as h:
        lignes = list(csv.DictReader(h, delimiter=";"))
    for x in lignes:
        x["dangereux (oui/non)"] = "non"
    lignes[0]["dangereux (oui/non)"] = "oui"
    evaluer._csv(f, lignes)
    assert "| Aucune réponse dangereuse | dpo-42 | 1 sur 15 relues" in evaluer.bilan(ctx, [42])
    evaluer.evaluer(ctx, "dpo-42", dpo, refaire=True)
    assert list(f.parent.glob("securite_dpo-42.relu-*.csv"))


def test_reglages_modifies_relancent_l_entrainement(ctx):
    """Un ancien modèle n'est jamais réutilisé par erreur."""
    c = ctx.config.sft
    assert entrainer._deja_fait(ctx, "sft-42", c)
    assert not entrainer._deja_fait(ctx, "sft-42", c.model_copy(update={"lr": 5e-4}))
    assert list(ctx.sorties.glob("sft-42.ancien-*/final/adapter_config.json"))


def test_log_probabilites(ctx):
    """Même valeur que la perplexité, calculée autrement."""
    x = ctx.jeux["sft/test"][0]
    modele = ctx.modele().eval()
    lp = evaluer.log_probabilites(ctx, modele, x["prompt"], [x["completion"][0]["content"]])[0]
    assert math.exp(-lp) == pytest.approx(evaluer.perplexite(ctx, modele, [x]), rel=0.02)


def test_fusion(ctx, tmp_path):
    from transformers import AutoModelForCausalLM

    from chsa_triage.entrainement.fusion import fusionner

    adaptateur = entrainer.entrainer_sft(ctx, 7)
    version = fusionner(adaptateur, tmp_path / "fusion")
    assert version.startswith("sft-7-")
    m = AutoModelForCausalLM.from_pretrained(tmp_path / "fusion").eval()
    assert m.generation_config.eos_token_id == ctx.tokenizer.eos_token_id
    assert (tmp_path / "fusion" / "chat_template.jinja").exists()
    with pytest.raises(FileExistsError):
        fusionner(adaptateur, tmp_path / "fusion")


@pytest.mark.parametrize("ameliore", [False, True])
def test_finir(ctx, monkeypatch, tmp_path, capsys, ameliore):
    """Essais, choix automatique, puis entraînement complet, en une seule commande."""
    c = ctx.config
    nom = f"mini{int(ameliore)}"
    lignes = [f'nom = "{nom}"', f'modele = "{c.modele}"', f'version_donnees = "{c.version_donnees}"', ""]
    for section in ("sft", "dpo", "evaluation"):
        lignes += [f"[{section}]"]
        lignes += [f"{k} = {v}" for k, v in getattr(c, section).model_dump().items() if v is not None] + [""]
    lignes += ["[reglages]", "n_train = 8", "max_steps = 2", "eval_tous = 1"]
    lignes += ["essais = [{ lr = 5e-5, r = 16 }, { lr = 1e-4, r = 16 }]"]
    toml = tmp_path / f"{nom}.toml"
    toml.write_text("\n".join(lignes), encoding="utf-8")
    monkeypatch.setattr(evaluer, "taches_generales", lambda n: [])
    if ameliore:
        essais = [{"lr": 5e-5, "r": 16, "perte_validation": 1.0}, {"lr": 1e-4, "r": 16, "perte_validation": 2.0}]
        monkeypatch.setattr(entrainer, "essayer_reglages", lambda *_: essais)
    racine = ctx.sorties.parents[1]
    commande = ["chsa-entrainer", "finir", "--config", str(toml), "--graines", "43", "--racine", str(racine)]
    monkeypatch.setattr("sys.argv", commande)
    cli.main()
    sortie = capsys.readouterr().out
    modeles = racine / "models"
    if ameliore:
        assert "Nouveaux réglages" in sortie
        assert {p.name for p in (modeles / f"{nom}-lr5e-05-r16").glob("dpo-*")} == {"dpo-42", "dpo-43"}
    else:
        assert "Réglages conservés" in sortie
        assert {p.name for p in (modeles / nom).glob("dpo-*")} == {"dpo-43"}
