"""Tests sur de faux corpus au même format que les vrais (aucun téléchargement)."""

import csv
import json
import random
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from chsa_triage.data import construire as c
from chsa_triage.data import export, preparation, sources
from chsa_triage.data.nettoyage import Doublons, anonymiser, nettoyer, reparer_encodage

MOTS = [f"mot{i}" for i in range(3000)]


@pytest.mark.parametrize(
    "texte, attendu",
    [
        ("Écrire à jean.dupont@chu.fr", "Écrire à [EMAIL]"),
        ("Tél. 06 12 34 56 78", "Tél. [TELEPHONE]"),
        ("Call 301-496-3583 now", "Call [TELEPHONE] now"),
        ("NIR 1 85 05 78 006 084 36", "NIR [NIR]"),
        ("Vu le 12/03/2019", "Vu le [DATE]"),
        ("Madame Durand, 54 ans", "Madame [NOM], 54 ans"),
        ("Dr Jean Paul Martin", "Dr [NOM]"),
        ("12 rue de la Paix", "[ADRESSE]"),
    ],
)
def test_anonymisation(texte, attendu):
    assert anonymiser(texte, Counter()) == attendu


@pytest.mark.parametrize(
    "texte",
    [
        "TA 120/80 mmHg, FC 110/min, SpO2 94 %",
        "Maladie de Parkinson",
        "Leucocytes 12 000/mm3, CRP 150 mg/L",
        "Monsieur X, 54 ans",
        "Plaquettes 150 000 à 400 000",
        "0,25 mg puis 1.5 mg",
    ],
)
def test_donnees_cliniques_conservees(texte):
    assert anonymiser(texte, Counter()) == texte


def test_reponses_correctes():
    assert sources.lettres_correctes("A,D,E") == [0, 3, 4]
    assert sources.lettres_correctes(2) == [2]
    assert sources.lettres_correctes(["c", "d"]) == [2, 3]
    assert sources.lettres_correctes(None) == []


def test_doublons():
    d = Doublons()
    t = " ".join(MOTS[:60])
    d.ajouter(t)
    assert d.contient(t.upper()) and d.contient(t + " fin")
    assert not d.contient(" ".join(MOTS[100:160]))


def test_encodage_repare():
    assert nettoyer(reparer_encodage("Ïdème et bržlure de l'Ïil")) == "œdème et brûlure de l'œil"
    assert reparer_encodage("naïf, maïs") == "naïf, maïs"


def _parquet(chemin, lignes):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(lignes), chemin)


@pytest.fixture
def faux_corpus(tmp_path, monkeypatch):
    r = random.Random(0)

    def phrase(n=25):
        return " ".join(r.choices(MOTS, k=n))

    def q(i, corr, cas=None):
        return {
            "id": str(i),
            "clinical_case": cas,
            "question": phrase(),
            "correct_answers": corr,
            **{f"answer_{ligne}": phrase(4) for ligne in "abcde"},
        }

    brut = tmp_path / "raw"
    m = brut / "mediqal"
    cas_test = phrase(40)
    train_u = [q(i, "B", phrase(40) if i % 2 else None) for i in range(300)]
    train_u += [q(900 + i, "C", cas_test) for i in range(5)]
    test_u = [q(i, "A", cas_test) for i in range(10)]
    train_u.append({**test_u[0], "id": "fuite", "clinical_case": None})
    test_u.append({**test_u[0], "id": "t", "clinical_case": None})
    _parquet(m / "mcqu/train/0000.parquet", train_u)
    _parquet(m / "mcqu/validation/0000.parquet", [q(1, "A", "cas " + phrase())])
    _parquet(m / "mcqu/test/0000.parquet", test_u)
    _parquet(m / "mcqm/train/0000.parquet", [q(i, "A,C", phrase(30)) for i in range(150)])
    for s in ("validation", "test"):
        _parquet(m / f"mcqm/{s}/0000.parquet", [q(1, "A,B", "cas " + phrase())])
    _parquet(m / "oeq/test/0000.parquet", [{"clinical_case": phrase(), "question": phrase(), "answer": "x"}])
    for s, n in (("train", 30), ("validation", 3), ("test", 5)):
        _parquet(
            brut / f"frenchmedmcqa/default/{s}/0000.parquet",
            [{k: v for k, v in q(i, 2).items() if k != "clinical_case"} for i in range(n)],
        )
    _parquet(
        brut / "medquad/default/train/0000.parquet",
        [{"qtype": "abc"[i % 3], "Question": phrase(8), "Answer": phrase(40) + " Dr Martin"} for i in range(200)],
    )

    def pref(i, label="hard"):
        p = {"role": "user", "content": phrase()}
        return {
            "prompt_id": f"MedQA,{i}",
            "label_type": label,
            "prompt": p["content"],
            "chosen": [p, {"role": "assistant", "content": phrase()}],
            "rejected": [p, {"role": "assistant", "content": phrase()}],
            "metadata": {"chosen": {"score": 5.0}, "rejected": {"score": 2.0}},
        }

    u = brut / "ultramedical/default"
    patients = [pref(i) | {"prompt_id": f"ChatDoctor,{i}"} for i in range(300)]
    _parquet(u / "train/0000.parquet", [pref(i, "length" if i % 4 == 0 else "hard") for i in range(1500)] + patients)
    _parquet(u / "validation/0000.parquet", [pref(i) for i in range(20)])
    _parquet(u / "test/0000.parquet", [pref(i, "human") for i in range(5)])

    manuel = tmp_path / "manuel"
    manuel.mkdir()
    b = {"langue": "fr", "niveau": "urgence modérée", "prompt": "Cas", "reponse": "Niveau"}
    (manuel / "triage_sft.jsonl").write_text(
        json.dumps({**b, "statut": "valide", "valide_par": "Dr A"})
        + "\n"
        + json.dumps({**b, "statut": "valide", "valide_par": ""})
        + "\n"
        + json.dumps({**b, "statut": "a_valider", "valide_par": ""})
        + "\n"
    )

    monkeypatch.setattr(c, "PART_CAS_EVALUATION", 1)
    monkeypatch.setattr(sources, "BRUT", brut)
    monkeypatch.setattr(c, "BRUT", brut)
    monkeypatch.setattr(preparation, "MANUEL", manuel)
    monkeypatch.setattr(export, "SORTIE", tmp_path / "out")
    monkeypatch.setattr(export, "AUDIT", tmp_path / "audit")
    # frenchmedmcqa demande plus que disponible : mediqal_mcqu doit compléter.
    val = {"frenchmedmcqa": 4, "mediqal_mcqu": 5, "mediqal_mcqm": 3, "medquad": 10}
    train = {"frenchmedmcqa": 40, "mediqal_mcqu": 50, "mediqal_mcqm": 30, "medquad": 100}
    petit = {"fr": 10, "en": 10}
    cibles = {"sft/train": train, "sft/val": val, "sft/test": val}
    monkeypatch.setattr(c, "CIBLES", cibles | {"dpo/train": {"fr": 60, "en": 50}, "dpo/val": petit, "dpo/test": petit})
    return tmp_path, cas_test


def _lire(chemin):
    return [json.loads(ligne) for ligne in chemin.read_text(encoding="utf-8").splitlines()]


def test_pipeline_complet(faux_corpus):
    racine, cas_test = faux_corpus
    r = c.construire()
    v = racine / "out" / f"v{c.VERSION_JEU}"
    assert r["manques"] == {}
    assert r["triage"] == {"valides": 1, "en_attente": 2}
    assert r["jeux"]["sft/train"]["lignes"] == 221  # 220 + 1 cas de triage validé

    jeux = {n: _lire(v / f"{n}.jsonl") for n in r["jeux"]}
    # Aucune fuite : ni prompt partagé, ni cas clinique du test, ni question copiée du test.
    prompts = {n: {ligne["prompt"][-1]["content"] for ligne in ls} for n, ls in jeux.items()}
    noms = list(prompts)
    assert not any(prompts[a] & prompts[b] for i, a in enumerate(noms) for b in noms[i + 1 :])
    for n in c.CIBLES:
        assert not any(
            cas_test in ligne["prompt"][-1]["content"] or ligne["id"].endswith(":fuite") for ligne in jeux[n]
        )
    for ligne in jeux["dpo/train"]:
        assert ligne["chosen"] != ligne["rejected"]
    medquad = next(ligne for ligne in jeux["sft/train"] if ligne["metadonnees"]["source"] == "medquad")
    assert "Dr [NOM]" in medquad["completion"][0]["content"]

    # Audit : chaque exemple retenu a ses trois étapes, et le masquage y est compté.
    journal = {x["id"]: x for x in _lire(racine / "audit" / v.name / "journal.jsonl")}
    for ls in jeux.values():
        for ligne in ls:
            etapes = [e["etape"] for e in journal[ligne["id"]]["etapes"]]
            assert etapes == ["nettoyage", "identifiants_format_fixe", "presidio"]
    assert "Martin" not in (racine / "audit" / v.name / "journal.jsonl").read_text(encoding="utf-8")
    # Les Parquet ont le même schéma dans tous les splits.
    schemas = [pq.read_schema(v / f"sft/{s}.parquet") for s in ("train", "val", "test")]
    assert schemas[0].equals(schemas[1]) and schemas[1].equals(schemas[2])


def test_messages_de_patients_exclus_et_longueurs_equilibrees(faux_corpus):
    c.construire()
    dpo = _lire(faux_corpus[0] / "out" / f"v{c.VERSION_JEU}" / "dpo/train.jsonl")
    anglais = [x for x in dpo if x["metadonnees"]["langue"] == "en"]
    assert not any("ChatDoctor" in x["id"] for x in anglais)
    longs = sum(len(x["chosen"][0]["content"]) > len(x["rejected"][0]["content"]) for x in anglais)
    assert 0.4 <= longs / len(anglais) <= 0.6


def test_cas_libere_pour_l_entrainement(faux_corpus, monkeypatch):
    """Un cas non réservé quitte l'évaluation : il ne peut jamais être des deux côtés."""
    racine, cas_test = faux_corpus
    monkeypatch.setattr(c, "PART_CAS_EVALUATION", 0)
    c.construire()
    qcm = _lire(racine / "out" / f"v{c.VERSION_JEU}" / "evaluation/qcm_fr.jsonl")
    assert qcm and not any(cas_test in x["prompt"][-1]["content"] for x in qcm)


def test_version_protegee(faux_corpus, monkeypatch):
    c.construire()
    c.construire()  # reproductible : même contenu, donc accepté
    monkeypatch.setattr(c, "GRAINE", 7)
    with pytest.raises(RuntimeError, match="VERSION_JEU"):
        c.construire()
    c.construire(ecraser=True)


def test_relecture_clinique(faux_corpus):
    racine, _ = faux_corpus
    c.construire()
    v = f"v{c.VERSION_JEU}"
    with open(racine / "audit" / v / "relecture.csv", encoding="utf-8-sig", newline="") as f:
        lignes = [ligne for ligne in csv.DictReader(f, delimiter=";") if ligne["jeu"] == "dpo/train"][:3]
    for ligne, decision in zip(lignes, ("valide", "exclure", "valide"), strict=True):
        ligne |= {"decision": decision, "relu_par": "Médecin urgentiste 1"}
    lignes[2]["empreinte"] = "perimee"
    with open(racine / "manuel" / "relecture.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(lignes[0]), delimiter=";")
        w.writeheader()
        w.writerows(lignes)
    r = c.construire(ecraser=True)
    assert r["relecture"] == {"exclus": 1, "valides": 1, "perimes": 1}
    dpo = {x["id"]: x["metadonnees"] for x in _lire(racine / "out" / v / "dpo/train.jsonl")}
    assert dpo[lignes[0]["id"]]["origine_annotation"] == "clinicien"
    assert lignes[1]["id"] not in dpo and r["manques"] == {}
