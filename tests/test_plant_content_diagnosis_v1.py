from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from scripts import diagnose_agrimoe_plant_content_v1 as d


def sample(sid, answer="red leaf", question="Describe plant?", image="img", mode="generation"):
    return SimpleNamespace(
        stage2=SimpleNamespace(sample_id=sid, semantics=SimpleNamespace(task_id=0)),
        question=question,
        answer=answer,
        answer_mode=mode,
        options=(),
        valid_letters=(),
        image=image,
    )


class Tokenizer:
    def encode(self, text, **kwargs):
        return text.split()


def contracts(train, dev):
    return d.contract_summary(train, dev, Tokenizer(), lambda s: s.image)


def test_multiset_precision_recall_and_empty_differ_from_semantic_judgment():
    q = d.overlap("not red red leaf", "red leaf")
    assert q["precision"] == 0.5 and q["recall"] == 1
    assert q["f1"] == pytest.approx(2 / 3)
    assert d.overlap("", "red")["zero_overlap"]
    assert d.overlap("", "")["f1"] == 0


def test_exact_visual_question_variation_and_no_cross_image_false_contradiction():
    train = [
        sample("plantexpertvqa::a"),
        sample("plantexpertvqa::b", answer="green leaf", image="img2"),
    ]
    dev = [sample("plantexpertvqa::c", image="img3")]
    summary, flags = contracts(train, dev)
    q = summary["train/plantexpertvqa::0"]
    assert q["visual_question_groups_with_different_answers"] == 0
    assert q["distinct_question_contracts"] == 1
    f = flags[dev[0].stage2.sample_id]
    assert f["question_contract_seen"] and f["answer_seen"] and f["question_answer_seen"]
    assert not f["exact_visual_seen"] and not f["visual_question_seen"]
    train.append(sample("plantexpertvqa::d", answer="yellow leaf"))
    q = contracts(train, dev)[0]["train/plantexpertvqa::0"]
    assert q["visual_question_groups_with_different_answers"] == 1


def test_different_question_or_mode_on_same_image_is_separate_contract():
    train = [
        sample("plantexpertvqa::a"),
        sample("plantexpertvqa::b", answer="green", question="Color?"),
        sample("plantexpertvqa::c", answer="red", mode="short"),
    ]
    assert (
        contracts(train, [])[0]["train/plantexpertvqa::0"][
            "visual_question_groups_with_different_answers"
        ]
        == 0
    )


@pytest.mark.parametrize("size,over96,over256", [(96, 0, 0), (97, 1, 0), (256, 1, 0), (257, 1, 1)])
def test_reference_length_boundaries_preserve_original_answers(size, over96, over256):
    s = sample("plantexpertvqa::a", answer=" ".join(["word"] * size))
    q = contracts([s], [])[0]["train/plantexpertvqa::0"]
    assert q["reference_tokens_over_generation_96"] == over96
    assert q["reference_tokens_over_training_256"] == over256
    assert len(s.answer.split()) == size


@pytest.mark.parametrize("mutation", ["duplicate", "split_overlap", "source", "task"])
def test_cache_metadata_rejection(mutation):
    train = [sample("plantexpertvqa::a")]
    dev = [sample("plantexpertvqa::b")]
    if mutation == "duplicate":
        train.append(train[0])
    elif mutation == "split_overlap":
        dev = [train[0]]
    elif mutation == "source":
        train[0].stage2.sample_id = "test::a"
    else:
        train[0].stage2.semantics.task_id = True
    with pytest.raises(ValueError):
        contracts(train, dev)


def prediction_fixture():
    dev = [sample("plantexpertvqa::dev", answer="red leaf")]
    refs = [
        {
            "sample_id": dev[0].stage2.sample_id,
            "dataset": "plantexpertvqa",
            "task_category": "0",
            "answer_mode": "generation",
            "reference": "red leaf",
            "options": [],
            "valid_letters": [],
        }
    ]
    raw = {
        a: [{"sample_id": dev[0].stage2.sample_id, "prediction": p}]
        for a, p in [("baseline", "red"), ("control", "green"), ("candidate", "red leaf")]
    }
    calls = [{"kind": "gen", "arm": a, "position": 0, "lm": 2} for a in d.ARMS]
    flags = contracts([sample("plantexpertvqa::train")], dev)[1]
    return dev, refs, raw, calls, flags


def test_frozen_scores_strata_and_paired_changes():
    q = d.predictions_summary(*prediction_fixture())
    assert q["candidate"]["plantexpertvqa::0/all"]["primary"] == 1
    assert q["control"]["plantexpertvqa::0/all"]["zero_overlap_count"] == 1
    assert q["baseline"]["plantexpertvqa::0/answer_seen"]["token_recall"] == 0.5
    assert q["paired_candidate_minus_baseline"]["plantexpertvqa::0"] == {
        "count": 1,
        "improved": 1,
        "worsened": 0,
        "unchanged": 0,
    }


@pytest.mark.parametrize(
    "mutation", ["sample", "reference", "mode", "category", "trace", "cap", "missing_arm"]
)
def test_prediction_rejects_wrong_contract_or_evidence(mutation):
    dev, refs, raw, trace, flags = prediction_fixture()
    if mutation == "sample":
        raw["candidate"][0]["sample_id"] = "other"
    elif mutation == "reference":
        refs[0]["reference"] = "yellow"
    elif mutation == "mode":
        refs[0]["answer_mode"] = "short"
    elif mutation == "category":
        refs[0]["task_category"] = "3"
    elif mutation == "trace":
        trace[0]["position"] = 1
    elif mutation == "cap":
        trace[0]["lm"] = 97
    else:
        raw.pop("control")
    with pytest.raises(ValueError):
        d.predictions_summary(dev, refs, raw, trace, flags)


@pytest.mark.parametrize("mutation", ["scope", "output", "gpu"])
def test_scope_stays_cpu_only(mutation, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    c = {
        "experiment_id": d.TRIAL,
        "scope": copy.deepcopy(d.SCOPE),
        "output_dir": "outputs/" + d.TRIAL,
    }
    d.validate(c)
    if mutation == "scope":
        c["scope"]["model_forwards"] = 1
    elif mutation == "output":
        c["output_dir"] = "../previous"
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError):
        d.validate(c)


def test_no_output_on_bad_evidence_or_existing_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    c = {
        "experiment_id": d.TRIAL,
        "scope": copy.deepcopy(d.SCOPE),
        "output_dir": "outputs/" + d.TRIAL,
        "implementation": {"fixture": {"path": str(tmp_path / "missing"), "sha256": "0" * 64}},
    }
    with pytest.raises(FileNotFoundError):
        d.run(c, tmp_path / "config")
    assert not (tmp_path / c["output_dir"]).exists()
    (tmp_path / c["output_dir"]).mkdir(parents=True)
    with pytest.raises(ValueError, match="overwrite"):
        d.run(c, tmp_path / "config")
