from copy import deepcopy

import numpy as np
import pytest
import torch

from agrimoe.data import AgriculturalSemantics, Stage2Sample, VisionLanguageSample
from scripts import agrimoe_plant_answer_pack_v1 as selection
from scripts import audit_agrimoe_visual_features_v1 as audit


def synthetic_pack():
    pack = {
        "metadata": {"selection": dict(selection.SELECTION), "train": [], "probe": []},
        "train": [],
        "probe": [],
    }
    for split, slots in (("train", range(4)), ("probe", range(4, 5))):
        for source_index, source in enumerate(audit.SOURCES):
            for class_index, entity in enumerate(selection.ENTITIES[:8]):
                for slot in slots:
                    x = torch.zeros(2, 256)
                    x[:, class_index] = 1.0
                    x[:, 20] = (slot + 1) * 0.001
                    x[:, 30] = source_index * 0.001
                    sid = f"{source}::{entity}_{slot}"
                    stage = Stage2Sample(
                        sid,
                        x,
                        torch.zeros(2, dtype=torch.long),
                        AgriculturalSemantics(task_id=1),
                        pair_id=sid,
                    )
                    answer = f"This is an {entity} leaf." if source == "cddm" else entity
                    sample = VisionLanguageSample(stage, "What crop is this?", answer, "short")
                    record = selection.entity_record(sample)
                    assert record is not None
                    record["visual_sha256"] = selection.visual_sha(sample)
                    pack[split].append(sample)
                    pack["metadata"][split].append(record)
    return pack


def test_known_separable_input_and_nonpromotion():
    rows = audit.extract_pack(synthetic_pack())
    result = audit.summarize(audit.classify(rows))
    for source in audit.SOURCES:
        values = result["per_source"][source]
        assert values["probe_correct"] == 8 and values["train_loo_correct"] == 32
        assert values["majority_probe_accuracy"] == 1 / 8
    assert result["promote"] is False and result["claim_sota"] is False
    assert result["independent_confirmation"] is False
    assert result["classical_classifier_fit"] is True


def test_train_fitting_unchanged_by_probe_shift():
    x = np.array([[1.0, 0.0], [1.0, 0.1], [0.0, 1.0], [0.1, 1.0]])
    labels = ["a", "a", "b", "b"]
    model = audit.fit_centroids(x, labels)
    before = {key: value.copy() for key, value in model.items() if isinstance(value, np.ndarray)}
    assert audit.predict(model, [[1.0, 0.0], [0.0, 1.0]]) == ["a", "b"]
    audit.predict(model, [[1e8, 1e8]])
    for key, value in before.items():
        assert np.array_equal(model[key], value)


@pytest.mark.parametrize(
    "fault", ["id", "group", "feature", "shape", "nan", "modality", "label", "count"]
)
def test_pack_contract_refuses_corruption_without_fallback(fault):
    pack = synthetic_pack()
    if fault == "id":
        pack["metadata"]["probe"][0]["sample_id"] = "wrong"
    elif fault == "group":
        pack["probe"][0] = pack["train"][0]
        pack["metadata"]["probe"][0] = deepcopy(pack["metadata"]["train"][0])
    elif fault == "feature":
        pack["metadata"]["probe"][0]["visual_sha256"] = "0" * 64
    elif fault == "shape":
        pack["train"][0].stage2.visual_tokens.resize_(2, 128)
    elif fault == "nan":
        pack["train"][0].stage2.visual_tokens[0, 0] = float("nan")
    elif fault == "modality":
        pack["train"][0].stage2.modality_ids[0] = 1
    elif fault == "label":
        pack["metadata"]["train"][0]["entity"] = "invalid"
    else:
        pack["probe"].pop()
    with pytest.raises(ValueError):
        audit.extract_pack(pack)


def test_seal_precedes_aggregate_and_no_overwrite(tmp_path, monkeypatch):
    # Pure arithmetic contract: scorer gets fixed, already-predicted rows, never fitting args.
    rows = audit.extract_pack(synthetic_pack())
    predictions = audit.classify(rows)
    for name, value in (
        ("private_features_labels.json", rows),
        ("private_predictions.json", predictions),
    ):
        audit.write(tmp_path / name, value)
    audit.write(
        tmp_path / "measurement_seal.json",
        {
            "sealed_before_summary": True,
            "artifacts": {
                name: audit.digest(tmp_path / name)
                for name in ("private_features_labels.json", "private_predictions.json")
            },
        },
    )
    result = audit.summarize(audit.read(tmp_path / "private_predictions.json"))
    assert result["per_source"]["cddm"]["probe_accuracy"] == 1.0
    with pytest.raises(FileExistsError):
        audit.write(tmp_path / "private_predictions.json", predictions)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_features_refused(value):
    with pytest.raises(ValueError):
        audit.fit_centroids([[value, 0.0], [0.0, 1.0]], ["a", "b"])


def test_bad_labels_and_feature_dimensions_refused():
    with pytest.raises(ValueError):
        audit.fit_centroids([[1.0, 0.0], [0.0, 1.0]], [None, "b"])
    model = audit.fit_centroids([[1.0, 0.0], [0.0, 1.0]], ["a", "b"])
    with pytest.raises(ValueError):
        audit.predict(model, [[1.0, 0.0, 0.0]])


def test_default_metadata_never_opens_pack(monkeypatch):
    from scripts import agrimoe_prefix_probe_protocol_v1 as shared

    cfg = {
        "schema": audit.SCHEMA,
        "experiment_id": "agrimoe_visual_features_synthetic",
        "execution_enabled": False,
        "approved_by_user": False,
        "authorization_reference": None,
        "output_dir": "outputs/agrimoe_visual_features_synthetic",
        "input_pack": shared.read(shared.REFERENCE)["bindings"]["train_pack"],
        "source_tree_sha256": None,
        "controller_plan": "../autoresearch/plans/visual_features_synthetic.json",
        "scope": dict(audit.SCOPE),
        "algorithm": dict(audit.ALGORITHM),
        "timeout_seconds": 120,
    }
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("pack opened"))
    audit.validate(cfg)
    with pytest.raises(ValueError, match="not authorized"):
        audit.validate(cfg, True)
    cfg["scope"]["probe_unseen_to_parent"] = True
    with pytest.raises(ValueError):
        audit.validate(cfg)


def test_classify_never_fits_probe_features(monkeypatch):
    rows = audit.extract_pack(synthetic_pack())
    original = audit.fit_centroids
    calls = []

    def fit(x, labels):
        values = np.asarray(x)
        assert len(values) in (31, 32)
        assert values[:, 20].max() <= 0.004000001
        calls.append(len(values))
        return original(x, labels)

    monkeypatch.setattr(audit, "fit_centroids", fit)
    audit.classify(rows)
    assert calls.count(32) == 2 and calls.count(31) == 64


def test_actual_sealer_calls_summary_only_after_sealing(tmp_path, monkeypatch):
    rows = audit.extract_pack(synthetic_pack())
    predictions = audit.classify(rows)
    audit.write(tmp_path / "registration.json", {"synthetic": True})
    audit.write(tmp_path / "provenance.json", {"synthetic": True})
    original = audit.summarize
    seen = []

    def summarize(values):
        seal = audit.read(tmp_path / "measurement_seal.json")
        assert seal["sealed_before_summary"] is True
        assert not (tmp_path / "result.json").exists()
        for name, sha in seal["artifacts"].items():
            assert audit.digest(tmp_path / name) == sha
        seen.append(True)
        return original(values)

    monkeypatch.setattr(audit, "summarize", summarize)
    audit.seal_predictions_and_summarize(tmp_path, rows, predictions)
    assert seen == [True]
