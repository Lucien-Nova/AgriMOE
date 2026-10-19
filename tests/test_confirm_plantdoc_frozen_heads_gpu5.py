"""Offline synthetic evidence only: never load PlantDoc references or model weights."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "confirm_plantdoc_frozen_heads_gpu5.py"
)
_SPEC = importlib.util.spec_from_file_location("confirm_plantdoc_frozen_heads_gpu5", _MODULE_PATH)
assert _SPEC and _SPEC.loader
MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = MODULE
_SPEC.loader.exec_module(MODULE)


def spec(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def public_row(index: int, subtype: str = "direct") -> dict[str, Any]:
    row = {
        "dataset": "PlantDoc",
        "split": "train",
        "sample_id": f"synthetic-{index}",
        "image_path": f"/synthetic/image-{index}.jpg",
        "image_sha256": hashlib.sha256(f"synthetic-image-{index}".encode()).hexdigest(),
        "question": "Is this leaf healthy or diseased?"
        if subtype == "health"
        else "What crop is shown?",
        "source_category": "General Health Assessment"
        if subtype == "health"
        else "Plant Species Identification",
        "task_id": 2 if subtype == "health" else 1,
        "answer_mode": "short",
        "pair_id": f"synthetic-pair-{index}",
        "public_subtype": subtype,
    }
    if subtype == "named":
        row["question"] = "Is this a tomato leaf?"
        row["asked_crop"] = "tomato"
    return row


def public_rows() -> list[dict[str, Any]]:
    return [
        public_row(i, subtype)
        for i, subtype in enumerate(
            ("health", "health", "health", "health", "direct", "direct", "named", "named")
        )
    ]


def synthetic_cohort(tmp_path: Path, *, passed: bool = True) -> tuple[dict, dict, list]:
    rows = public_rows()
    public = tmp_path / "synthetic-public.json"
    public.write_text(json.dumps({"records": rows}))
    refs = tmp_path / "synthetic-references.json"
    labels = ["healthy", "healthy", "diseased", "diseased", "tomato", "tomato", "yes", "no"]
    refs.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "sample_id": row["sample_id"],
                        "answer": label,
                        "semantic_label": label,
                        "sampling_stratum": f"synthetic-{row['public_subtype']}-{label}",
                        "label_provenance": {"source": "synthetic author label"},
                    }
                    for row, label in zip(rows, labels)
                ]
            }
        )
    )
    cohort = {
        "status": "PLANTDOC_TRAIN_CONFIRMATION_COHORT_FROZEN",
        "passed": passed,
        "sample_count": 8,
        "public_subtype_counts": {"health": 4, "direct": 2, "named": 2},
        "files": {"public": spec(public), "references": spec(refs)},
    }
    manifest = tmp_path / "synthetic-cohort.json"
    manifest.write_text(json.dumps(cohort))
    config = {
        "status": "PLANTDOC_FROZEN_HEAD_CONFIRMATION_REGISTERED",
        "test_allowed": False,
        "seed": 20261004,
        "gpu_uuid": MODULE.GPU5,
        "minimum_free_mib": 18000,
        "memory_fraction": 0.4,
        "freeze_manifest": {"path": "synthetic-freeze.json", "sha256": MODULE.FREEZE_SHA256},
        "cohort_manifest": spec(manifest),
        "sample_count": 8,
        "public_subtype_counts": cohort["public_subtype_counts"],
        "output": str(tmp_path / "synthetic-output"),
    }
    return config, cohort, rows


def synthetic_arms(rows: list[dict]) -> dict[str, list[dict]]:
    predictions = [
        "This plant is healthy.",
        "healthy",
        "This leaf is diseased.",
        "diseased",
        "The crop is tomato.",
        "tomato",
        "tomato",
        "potato",
    ]
    return {
        arm: MODULE.HELPER._prediction_rows(rows, predictions) for arm in MODULE.PREDICTION_FILES
    }


def sealed_output(config: dict, rows: list[dict], arms: dict) -> Path:
    out = Path(config["output"])
    out.mkdir()
    MODULE.exclusive(out / MODULE.INFERENCE_START, {"status": "synthetic"})
    MODULE.seal_predictions(out, rows, arms)
    return out


@pytest.mark.parametrize(
    "key",
    [
        "answer",
        "semantic_label",
        "crop_label",
        "health_truth",
        "sampling_stratum",
        "target",
        "label_provenance",
    ],
)
def test_no_private_fields_in_public(key: str) -> None:
    row = public_row(0)
    row[key] = "synthetic truth"
    with pytest.raises((PermissionError, ValueError)):
        MODULE.validate_public_records([row])


def test_public_schema_is_plantdoc_without_faking_dataset() -> None:
    rows = public_rows()
    assert MODULE.validate_public_records(rows) == rows
    rows[0]["dataset"] = "PlantExpertVQA"
    with pytest.raises(PermissionError, match="PlantDoc Train"):
        MODULE.validate_public_records(rows)


@pytest.mark.parametrize(
    "field,value",
    [
        ("split", "test"),
        ("task_id", 1),
        ("source_category", "Plant Species Identification"),
        ("public_subtype", "named"),
    ],
)
def test_public_task_routing_fails_closed(field: str, value: Any) -> None:
    row = public_row(0, "health")
    row[field] = value
    with pytest.raises(PermissionError):
        MODULE.validate_public_records([row])


def test_failed_cohort_rejects_before_gpu_or_reference_open(tmp_path: Path, monkeypatch) -> None:
    config, cohort, _ = synthetic_cohort(tmp_path, passed=False)
    refs = Path(cohort["files"]["references"]["path"])
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path != refs, "failed cohort must not open references"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(MODULE, "require_gpu_capacity", lambda _: pytest.fail("GPU touched"))
    monkeypatch.setattr(
        MODULE.HELPER,
        "validate_freeze_manifest",
        lambda _: pytest.fail("model freeze read before failed cohort"),
    )
    with pytest.raises(PermissionError, match="did not explicitly pass"):
        MODULE.run(config, "synthetic-config-sha")


def test_preflight_validates_public_without_reference_bytes(tmp_path: Path, monkeypatch) -> None:
    config, cohort, rows = synthetic_cohort(tmp_path)
    refs = Path(cohort["files"]["references"]["path"])
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path != refs, "preflight must not read even reference bytes for a hash"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    observed, _ = MODULE.validate_cohort_manifest(config)
    assert MODULE.load_public_records(observed) == rows


def test_config_and_cohort_sizes_must_match(tmp_path: Path) -> None:
    config, _, _ = synthetic_cohort(tmp_path)
    config["sample_count"] = 12
    config["public_subtype_counts"] = {"health": 4, "direct": 4, "named": 4}
    with pytest.raises(ValueError, match="cohort sizes differ"):
        MODULE.validate_cohort_manifest(config)


def test_actual_public_sizes_must_match_manifest(tmp_path: Path) -> None:
    _, cohort, _ = synthetic_cohort(tmp_path)
    cohort["sample_count"] = 9
    with pytest.raises(ValueError, match="actual public cohort sizes"):
        MODULE.load_public_records(cohort)


@pytest.mark.parametrize(
    "field,value",
    [
        ("test_allowed", True),
        ("gpu_uuid", "GPU-other"),
        ("seed", 1),
        ("minimum_free_mib", 17999),
        ("memory_fraction", 0.41),
        ("memory_fraction", float("nan")),
    ],
)
def test_registration_boundaries(tmp_path: Path, field: str, value: Any) -> None:
    config, _, _ = synthetic_cohort(tmp_path)
    config[field] = value
    with pytest.raises(PermissionError):
        MODULE.validate_registration(config)


def test_implementation_list_hashes_are_verified(tmp_path: Path) -> None:
    config, _, _ = synthetic_cohort(tmp_path)
    source = tmp_path / "synthetic-source.py"
    source.write_text("# synthetic source\n")
    config["implementation"] = [spec(source)]
    MODULE.validate_registration(config)
    source.write_text("# changed synthetic source\n")
    with pytest.raises(ValueError, match="implementation.*SHA-256 mismatch"):
        MODULE.validate_registration(config)


def test_wrong_freeze_is_rejected(tmp_path: Path) -> None:
    config, _, _ = synthetic_cohort(tmp_path)
    config["freeze_manifest"]["sha256"] = "0" * 64
    with pytest.raises(PermissionError, match="current a89"):
        MODULE.validate_registration(config)


@pytest.mark.parametrize("marker", [MODULE.INFERENCE_START, MODULE.SCORING_CONSUMPTION])
def test_exclusive_markers_are_one_use(tmp_path: Path, marker: str) -> None:
    MODULE.exclusive(tmp_path / marker, {"status": "synthetic"})
    with pytest.raises(FileExistsError):
        MODULE.exclusive(tmp_path / marker, {"status": "synthetic"})


def test_existing_output_rejects_before_gpu(tmp_path: Path, monkeypatch) -> None:
    config, _, _ = synthetic_cohort(tmp_path)
    Path(config["output"]).mkdir()
    monkeypatch.setattr(MODULE, "require_gpu_capacity", lambda _: pytest.fail("GPU touched"))
    with pytest.raises(FileExistsError, match="one-use"):
        MODULE.run(config, "synthetic-config-sha")


def test_donors_rotate_blindly_within_public_subtype() -> None:
    rows = public_rows()
    assert MODULE.donor_indices(rows) == [1, 2, 3, 0, 5, 4, 7, 6]
    assert MODULE.donor_indices(rows) == MODULE.donor_indices(rows)
    with pytest.raises(ValueError, match="at least two"):
        MODULE.donor_indices([public_row(0)])


def test_wrong_pack_preserves_recipient_question_task_and_donor_metadata() -> None:
    rows = public_rows()
    pack = {
        "records": rows,
        "raw_visual": [torch.full((2, 256), float(i)) for i in range(8)],
        "metadata": [{"donor_id": i} for i in range(8)],
        "question": torch.arange(8 * 2048, dtype=torch.float32).reshape(8, 2048),
    }
    donors = MODULE.donor_indices(rows)
    wrong = MODULE.build_wrong_pack(pack, donors)
    assert wrong["records"] is rows
    assert wrong["question"] is pack["question"]
    for recipient, donor in enumerate(donors):
        assert torch.equal(wrong["raw_visual"][recipient], pack["raw_visual"][donor])
        assert wrong["metadata"][recipient] is pack["metadata"][donor]
        assert wrong["records"][recipient]["task_id"] == rows[recipient]["task_id"]
    with pytest.raises(ValueError, match="distinct image"):
        MODULE.build_wrong_pack(pack, list(range(8)))
    donors[0] = 4
    with pytest.raises(ValueError, match="subtype"):
        MODULE.build_wrong_pack(pack, donors)


@dataclass(frozen=True)
class SyntheticBatch:
    concept_mask: Any
    concept_targets: Any
    visual_tokens: Any = None
    visual_mask: Any = None
    task_ids: Any = None
    text_embeddings: Any = None

    def to(self, device):
        assert str(device) == "cpu"
        return self


def test_collator_clears_all_concept_masks_and_targets() -> None:
    batch = SyntheticBatch(torch.ones(2, 3, dtype=torch.bool), torch.ones(2, 3))
    result = MODULE.LabelFreeCollator(lambda _: batch)([])
    assert not result.concept_mask.any()
    assert not result.concept_targets.any()
    assert batch.concept_mask.all()  # Do not mutate the original collator's batch.


def test_wrong_query_is_recomputed_from_donor_raw_and_recipient_question_task() -> None:
    rows = [public_row(0), public_row(1)]
    questions = torch.stack((torch.full((2048,), 10.0), torch.full((2048,), 20.0)))
    visual = [torch.full((2, 256), float(i + 1)) for i in range(2)]
    metadata = [
        {
            "modality_ids": torch.zeros(2, dtype=torch.long),
            "token_type_ids": torch.zeros(2, dtype=torch.long),
            "token_wavelengths": torch.zeros(2),
        }
        for _ in rows
    ]
    raw = {"records": rows, "raw_visual": visual, "metadata": metadata, "question": questions}
    wrong = MODULE.build_wrong_pack(raw, [1, 0])
    stages = MODULE.HELPER._make_stage_samples(
        rows, wrong["raw_visual"], wrong["question"], wrong["metadata"]
    )

    def collate(samples):
        return SyntheticBatch(
            torch.ones(len(samples), 3, dtype=torch.bool),
            torch.ones(len(samples), 3),
            torch.stack([s.visual_tokens for s in samples]),
            torch.ones(len(samples), 2, dtype=torch.bool),
            torch.tensor([s.semantics.task_id for s in samples]),
            torch.stack([s.text_embedding for s in samples]),
        )

    class SyntheticModel:
        def stage2_model(self, batch):
            assert not batch.concept_mask.any()
            assert not batch.concept_targets.any()
            # A synthetic task/question-dependent Query proves we did not rotate old queries.
            queries = (
                batch.visual_tokens[:, :1]
                + batch.text_embeddings[:, :1, None]
                + batch.task_ids[:, None, None]
            )
            return {
                "predictions": {
                    "projected_queries": queries,
                    "query_mask": torch.ones(2, 1, dtype=torch.bool),
                }
            }

    pack = MODULE.HELPER._feature_pack(
        SyntheticModel(), rows, stages, MODULE.LabelFreeCollator(collate), torch.device("cpu")
    )
    assert torch.all(pack["visual"][0][:2] == 2)
    assert torch.all(pack["visual"][0][-1] == 13)  # donor2 + recipientQ10 + task1
    assert torch.all(pack["visual"][1][:2] == 1)
    assert torch.all(pack["visual"][1][-1] == 22)  # donor1 + recipientQ20 + task1


def test_seal_requires_four_complete_arms(tmp_path: Path) -> None:
    rows = public_rows()
    arms = synthetic_arms(rows)
    del arms["parent"]
    with pytest.raises(ValueError, match="all four"):
        MODULE.seal_predictions(tmp_path, rows, arms)
    arms = synthetic_arms(rows)
    arms["parent"].pop()
    with pytest.raises(ValueError, match="complete public cohort"):
        MODULE.seal_predictions(tmp_path, rows, arms)


def test_sealed_scoring_is_exclusive_and_preserves_raw_surfaces(tmp_path: Path) -> None:
    config, cohort, rows = synthetic_cohort(tmp_path)
    arms = synthetic_arms(rows)
    out = sealed_output(config, rows, arms)
    sealed = MODULE.consume_sealed_predictions(out, rows)
    assert sealed == arms
    assert sealed["question_visual"][0]["prediction"] == "This plant is healthy."
    refs = MODULE.load_references(cohort, rows, out)
    assert refs[rows[0]["sample_id"]]["semantic_label"] == "healthy"
    with pytest.raises(FileExistsError):
        MODULE.consume_sealed_predictions(out, rows)


def test_reference_sha_only_checked_after_seal(tmp_path: Path) -> None:
    config, cohort, rows = synthetic_cohort(tmp_path)
    refs = Path(cohort["files"]["references"]["path"])
    refs.write_text('{"records": []}')
    MODULE.validate_cohort_manifest(config)  # Intentionally does not open reference bytes.
    out = sealed_output(config, rows, synthetic_arms(rows))
    MODULE.consume_sealed_predictions(out, rows)
    with pytest.raises(ValueError, match="cohort references SHA-256 mismatch"):
        MODULE.load_references(cohort, rows, out)


def test_tampered_predictions_reject_before_reference_open(tmp_path: Path, monkeypatch) -> None:
    config, cohort, rows = synthetic_cohort(tmp_path)
    out = sealed_output(config, rows, synthetic_arms(rows))
    (out / MODULE.PREDICTION_FILES["parent"]).write_text("tampered synthetic predictions")
    refs = Path(cohort["files"]["references"]["path"])
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path != refs, "tampered seal must not open references"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        MODULE.consume_sealed_predictions(out, rows)
    assert not (out / MODULE.SCORING_CONSUMPTION).exists()


def test_raw_strict_and_new_uniform_semantic_scoring_are_separate(
    tmp_path: Path, monkeypatch
) -> None:
    config, cohort, rows = synthetic_cohort(tmp_path)
    out = sealed_output(config, rows, synthetic_arms(rows))
    arms = MODULE.consume_sealed_predictions(out, rows)
    refs = MODULE.load_references(cohort, rows, out)
    from scripts import plantdoc_semantic_schema as schema

    original = schema.semantic_prediction
    calls = []

    def observed(text, row):
        assert set(row).isdisjoint(MODULE.REFERENCE_FIELDS - {"sample_id"})
        calls.append((text, row["sample_id"]))
        return original(text, row)

    monkeypatch.setattr(schema, "semantic_prediction", observed)
    before = {arm: MODULE.digest(out / file) for arm, file in MODULE.PREDICTION_FILES.items()}
    metrics, gates = MODULE.score_arms(rows, refs, arms, 20261004)
    assert len(calls) == len(rows) * 4
    for arm in MODULE.PREDICTION_FILES:
        assert metrics["overall"][arm]["semantic_accuracy"] == 1.0
        assert metrics["overall"][arm]["macro_semantic_accuracy"] == 1.0
        assert metrics["overall"][arm]["raw_strict_accuracy"] == 0.375
        diagnostic = metrics["balanced_health_diagnostic"][arm]
        assert diagnostic["balanced_accuracy_macro_recall"] == 1.0
        assert diagnostic["macro_f1"] == 1.0
        assert MODULE.digest(out / MODULE.PREDICTION_FILES[arm]) == before[arm]
    bootstrap = metrics["paired_semantic_bootstrap_visual_minus_question_only"]
    assert bootstrap["stratum_keys"] == ["public_subtype"]
    assert bootstrap["ci95_lower"] == 0
    assert not gates["visual_vs_question_only_semantic_bootstrap95_lower_positive"]
    assert not gates["overall_semantic_delta_vs_parent_at_least_0_05"]


def test_semantic_unknown_is_wrong_and_counts_in_health_diagnostic(tmp_path: Path) -> None:
    config, cohort, rows = synthetic_cohort(tmp_path)
    arms = synthetic_arms(rows)
    for prediction in arms["question_visual"]:
        prediction["prediction"] = "I am uncertain; perhaps tomato."
    out = sealed_output(config, rows, arms)
    sealed = MODULE.consume_sealed_predictions(out, rows)
    refs = MODULE.load_references(cohort, rows, out)
    metrics, _ = MODULE.score_arms(rows, refs, sealed, 20261004)
    assert metrics["overall"]["question_visual"]["semantic_accuracy"] == 0
    assert metrics["overall"]["question_visual"]["semantic_unknown_count"] == 8
    assert metrics["balanced_health_diagnostic"]["question_visual"]["macro_f1"] == 0


def test_semantic_gates_pass_only_for_seed_replication_evidence(tmp_path: Path) -> None:
    config, cohort, rows = synthetic_cohort(tmp_path)
    arms = synthetic_arms(rows)
    for arm in ("parent", "question_only", "question_visual_wrong_image"):
        for prediction in arms[arm]:
            prediction["prediction"] = "unknown"
    out = sealed_output(config, rows, arms)
    sealed = MODULE.consume_sealed_predictions(out, rows)
    refs = MODULE.load_references(cohort, rows, out)
    metrics, gates = MODULE.score_arms(rows, refs, sealed, 20261004)
    assert all(gates.values())
    assert metrics["overall_semantic_delta_vs_parent"] == 1
    assert metrics["wrong_image_semantic_drop"] == 1
    assert metrics["paired_semantic_bootstrap_visual_minus_question_only"]["ci95_lower"] == 1


def test_coordinator_manifest_and_private_provenance_schema(tmp_path: Path) -> None:
    config, cohort, rows = synthetic_cohort(tmp_path)
    refs_path = Path(cohort["files"]["references"]["path"])
    payload = json.loads(refs_path.read_text())
    strata = (
        ["health_healthy"] * 2
        + ["health_diseased"] * 2
        + ["species_direct"] * 2
        + ["species_named_judgment"] * 2
    )
    for row, stratum in zip(payload["records"], strata):
        row.update(
            {
                "sampling_stratum": stratum,
                "original_author_class": "synthetic class",
                "source_crop_id": "tomato",
                "image_verified_by_us": False,
            }
        )
    refs_path.write_text(json.dumps(payload))
    cohort["files"]["references"] = spec(refs_path)
    cohort["strata_counts"] = dict.fromkeys(MODULE.STRATUM_SUBTYPES, 2)
    del cohort["public_subtype_counts"]
    manifest_path = Path(config["cohort_manifest"]["path"])
    manifest_path.write_text(json.dumps(cohort))
    config["cohort_manifest"] = spec(manifest_path)
    observed, _ = MODULE.validate_cohort_manifest(config)
    assert MODULE.load_public_records(observed) == rows
    out = sealed_output(config, rows, synthetic_arms(rows))
    MODULE.consume_sealed_predictions(out, rows)
    refs = MODULE.load_references(observed, rows, out)
    assert all(private["image_verified_by_us"] is False for private in refs.values())


def test_reference_strata_are_validated_after_seal(tmp_path: Path) -> None:
    config, cohort, rows = synthetic_cohort(tmp_path)
    cohort["strata_counts"] = dict.fromkeys(MODULE.STRATUM_SUBTYPES, 2)
    out = sealed_output(config, rows, synthetic_arms(rows))
    MODULE.consume_sealed_predictions(out, rows)
    with pytest.raises(ValueError, match="actual reference strata"):
        MODULE.load_references(cohort, rows, out)


def test_raw_predictions_cannot_be_resealed(tmp_path: Path) -> None:
    config, _, rows = synthetic_cohort(tmp_path)
    arms = synthetic_arms(rows)
    out = sealed_output(config, rows, arms)
    with pytest.raises(FileExistsError, match="one-use sealed"):
        MODULE.seal_predictions(out, rows, arms)


def test_reference_loading_rechecks_all_four_sealed_prediction_hashes(
    tmp_path: Path, monkeypatch
) -> None:
    config, cohort, rows = synthetic_cohort(tmp_path)
    out = sealed_output(config, rows, synthetic_arms(rows))
    MODULE.consume_sealed_predictions(out, rows)
    (out / MODULE.PREDICTION_FILES["question_visual"]).write_text("changed synthetic raw output")
    refs = Path(cohort["files"]["references"]["path"])
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path != refs, "reference loading must recheck the whole sealed evidence"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        MODULE.load_references(cohort, rows, out)


def test_macro_semantic_accuracy_weights_all_three_public_tasks_equally(tmp_path: Path) -> None:
    config, cohort, rows = synthetic_cohort(tmp_path)
    arms = synthetic_arms(rows)
    for index, prediction in enumerate(arms["question_visual"]):
        if rows[index]["public_subtype"] == "health":
            prediction["prediction"] = "unknown"
    out = sealed_output(config, rows, arms)
    sealed = MODULE.consume_sealed_predictions(out, rows)
    refs = MODULE.load_references(cohort, rows, out)
    metrics, gates = MODULE.score_arms(rows, refs, sealed, 20261004)
    visual = metrics["overall"]["question_visual"]
    assert visual["semantic_accuracy"] == 0.5  # Micro: health occupies half the cohort.
    assert visual["macro_semantic_accuracy"] == pytest.approx(2 / 3)
    assert metrics["overall_semantic_delta_vs_parent"] == pytest.approx(-1 / 3)
    assert metrics["gate_metric"] == "macro_semantic_accuracy_over_health_direct_named"
    assert not gates["each_public_task_vs_parent_not_down_more_than_0_02"]
