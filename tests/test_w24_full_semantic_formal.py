from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from scripts import evaluate_uft_r2s_w24_full_semantic_formal as formal
from scripts import evaluate_uft_r2s_w24_full_semantic_formal_retry as retry


def _development_result() -> dict[str, object]:
    return {
        "status": "W24_V4_DEVELOPMENT_ANSWER_MODE_COMPARISON_COMPLETED",
        "answer_mode_gate_passed": True,
        "sample_count": 4867,
        "decision_checks": {"all_rows_aligned": True, "routing_passed": True},
        "policy_audit": {
            "formal_test_forwards": 0,
            "retained_or_test_forwards": 0,
            "parameter_updates": 0,
        },
    }


def _identity(tmp_path: Path) -> dict[str, object]:
    return formal.consumption_identity(
        protocol_sha256="protocol",
        dataset="cddm",
        manifest_sha256="manifest",
        checkpoint_sha256="checkpoint",
        output=tmp_path / "result.json",
        progress=tmp_path / "result.progress.pt",
    )


def test_development_gate_requires_every_check_and_zero_formal_forward() -> None:
    result = _development_result()
    formal.validate_development_gate(result)

    failed = deepcopy(result)
    failed["decision_checks"]["routing_passed"] = False
    with pytest.raises(ValueError, match="not frozen-passing"):
        formal.validate_development_gate(failed)

    leaked = deepcopy(result)
    leaked["policy_audit"]["formal_test_forwards"] = 1
    with pytest.raises(ValueError, match="crossed the formal/Test boundary"):
        formal.validate_development_gate(leaked)


def test_consumption_marker_is_exclusive_and_resumable(tmp_path: Path) -> None:
    marker = tmp_path / "result.consumed.json"
    identity = _identity(tmp_path)

    first = formal.ensure_consumption_marker(marker, identity)
    second = formal.ensure_consumption_marker(marker, identity)

    assert first["resumed"] is False
    assert second["resumed"] is True
    assert first["sha256"] == second["sha256"]
    assert json.loads(marker.read_text()) == identity


def test_consumption_marker_rejects_a_different_manifest(tmp_path: Path) -> None:
    marker = tmp_path / "result.consumed.json"
    identity = _identity(tmp_path)
    formal.ensure_consumption_marker(marker, identity)
    changed = {**identity, "manifest_sha256": "different"}

    with pytest.raises(ValueError, match="identity mismatch"):
        formal.ensure_consumption_marker(marker, changed)


def test_formal_resume_identity_covers_marker_and_sample_order(tmp_path: Path) -> None:
    identity = formal.formal_identity(
        protocol_sha256="protocol",
        dataset="agmmu",
        manifest_sha256="manifest",
        checkpoint_sha256="checkpoint",
        sample_ids=["a", "b"],
        batch_size=4,
        marker_sha256="marker",
    )
    state = formal.empty_progress(identity)
    formal.validate_progress(state, identity)

    changed_order = {**identity, "sample_order_sha256": "changed"}
    with pytest.raises(ValueError, match="resume identity mismatch"):
        formal.validate_progress(state, changed_order)


def test_formal_resume_rejects_misaligned_routing_state() -> None:
    identity = {
        "sample_count": 1,
        "dataset": "cddm",
    }
    state = formal.empty_progress(identity)
    state["next_sequence_index"] = 1
    state["rows"] = {"0": {"sample_id": "a"}}
    state["per_sample_loads"] = [torch.ones(1, 4)]
    state["task_ids"] = [torch.ones(1, 13)]

    with pytest.raises(ValueError, match="modality_ids is misaligned"):
        formal.validate_progress(state, identity)


def test_formal_runner_never_bypasses_sparse_experts() -> None:
    source = Path(formal.__file__).read_text()
    assert "shared_dense_only" not in source
    assert "enable_frozen_full_semantics" in source
    assert '"result_use": "report_only"' in source


def test_tolerant_retry_verifies_registered_file_and_decoded_pixels() -> None:
    specification = {
        "path": "/home/remote/lichen/code/EarthGPT-main/Agri_model-main/dataset/AgMMU/images/copied_images/242912/242912_2.png",
        "file_sha256": "393166642b389df01daeff58d2727ff7618624f499bba7c59fa471a4e02896f6",
        "decoded_size": [4128, 2322],
        "decoded_rgb_sha256": "f6e29cf653522f38ca5c3fa56064a104fc74956cbf1361b59acf2faa221e3ecd",
    }

    audit = retry._verify_tolerant_specification(specification)

    assert audit["decoded_size"] == [4128, 2322]
    assert audit["decoded_rgb_sha256"] == specification["decoded_rgb_sha256"]
    changed = {**specification, "decoded_rgb_sha256": "0" * 64}
    with pytest.raises(ValueError, match="decoded RGB SHA-256 mismatch"):
        retry._verify_tolerant_specification(changed)


def test_tolerant_retry_requires_exact_strict_failure_set() -> None:
    truncated = Path(
        "/home/remote/lichen/code/EarthGPT-main/Agri_model-main/dataset/AgMMU/"
        "images/copied_images/242912/242912_2.png"
    )
    sample = type(
        "Sample",
        (),
        {
            "sample_id": "242912",
            "question_id": "242912",
            "image_paths": (truncated,),
        },
    )()
    dataset = type("Dataset", (), {"samples": [sample]})()

    assert retry._strict_decode_failures(dataset) == [
        {
            "sample_id": "242912",
            "question_id": "242912",
            "path": str(truncated.resolve()),
            "error_type": "OSError",
        }
    ]
