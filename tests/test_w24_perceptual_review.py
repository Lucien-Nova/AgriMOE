from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts import prepare_uft_r2s_w24_perceptual_review as review


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _candidate(training: Path, formal: Path) -> dict[str, object]:
    return {
        "hamming_distance": 4,
        "exact_sha256_match": False,
        "training": {
            "dataset": "TrainDataset",
            "locator": str(training),
        },
        "formal": {
            "dataset": "FormalDataset",
            "locator": str(formal),
        },
    }


def test_review_protocol_rejects_test_before_artifact_loading(tmp_path: Path) -> None:
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(
        json.dumps(
            {
                "status": review.EXPECTED_STATUS,
                "data_boundary": {
                    "image_pairs_only": True,
                    "questions_or_answers_exposed": False,
                    "model_forwards": 0,
                    "test_forwards": 1,
                },
            }
        )
    )

    with pytest.raises(ValueError, match="model or Test forwards"):
        review.load_protocol(
            SimpleNamespace(
                protocol=protocol_path,
                protocol_sha256=_sha(protocol_path),
                mode="prepare",
                decisions_sha256=None,
            )
        )


def test_review_template_exposes_only_anonymous_pair_ids(tmp_path: Path) -> None:
    candidate = _candidate(tmp_path / "secret_train.png", tmp_path / "secret_formal.png")

    template = review.build_review_template(
        [candidate], protocol_sha256="protocol", source_sha256="source"
    )
    encoded = json.dumps(template)

    assert template["pairs"] == [
        {"pair_id": "pair_0000", "decision": None, "notes": ""}
    ]
    assert "TrainDataset" not in encoded
    assert "FormalDataset" not in encoded
    assert "secret_train" not in encoded
    assert template["policy_audit"]["question_or_answer_fields_exposed"] is False


def test_render_sheets_omits_dataset_and_path_labels(tmp_path: Path) -> None:
    training = tmp_path / "training.png"
    formal = tmp_path / "formal.png"
    Image.new("RGB", (32, 48), "red").save(training)
    Image.new("RGB", (48, 32), "blue").save(formal)

    manifest = review.render_sheets(
        [_candidate(training, formal)],
        sheet_root=tmp_path / "sheets",
        columns=1,
        rows=1,
        image_width=64,
        image_height=64,
    )

    assert manifest["pair_count"] == 1
    assert manifest["page_count"] == 1
    assert manifest["pages"][0]["pair_ids"] == ["pair_0000"]
    assert Path(manifest["pages"][0]["path"]).is_file()
    assert manifest["policy_audit"]["dataset_labels_rendered"] is False
    assert manifest["policy_audit"]["paths_rendered"] is False


def test_decisions_require_exact_pair_order_and_allowed_categories() -> None:
    decisions = {
        "protocol_sha256": "protocol",
        "source_sha256": "source",
        "pairs": [
            {"pair_id": "pair_0000", "decision": "distinct_scene"},
            {"pair_id": "pair_0001", "decision": "uncertain"},
        ],
    }

    rows = review.validate_decisions(
        decisions,
        protocol_sha256="protocol",
        source_sha256="source",
        pair_count=2,
    )

    assert [row["pair_id"] for row in rows] == ["pair_0000", "pair_0001"]
    decisions["pairs"][1]["decision"] = "skip"
    with pytest.raises(ValueError, match="missing or invalid"):
        review.validate_decisions(
            decisions,
            protocol_sha256="protocol",
            source_sha256="source",
            pair_count=2,
        )


def test_uncertain_or_same_pair_fails_review_gate() -> None:
    passed = review.summarize_decisions(
        [{"pair_id": "pair_0000", "decision": "distinct_scene"}]
    )
    failed = review.summarize_decisions(
        [
            {"pair_id": "pair_0000", "decision": "distinct_scene"},
            {"pair_id": "pair_0001", "decision": "same_or_derived"},
            {"pair_id": "pair_0002", "decision": "uncertain"},
        ]
    )

    assert passed["gate_passed"] is True
    assert failed["gate_passed"] is False
    assert failed["flagged_pair_ids"] == ["pair_0001", "pair_0002"]
