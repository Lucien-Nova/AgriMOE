from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import rebuild_uft_r2s_w24_overlap_excluded_manifests as rebuild


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(sample_id: str, *image_hashes: str) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "question_id": sample_id,
        "question_sha256": "q" * 64,
        "task_category": "task",
        "images": [
            {"index": index, "path": f"image-{digest}", "sha256": digest}
            for index, digest in enumerate(image_hashes)
        ],
    }


def _manifest(dataset: str, split: str, records: list[dict[str, object]]) -> dict[str, object]:
    return {
        "format_version": 1,
        "scope": "parent",
        "dataset": dataset,
        "split": split,
        "source_question_count": len(records) + 1,
        "retained_question_count": len(records),
        "excluded_question_counts": {"earlier_filter": 1},
        "records": records,
    }


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def test_rebuild_manifest_excludes_whole_multi_image_record_and_preserves_order() -> None:
    flagged = "a" * 64
    kept_one = _record("kept-one", "b" * 64)
    excluded = _record("excluded", "c" * 64, flagged)
    kept_two = _record("kept-two", "d" * 64)
    parent = _manifest("AgMMU", "filtered_eval", [kept_one, excluded, kept_two])
    specification = {
        "dataset": "AgMMU",
        "split": "filtered_eval",
        "path": "parent.json",
        "sha256": "parent",
        "expected_before": 3,
        "expected_excluded": 1,
        "expected_after": 2,
        "expected_matched_flagged_images": 1,
    }

    output, report, matched = rebuild.rebuild_manifest(
        parent,
        {flagged},
        specification,
        protocol_sha256="protocol",
        review_sha256="review",
        decisions_sha256="decisions",
    )

    assert [row["sample_id"] for row in output["records"]] == ["kept-one", "kept-two"]
    assert output["excluded_question_counts"]["perceptual_overlap_flagged_image"] == 1
    assert output["source_question_count"] == 4
    assert report["excluded_records"] == 1
    assert matched == {flagged}


def test_rebuild_manifest_rejects_unregistered_count_change() -> None:
    parent = _manifest("AgroMind", "OC", [_record("one", "a" * 64)])
    specification = {
        "dataset": "AgroMind",
        "split": "OC",
        "path": "parent.json",
        "sha256": "parent",
        "expected_before": 1,
        "expected_excluded": 0,
        "expected_after": 1,
        "expected_matched_flagged_images": 1,
    }

    with pytest.raises(ValueError, match="count mismatch"):
        rebuild.rebuild_manifest(
            parent,
            {"a" * 64},
            specification,
            protocol_sha256="protocol",
            review_sha256="review",
            decisions_sha256="decisions",
        )


def test_flagged_hashes_require_same_or_uncertain_and_frozen_distribution() -> None:
    first = "a" * 64
    second = "b" * 64
    review = {
        "summary": {"flagged_pair_ids": ["pair_0000", "pair_0001"]},
        "flagged_pairs": [
            {
                "pair_id": "pair_0000",
                "decision": "same_or_derived",
                "candidate": {"formal": {"dataset": "A", "image_id": first, "sha256": first}},
            },
            {
                "pair_id": "pair_0001",
                "decision": "uncertain",
                "candidate": {"formal": {"dataset": "B", "image_id": second, "sha256": second}},
            },
        ],
    }
    protocol = {
        "exclusion": {
            "expected_flagged_formal_image_count": 2,
            "expected_unique_images_by_dataset": {"A": 1, "B": 1},
        }
    }

    hashes, by_dataset = rebuild.flagged_formal_hashes(review, protocol)

    assert hashes == {first, second}
    assert by_dataset == {"A": {first}, "B": {second}}
    review["flagged_pairs"][1]["decision"] = "distinct_scene"
    with pytest.raises(ValueError, match="non-flagged decision"):
        rebuild.flagged_formal_hashes(review, protocol)


def test_execute_verifies_lineage_rebuilds_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rebuild, "WORKSPACE_ROOT", tmp_path)
    flagged = "a" * 64
    decisions_path = tmp_path / "decisions.json"
    audit_path = tmp_path / "audit.json"
    review_path = tmp_path / "review.json"
    parent_path = tmp_path / "parent.json"
    _write_json(decisions_path, {"pairs": []})
    _write_json(audit_path, {"candidates": []})
    _write_json(
        review_path,
        {
            "status": rebuild.EXPECTED_REVIEW_STATUS,
            "decisions": {"sha256": _sha(decisions_path)},
            "audit": {
                "artifacts": {
                    "perceptual_audit_result": {"sha256": _sha(audit_path)}
                }
            },
            "summary": {"flagged_pair_ids": ["pair_0000"]},
            "flagged_pairs": [
                {
                    "pair_id": "pair_0000",
                    "decision": "same_or_derived",
                    "candidate": {
                        "formal": {
                            "dataset": "AgMMU",
                            "image_id": flagged,
                            "sha256": flagged,
                        }
                    },
                }
            ],
        },
    )
    _write_json(
        parent_path,
        _manifest(
            "AgMMU",
            "filtered_eval",
            [_record("drop", flagged), _record("keep", "b" * 64)],
        ),
    )
    protocol_path = tmp_path / "protocol.json"
    protocol = {
        "status": rebuild.EXPECTED_STATUS,
        "data_boundary": {
            "selection_basis": "frozen formal image SHA-256 only",
            "questions_or_answers_used": False,
            "model_forwards": 0,
            "test_forwards": 0,
            "parameter_updates": 0,
        },
        "inputs": {
            "perceptual_review_result": {"path": str(review_path), "sha256": _sha(review_path)},
            "decisions": {"path": str(decisions_path), "sha256": _sha(decisions_path)},
            "perceptual_audit_result": {
                "path": str(audit_path),
                "sha256": _sha(audit_path),
            },
            "parent_manifests": {
                "agmmu": {
                    "path": str(parent_path),
                    "sha256": _sha(parent_path),
                    "dataset": "AgMMU",
                    "split": "filtered_eval",
                    "output_name": "agmmu.json",
                    "expected_before": 2,
                    "expected_excluded": 1,
                    "expected_after": 1,
                    "expected_matched_flagged_images": 1,
                }
            },
        },
        "exclusion": {
            "expected_flagged_formal_image_count": 1,
            "expected_unique_images_by_dataset": {"AgMMU": 1},
            "expected_excluded_record_count": 1,
        },
        "execution": {"output_dir": "output"},
    }
    _write_json(protocol_path, protocol)

    result = rebuild.execute(protocol_path, _sha(protocol_path))

    assert result["status"] == "W24_PERCEPTUAL_OVERLAP_EXCLUSION_REBUILD_PASSED"
    assert result["summary"]["newly_excluded_records"] == 1
    output = json.loads((tmp_path / "output" / "agmmu.json").read_text())
    assert [row["sample_id"] for row in output["records"]] == ["keep"]
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        rebuild.execute(protocol_path, _sha(protocol_path))


def test_execute_rejects_protocol_sha_before_loading_inputs(tmp_path: Path) -> None:
    protocol_path = tmp_path / "protocol.json"
    _write_json(protocol_path, {"status": rebuild.EXPECTED_STATUS})

    with pytest.raises(ValueError, match="protocol SHA-256 mismatch"):
        rebuild.execute(protocol_path, "0" * 64)
