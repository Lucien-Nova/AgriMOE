from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as parquet
import pytest

from scripts import build_formal_data_registry
from scripts.build_formal_data_registry import normalized_text
from scripts.prepare_formal_retained_manifests import build_groups, exclusion_reason


def make_group(**overrides: object) -> dict[str, object]:
    """Build a valid retained candidate and override one audited property."""

    group: dict[str, object] = {
        "answer_present": True,
        "requires_image": True,
        "images": [
            {
                "exists": True,
                "sha256": "image-digest",
                "overlaps_training": False,
            }
        ],
    }
    group.update(overrides)
    return group


def test_normalized_text_removes_markup_and_normalizes_unicode() -> None:
    text = "  Ｃrop&nbsp; Disease <image>  TOMATO  "

    assert normalized_text(text) == "crop disease tomato"


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        (make_group(answer_present=False, images=[]), "blank_answer"),
        (make_group(images=[]), "missing_all_image_references"),
        (
            make_group(
                images=[
                    {
                        "exists": False,
                        "sha256": "",
                        "overlaps_training": False,
                    }
                ]
            ),
            "missing_image",
        ),
        (
            make_group(
                images=[
                    {
                        "exists": True,
                        "sha256": "image-digest",
                        "overlaps_training": True,
                    }
                ]
            ),
            "image_overlaps_training_or_development",
        ),
        (make_group(), None),
    ],
)
def test_exclusion_reason_uses_fixed_audit_priority(
    group: dict[str, object], expected: str | None
) -> None:
    assert exclusion_reason(group) == expected


def test_registry_build_lock_rejects_concurrent_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A stale or active lock must stop the build before any output-writing code runs.
    lock_path = tmp_path / ".build.lock"
    lock_path.touch()
    monkeypatch.setattr(
        build_formal_data_registry,
        "parse_args",
        lambda: Namespace(output_dir=tmp_path),
    )
    run_called = False

    def fake_run(_args: Namespace) -> None:
        nonlocal run_called
        run_called = True

    monkeypatch.setattr(build_formal_data_registry, "run", fake_run)

    with pytest.raises(RuntimeError, match="another Phase-0 registry build holds"):
        build_formal_data_registry.main()

    assert not run_called
    assert lock_path.exists()


def test_build_groups_deduplicates_exact_source_rows(tmp_path: Path) -> None:
    row = {
        "dataset": "AgMMU",
        "split": "filtered_eval",
        "role": "independent_test_candidate",
        "evidence_level": "A",
        "sample_id": "42",
        "question_id": "42",
        "image_index": 0,
        "image_path": "/fixture/image.png",
        "requires_image": True,
        "image_exists": True,
        "image_sha256": "image-digest",
        "question_sha256": "question-digest",
        "answer_present": True,
        "task_category": "pest",
        "source_annotation": "/fixture/source.json",
    }
    registry = tmp_path / "registry.parquet"
    parquet.write_table(pa.Table.from_pylist([row, row]), registry)

    groups = build_groups(registry, training_hashes=set())

    assert len(groups[("AgMMU", "filtered_eval", "42")]["images"]) == 1
