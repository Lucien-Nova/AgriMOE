from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/prepare_agrimoe_fullscale_manifests_v1.py"
SPEC = importlib.util.spec_from_file_location("agrimoe_fullscale_manifest_builder_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
builder = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = builder
SPEC.loader.exec_module(builder)


DATASETS = (
    "PlantExpertVQA",
    "Agriculture-Vision",
    "BigEarthNet-S2",
    "SICKLE",
    "WHU-Hi",
)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def record(
    dataset: str,
    index: int,
    quota_key: str,
    *,
    content: str | None = None,
) -> dict[str, object]:
    content_digest = content or digest(f"content:{dataset}:{index}")
    return {
        "dataset": dataset,
        "sample_id": f"sample-{dataset}-{index}",
        "question_id": f"question-{dataset}-{index}",
        "visual_group_id": f"visual-{dataset}-{index}",
        "task_id": index % 13,
        "task": quota_key,
        "quota_key": quota_key,
        "answer_mode": "short",
        "modality": "rgb" if dataset == "PlantExpertVQA" else "msi",
        "question": f"Question {dataset} {index}?",
        "answer": f"answer-{index}",
        "options": [],
        "valid_letters": [],
        "content_sha256": content_digest,
        "component_sha256s": {"visual": content_digest},
        "question_sha256": digest(f"question:{dataset}:{index}"),
        "answer_sha256": digest(f"answer:{dataset}:{index}"),
        "source_split": "train",
        "source_index": index,
        "selection_rank": digest(f"rank:{dataset}:{index}"),
    }


def fixture_protocol() -> object:
    task_specs = (
        builder.TaskSpec("PlantExpertVQA", "rare", "rare", 0, "short", 1),
        builder.TaskSpec("PlantExpertVQA", "common", "common", 1, "short", 3),
        builder.TaskSpec("Agriculture-Vision", "paired", "paired", 2, "short", 4),
        builder.TaskSpec("BigEarthNet-S2", "land", "land", 6, "short", 4),
        builder.TaskSpec("SICKLE", "crop", "crop", 10, "short", 4),
        builder.TaskSpec("WHU-Hi", "hsi", "hsi", 12, "short", 4),
    )
    protocol = builder.ManifestProtocol(
        namespace="fixture-fullscale-v1",
        shard_count=4,
        records_per_shard=5,
        dataset_quotas={dataset: 4 for dataset in DATASETS},
        per_shard_dataset_quotas={dataset: 1 for dataset in DATASETS},
        answer_mode_quotas={
            "generation": 0,
            "short": 20,
            "multi_choice": 0,
            "numeric": 0,
            "choice": 0,
            "numeric_range": 0,
            "bbox": 0,
        },
        task_specs=task_specs,
    )
    protocol.validate()
    return protocol


def fixture_selected() -> list[dict[str, object]]:
    output = [record("PlantExpertVQA", 0, "rare")]
    output.extend(record("PlantExpertVQA", index, "common") for index in range(1, 4))
    source_tasks = {
        "Agriculture-Vision": "paired",
        "BigEarthNet-S2": "land",
        "SICKLE": "crop",
        "WHU-Hi": "hsi",
    }
    for dataset, task in source_tasks.items():
        output.extend(record(dataset, index, task) for index in range(4))
    return output


def fixture_shards() -> tuple[object, list[list[dict[str, object]]]]:
    protocol = fixture_protocol()
    return protocol, builder.assign_records_to_shards(fixture_selected(), protocol)


def test_max_flow_meets_quotas_without_reusing_a_visual_group() -> None:
    candidates = {
        "visual-1": {
            "common": [record("PlantExpertVQA", 1, "common")],
            "rare": [record("PlantExpertVQA", 1, "rare")],
        },
        "visual-2": {"common": [record("PlantExpertVQA", 2, "common")]},
    }
    for group_id, tasks in candidates.items():
        for values in tasks.values():
            values[0]["visual_group_id"] = group_id
    selected, audit = builder.allocate_visual_groups_to_tasks(
        candidates,
        {"common": 1, "rare": 1},
        namespace="fixture-flow",
    )
    assert Counter(item["quota_key"] for item in selected) == {"common": 1, "rare": 1}
    assert len({item["visual_group_id"] for item in selected}) == 2
    assert audit["max_flow"] == 2


def test_capacity_shortfall_fails_closed() -> None:
    candidates = {
        "visual-1": {"crop": [record("SICKLE", 1, "crop")]},
        "visual-2": {"crop": [record("SICKLE", 2, "crop")]},
    }
    with pytest.raises(builder.CapacityError, match=r"max_flow=2/3"):
        builder.allocate_visual_groups_to_tasks(
            candidates,
            {"crop": 2, "yield": 1},
            namespace="fixture-capacity",
        )


def test_sickle_only_official_validation_is_enforced_as_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calibration_ids = [str(index) for index in range(1000, 1048)]
    internal_test_ids = [str(index) for index in range(2000, 2048)]
    official_validation_ids = [str(index) for index in range(3000, 3024)]
    split = {
        "splits": {
            "train": [],
            "calibration": [{"sample_id": value} for value in calibration_ids],
            "internal_test": [{"sample_id": value} for value in internal_test_ids],
        },
        "sealed_official_val_sample_ids": official_validation_ids,
    }
    path = tmp_path / "sickle_split.json"
    path.write_text(json.dumps(split))
    monkeypatch.setattr(builder, "EXPECTED_SICKLE_SPLIT_SHA256", builder.sha256_file(path))

    boundaries, denied, audit = builder.load_sickle_identity_boundaries(path)

    assert [boundary.name for boundary in boundaries] == ["sickle_official_validation"]
    assert denied == set(official_validation_ids)
    assert not denied.intersection(calibration_ids + internal_test_ids)
    assert audit["historical_train_subsplit_counts"] == {
        "calibration": 48,
        "internal_test": 48,
    }
    assert audit["historical_train_subsplits_enforced_as_holdout"] is False


def test_registry_uses_sample_identity_when_question_id_is_blank(tmp_path: Path) -> None:
    rows = [
        {
            "dataset": "BigEarthNet-S2",
            "split": "train",
            "role": "development",
            "sample_id": f"patch-{index}",
            "question_id": "",
            "image_path": f"patch-{index}.tif",
            "image_sha256": "",
            "question_sha256": "",
        }
        for index in range(2)
    ]
    path = tmp_path / "registry.parquet"
    builder.parquet.write_table(pa.Table.from_pylist(rows), path)

    _plant_train, boundaries, audit = builder.load_registry_context(path)

    development = next(item for item in boundaries if item.name == "registry_development")
    assert development.qualified_sample_ids == {
        builder.qualified_id("BigEarthNet-S2", "patch-0"),
        builder.qualified_id("BigEarthNet-S2", "patch-1"),
    }
    assert development.qualified_question_ids == set()
    assert audit["registry_rows"] == 2


def test_sickle_duplicate_content_is_refilled_without_changing_task_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    duplicate = digest("duplicate")
    selected = [record("SICKLE", index, "crop", content=duplicate) for index in range(2)]
    selected.append(record("SICKLE", 2, "crop", content=digest("unique")))
    for index, item in enumerate(selected):
        item["selection_rank"] = digest(f"selected-rank:{index}")
    replacement = record("SICKLE", 3, "crop")
    replacement_group = str(replacement["visual_group_id"])

    def finalize(records: list[dict[str, object]], _root: Path, _workers: int) -> None:
        for item in records:
            content = digest(f"refill:{item['sample_id']}")
            item["content_sha256"] = content
            item["component_sha256s"] = {"s2_npz": content}

    monkeypatch.setattr(builder, "finalize_sickle_hashes", finalize)
    output, audit = builder.refill_sickle_content_duplicates(
        selected,
        {replacement_group: {"crop": [replacement]}},
        sickle_root=tmp_path,
        workers=1,
        namespace="fixture-sickle-refill",
    )

    assert len(output) == 3
    assert Counter(item["quota_key"] for item in output) == {"crop": 3}
    assert len({item["content_sha256"] for item in output}) == 3
    assert audit["duplicate_record_excess"] == 1
    assert audit["refilled_by_task"] == {"crop": 1}


def test_rotating_remainders_preserve_every_source_in_every_shard() -> None:
    protocol = fixture_protocol()
    allocations = builder.task_shard_allocations(
        protocol.task_specs,
        protocol.shard_count,
        protocol.per_shard_dataset_quotas,
    )
    assert allocations[("PlantExpertVQA", "rare")] == (1, 0, 0, 0)
    assert allocations[("PlantExpertVQA", "common")] == (0, 1, 1, 1)
    for shard_index in range(4):
        total = sum(
            values[shard_index]
            for (dataset, _), values in allocations.items()
            if dataset == "PlantExpertVQA"
        )
        assert total == 1


def test_four_shards_have_exact_five_source_quotas_and_required_schema() -> None:
    protocol, shards = fixture_shards()
    assert len(shards) == 4
    for shard in shards:
        assert len(shard) == 5
        assert Counter(item["dataset"] for item in shard) == Counter(
            protocol.per_shard_dataset_quotas
        )
        for item in shard:
            assert not builder.validate_record_schema(item)
            assert set(builder.REQUIRED_RECORD_FIELDS).issubset(item)
            assert "source_index" in item


def test_overlap_gate_blocks_commit_and_never_writes_marker(tmp_path: Path) -> None:
    protocol, shards = fixture_shards()
    blocked = shards[0][0]
    boundary = builder.IdentityBoundary("sealed_test")
    boundary.add(
        dataset=str(blocked["dataset"]),
        sample_id="different-sample",
        component_sha256s=[str(blocked["content_sha256"])],
    )
    preflight = builder.run_preflight(shards, protocol, [boundary])
    assert preflight["passed"] is False
    assert (
        preflight["overlap_audit"]["boundaries"]["sealed_test"][
            "component_sha256_overlap"
        ]["count"]
        == 1
    )
    output = tmp_path / "blocked"
    with pytest.raises(PermissionError, match="preflight failed"):
        builder.commit_outputs(
            output,
            shards,
            preflight,
            protocol,
            config_sha256=digest("config"),
        )
    assert not output.exists()
    assert not (output / "cpu_preflight_pass.json").exists()


def test_shared_component_is_informational_when_full_content_is_unique() -> None:
    first = record("Agriculture-Vision", 1, "paired", content=digest("pair-1"))
    second = record("Agriculture-Vision", 2, "paired", content=digest("pair-2"))
    shared = digest("shared-rgb")
    first["component_sha256s"] = {"rgb": shared, "nir": digest("nir-1")}
    second["component_sha256s"] = {"rgb": shared, "nir": digest("nir-2")}

    audit = builder.audit_identity_content_overlaps([first, second], [])

    assert audit["passed"] is True
    assert audit["train_internal_duplicates"]["content_sha256s"] == []
    assert audit["train_internal_duplicates"]["component_sha256s"] == [shared]


def test_success_writes_index_shards_audit_then_marker(tmp_path: Path) -> None:
    protocol, shards = fixture_shards()
    boundary = builder.IdentityBoundary("sealed_test")
    boundary.add(
        dataset="AgroMind",
        sample_id="held-out",
        visual_group_id="held-out-visual",
        content_sha256=digest("held-out"),
        component_sha256s=[digest("held-out")],
        question_sha256=digest("held-out-question"),
    )
    preflight = builder.run_preflight(
        shards,
        protocol,
        [boundary],
        provenance={"fixture": True},
    )
    assert preflight["passed"] is True
    output = tmp_path / "manifests"
    marker = builder.commit_outputs(
        output,
        shards,
        preflight,
        protocol,
        config_sha256=digest("config"),
        provenance={"fixture": True},
    )
    expected = {
        *(f"shard_{index:02d}.jsonl" for index in range(4)),
        "identity_content_overlap_audit.json",
        "index.json",
        "cpu_preflight_pass.json",
    }
    assert {path.name for path in output.iterdir()} == expected
    assert marker["passed"] is True
    assert marker["evaluation_answers_read"] is False
    index = json.loads((output / "index.json").read_text())
    assert [item["name"] for item in index["shards"]] == [
        "shard_00.jsonl",
        "shard_01.jsonl",
        "shard_02.jsonl",
        "shard_03.jsonl",
    ]
    assert index["record_count"] == 20
    for shard_path in sorted(output.glob("shard_*.jsonl")):
        rows = [json.loads(line) for line in shard_path.read_text().splitlines()]
        assert len(rows) == 5
        assert all(set(builder.REQUIRED_RECORD_FIELDS).issubset(row) for row in rows)


def test_existing_output_directory_is_never_overwritten(tmp_path: Path) -> None:
    protocol, shards = fixture_shards()
    preflight = builder.run_preflight(shards, protocol, [])
    output = tmp_path / "already-exists"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("do not overwrite")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        builder.commit_outputs(
            output,
            shards,
            preflight,
            protocol,
            config_sha256=digest("config"),
        )
    assert sentinel.read_text() == "do not overwrite"
    assert not (output / "cpu_preflight_pass.json").exists()
