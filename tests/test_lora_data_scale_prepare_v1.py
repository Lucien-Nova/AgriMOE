import copy
import hashlib

import pyarrow as pa
import pyarrow.parquet as parquet
import pytest

from scripts import prepare_agrimoe_lora_data_scale_v1 as s


def row(identity="a", task=0):
    return {
        "dataset": "PlantExpertVQA",
        "source_split": "train",
        "sample_id": identity,
        "content_sha256": identity,
        "visual_group_id": identity,
        "task_id": task,
        "answer_mode": "short" if task in (1, 2) else "generation",
    }


def test_unique_images_and_task_modes():
    report = s.inspect_rows([row("a", 0), row("b", 1)], set())
    assert report["unique_image_count"] == report["record_count"] == 2
    assert report["task_counts"] == {0: 1, 1: 1}
    assert report["answer_mode_counts"] == {"generation": 1, "short": 1}


@pytest.mark.parametrize("field", ["sample_id", "content_sha256", "visual_group_id"])
def test_duplicate_identities_rejected(field):
    other = row("b")
    other[field] = "a"
    with pytest.raises(ValueError, match="Duplicate"):
        s.inspect_rows([row(), other], set())


@pytest.mark.parametrize(
    "change", [{"source_split": "test"}, {"task_id": 6}, {"answer_mode": "short"}]
)
def test_incompatible_rows_rejected(change):
    with pytest.raises(ValueError):
        s.inspect_rows([{**row(), **change}], set())


def test_non_train_image_collision_rejected():
    with pytest.raises(ValueError, match="Non-Train image overlap"):
        s.inspect_rows([row()], {"a"})


def test_registry_projects_identity_columns_and_excludes_every_non_train_role(
    tmp_path, monkeypatch
):
    path = tmp_path / "registry.parquet"
    parquet.write_table(
        pa.table(
            {
                "role": [
                    "training",
                    "development",
                    "fixed_test_candidate",
                    "independent_test_candidate",
                ],
                "image_sha256": ["a", "b", "c", "d"],
                "answer": ["must not read"] * 4,
            }
        ),
        path,
    )
    real = parquet.ParquetFile
    projections = []

    class Projected:
        def __init__(self, path):
            self.reader = real(path)

        def iter_batches(self, *, columns):
            projections.append(columns)
            return self.reader.iter_batches(columns=columns)

    monkeypatch.setattr(parquet, "ParquetFile", Projected)
    assert s.non_train_hashes(path) == {"b", "c", "d"}
    assert projections == [["role", "image_sha256"]]


@pytest.mark.parametrize("change", ["encoder", "chunk", "count", "incomplete"])
def test_cache_provenance_or_chunk_set_drift_rejected(change):
    state = {
        "complete": True,
        "config_sha256": "c",
        "visual_chunks": {"x": {"sha256": "h", "record_count": 1}},
        "stage1_checkpoint_sha256": "s",
        "dofa_checkpoint_sha256": "d",
    }
    marker = {
        "passed": True,
        "status": "AGRIMOE_FULLSCALE_CACHE_COMPLETE",
        "config_sha256": "c",
        "chunk_count": 1,
        "record_count": 1,
        "visual_chunk_set_sha256": hashlib.sha256(b"h").hexdigest(),
    }
    old = {
        "status": "PASS",
        "sealed_test_used": False,
        "provenance": {"stage1_checkpoint": {"sha256": "s"}, "dofa_checkpoint": {"sha256": "d"}},
    }
    s.check_cache_metadata(marker, state, old)
    state = copy.deepcopy(state)
    if change == "encoder":
        state["stage1_checkpoint_sha256"] = "different"
    elif change == "chunk":
        state["visual_chunks"]["x"]["sha256"] = "different"
    elif change == "count":
        marker["record_count"] += 1
    else:
        state["complete"] = False
    with pytest.raises(ValueError):
        s.check_cache_metadata(marker, state, old)


def test_proposal_refuses_execution_enablement():
    config = s.read(s.ROOT / "configs/development/agrimoe_lora_data_scale_20261105_v1.json")
    config["execution_enabled"] = True
    with pytest.raises(ValueError, match="cannot authorize"):
        s.preflight(config)
