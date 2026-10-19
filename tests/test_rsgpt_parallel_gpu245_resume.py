import copy

import pytest

from scripts import run_rsgpt_parallel_gpu245_resume as module


def test_registered_ranges_are_contiguous_and_balanced():
    ranges = list(module.EXPECTED_RANGES.values())
    assert ranges[0][0] == 70597
    assert ranges[-1][1] == 120902
    assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))
    sizes = [end - start for start, end in ranges]
    assert max(sizes) - min(sizes) <= 1


def test_validate_range_rows_rejects_identity_drift():
    records = [{"dataset": "d", "split": "test", "question_id": "q"}]
    row = {
        "dataset": "d",
        "split": "test",
        "question_id": "wrong",
        "model_id": module.MODEL_ID,
        "checkpoint_sha256": "sha",
    }
    with pytest.raises(ValueError, match="identity drift"):
        module.validate_range_rows([row], records, 0, "sha")


def test_validate_config_rejects_gap(monkeypatch, tmp_path):
    script = tmp_path / "runner.py"
    script.write_text("registered")
    config = {
        "status": module.STATUS,
        "model_id": module.MODEL_ID,
        "test_allowed": True,
        "holdout_allowed": False,
        "total_count": 188743,
        "prefix_count": 70597,
        "head_end": 120902,
        "prefix_sha256": module.PREFIX_SHA256,
        "old_tail_config_sha256": module.OLD_TAIL_CONFIG_SHA256,
        "gpu_uuids": module.GPU_UUIDS,
        "ranges": {key: list(value) for key, value in module.EXPECTED_RANGES.items()},
        "implementation": {
            "path": "scripts/run_rsgpt_parallel_gpu245_resume.py",
            "sha256": module.runner.digest(script),
        },
    }
    broken = copy.deepcopy(config)
    broken["ranges"]["shard1"][0] += 1
    monkeypatch.setattr(module, "EXPECTED_RANGES", {
        key: tuple(value) for key, value in broken["ranges"].items()
    })
    with pytest.raises(ValueError, match="gap or overlap"):
        module.validate_config(broken, script)
