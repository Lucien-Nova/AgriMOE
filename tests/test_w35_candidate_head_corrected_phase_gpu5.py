import json
from pathlib import Path

import pytest

from scripts.prepare_w35_candidate_head_pilot import digest
from scripts.run_w35_candidate_head_corrected_phase_gpu5 import (
    REQUIRED_CACHE_FILES,
    exclusive,
    verify_cache,
)


def test_phase_claim_is_exclusive(tmp_path: Path):
    p = tmp_path / "started.json"
    exclusive(p, {"config_sha256": "a"})
    with pytest.raises(FileExistsError):
        exclusive(p, {"config_sha256": "a"})


def test_cache_required_members_and_consumption_guard(tmp_path: Path):
    for name in REQUIRED_CACHE_FILES:
        (tmp_path / name).write_text("bound")
    marker = {
        "status": "FROZEN_FEATURES_AND_BASELINE_SEALED",
        "split_manifest_sha256": "split",
        "files": {name: digest(tmp_path / name) for name in REQUIRED_CACHE_FILES},
    }
    p = tmp_path / "cache_completion.json"
    p.write_text(json.dumps(marker))
    config = {"split_manifest": {"sha256": "split"}}
    assert verify_cache(tmp_path, config)["status"] == marker["status"]
    (tmp_path / "pilot_report.json").write_text("{}")
    with pytest.raises(PermissionError, match="consumed"):
        verify_cache(tmp_path, config)
