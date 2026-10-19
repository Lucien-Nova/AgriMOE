"""CPU-only RSGPT GPU2 continuation registration checks."""

from pathlib import Path

import pytest

from scripts.resume_rsgpt_single_run_gpu2 import GPU2_UUID, validate_config


def test_gpu2_resume_registration_rejects_other_gpu(tmp_path: Path):
    script = tmp_path / "worker.py"
    script.write_text("worker")
    from scripts import run_external_single_run_formal_test as runner

    config = {
        "status": "RSGPT_SINGLE_RUN_GPU2_RESUME_REGISTERED",
        "model_id": "rsgpt_reproduction_track_b",
        "gpu_uuid": GPU2_UUID,
        "test_allowed": True,
        "holdout_allowed": False,
        "implementation": {
            "path": "scripts/resume_rsgpt_single_run_gpu2.py",
            "sha256": runner.digest(script),
        },
    }
    validate_config(config, script)
    config["gpu_uuid"] = "GPU-unregistered"
    with pytest.raises(PermissionError, match="contract"):
        validate_config(config, script)
