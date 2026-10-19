from pathlib import Path

import pytest

from scripts.resume_agrichat_single_run_gpu3 import GPU3_UUID, validate_config
from scripts.run_external_single_run_formal_test import digest


def test_resume_refuses_wrong_gpu_and_changed_worker(tmp_path: Path):
    script = tmp_path / "worker.py"
    script.write_text("worker")
    config = {
        "status": "AGRICHAT_GPU3_HARDWARE_ONLY_RESUME_REGISTERED",
        "model_id": "agrichat_7b",
        "execution_gpu_uuid": GPU3_UUID,
        "test_allowed": True,
        "holdout_allowed": False,
        "implementation": {
            "path": "scripts/resume_agrichat_single_run_gpu3.py",
            "sha256": digest(script),
        },
    }
    validate_config(config, script)
    config["execution_gpu_uuid"] = "GPU-other"
    with pytest.raises(PermissionError):
        validate_config(config, script)
    config["execution_gpu_uuid"] = GPU3_UUID
    script.write_text("changed")
    with pytest.raises(PermissionError):
        validate_config(config, script)
