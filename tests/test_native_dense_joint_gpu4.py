import pytest

from scripts.native_dense_joint_gpu4 import GPU4_UUID, validate_gpu4


def test_only_registered_physical_gpu4_allowed():
    config = {
        "gpu_uuid": GPU4_UUID,
        "status": "NATIVE_DENSE_JOINT_PILOT_REGISTERED",
        "test_allowed": False,
        "data_manifest": {"path": "data.json", "sha256": "bound"},
    }
    validate_gpu4(config, GPU4_UUID)
    with pytest.raises(PermissionError):
        validate_gpu4(config, "GPU-other")
    config["gpu_uuid"] = "GPU-other"
    with pytest.raises(PermissionError):
        validate_gpu4(config, GPU4_UUID)


def test_data_must_be_frozen_and_test_is_forbidden():
    config = {
        "gpu_uuid": GPU4_UUID,
        "status": "NATIVE_DENSE_JOINT_PILOT_REGISTERED",
        "test_allowed": False,
    }
    with pytest.raises(ValueError, match="manifest"):
        validate_gpu4(config, GPU4_UUID)
    config["test_allowed"] = True
    with pytest.raises(PermissionError):
        validate_gpu4(config, GPU4_UUID)
