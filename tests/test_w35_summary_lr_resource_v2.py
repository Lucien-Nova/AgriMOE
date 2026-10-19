import hashlib

import pytest

from scripts import w35_summary_lr_resource_v2 as resource


def config():
    return {
        "minimum_free_mib_at_launch": 24000,
        "minimum_free_mib_runtime": 3072,
        "allowed_cotenant_suite": {
            "root_pid": 100,
            "root_start_ticks": 200,
            "root_argv_sha256": "root-sha",
            "owner_uid": 1010,
            "queue_script": "/tmp/queue.sh",
            "queue_script_sha256": "queue-sha",
            "compute_script": "/suite/train.py",
            "result_dir_prefix": "/suite/results/",
        },
    }


def root(valid=True):
    return {"valid": valid, "pid": 100, "observed": None}


def process(pid=300, **updates):
    row = {
        "pid": pid,
        "ppid": 250,
        "start_ticks": 400,
        "owner_uid": 1010,
        "argv": ["python", "/suite/train.py", "--result_dir", "/suite/results/run-a"],
        "ancestor_pids": [250, 100, 1],
    }
    return {**row, **updates}


def test_registered_descendant_is_accepted_but_leaf_pid_can_rotate():
    rows = [process(300), process(301, ppid=251, ancestor_pids=[251, 100, 1])]
    result = resource.resource_readiness(config(), 30000, rows, suite_root=root())
    assert result["ready"] is True
    assert result["accepted_cotenant_pids"] == [300, 301]


@pytest.mark.parametrize(
    "updates,reason",
    [
        ({"ancestor_pids": [250, 1]}, "ancestry"),
        ({"owner_uid": 999}, "owner_uid"),
        ({"argv": ["python", "/suite/other.py", "--result_dir", "/suite/results/a"]}, "compute_script"),
        ({"argv": ["python", "/suite/train.py", "--result_dir", "/other/a"]}, "result_dir_prefix"),
        ({"argv": ["python", "/suite/train.py"]}, "result_dir_prefix"),
    ],
)
def test_unregistered_gpu_process_is_rejected(updates, reason):
    result = resource.resource_readiness(
        config(), 45000, [process(**updates)], suite_root=root()
    )
    assert result["ready"] is False
    assert reason in result["unknown_processes"][0]["reasons"]


def test_invalid_or_recycled_root_rejects_descendant_claim():
    result = resource.resource_readiness(config(), 45000, [process()], suite_root=root(False))
    assert result["ready"] is False
    assert "suite_root_identity" in result["unknown_processes"][0]["reasons"]


def test_root_may_end_only_when_gpu_has_no_external_process():
    result = resource.resource_readiness(config(), 45000, [], suite_root=root(False))
    assert result["ready"] is True
    assert result["suite_root_required"] is False
    assert result["suite_root_valid"] is None


def test_own_process_is_not_treated_as_cotenant():
    result = resource.resource_readiness(
        config(), 45000, [process(777, owner_uid=999, ancestor_pids=[])], suite_root=root(False), own_pid=777
    )
    assert result["ready"] is True
    assert result["active_external_pids"] == []


@pytest.mark.parametrize(
    "starting,free_mib,ready",
    [(True, 24000, True), (True, 23999, False), (False, 3072, True), (False, 3071, False)],
)
def test_launch_and_runtime_memory_thresholds(starting, free_mib, ready):
    result = resource.resource_readiness(
        config(), free_mib, [], suite_root=root(False), starting=starting
    )
    assert result["ready"] is ready


def test_root_identity_binds_pid_start_uid_argv_and_queue_file(monkeypatch, tmp_path):
    queue = tmp_path / "queue.sh"
    queue.write_text("echo safe\n")
    argv = ["SCREEN", "bash", str(queue)]
    binding = {
        **config()["allowed_cotenant_suite"],
        "queue_script": str(queue),
        "queue_script_sha256": hashlib.sha256(queue.read_bytes()).hexdigest(),
        "root_argv_sha256": resource.argv_sha256(argv),
    }
    observed = {
        "pid": 100,
        "ppid": 1,
        "start_ticks": 200,
        "owner_uid": 1010,
        "argv": argv,
    }
    monkeypatch.setattr(resource, "read_process", lambda pid: observed)
    assert resource.root_identity(binding)["valid"] is True
    observed["start_ticks"] = 201
    assert resource.root_identity(binding)["valid"] is False
    observed["start_ticks"] = 200
    queue.write_text("echo changed\n")
    assert resource.root_identity(binding)["valid"] is False


def test_invalid_own_pid_rejected():
    with pytest.raises(ValueError, match="Own PID"):
        resource.resource_readiness(config(), 45000, [], suite_root=root(), own_pid=0)
