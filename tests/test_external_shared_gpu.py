"""No real processes or GPUs are needed for shared-resource policy tests."""

from copy import deepcopy

import pytest

from scripts.external_shared_gpu import process_is_exact, resource_readiness, validate_process

TENANT = {"pid": 11, "start_ticks": "12345", "argv": ["python", "other_project.py"]}
OWN = {"pid": 22, "start_ticks": "12346", "argv": ["python", "registered_test.py"]}


def ready(*, processes=None, free=26000, starting=True, allowed=None, **kwargs):
    return resource_readiness(
        {
            "gpu_uuid": "GPU-test",
            "free_mib": free,
            "processes": [TENANT] if processes is None else processes,
        },
        "GPU-test",
        [TENANT] if allowed is None else allowed,
        own_pid=22,
        starting=starting,
        minimum_free_mib=26000,
        **kwargs,
    )


def test_exact_tenant_allowed_without_mutation():
    before = deepcopy(TENANT)
    assert ready()["ready"]
    assert TENANT == before
    assert ready(processes=[])["ready"]
    assert ready(processes=[TENANT, OWN], starting=False)["ready"]
    assert not ready(processes=[TENANT, OWN])["ready"]


@pytest.mark.parametrize(
    "field,value", [("pid", 33), ("start_ticks", "9999"), ("argv", ["python", "different.py"])]
)
def test_pid_reuse_and_command_changes_rejected(field, value):
    changed = {**TENANT, field: value}
    assert not process_is_exact(changed, TENANT)
    result = ready(processes=[changed])
    assert not result["ready"]
    assert result["unknown_pids"] == [changed["pid"]]


def test_multiple_exact_cotenants_and_absent_process():
    second = {"pid": 33, "start_ticks": "7777", "argv": ["python", "third.py"]}
    assert ready(processes=[TENANT, second], allowed=[TENANT, second])["ready"]
    assert not process_is_exact(None, TENANT)


@pytest.mark.parametrize("free", [0, 25999])
def test_insufficient_memory_is_not_ready(free):
    assert not ready(free=free)["ready"]


@pytest.mark.parametrize("free", [True, -1, "26000", 26000.0, None])
def test_invalid_memory_fails_closed(free):
    with pytest.raises(ValueError):
        ready(free=free)


@pytest.mark.parametrize(
    "field,value",
    [
        ("pid", True),
        ("pid", 0),
        ("pid", "11"),
        ("start_ticks", 12345),
        ("start_ticks", "-1"),
        ("start_ticks", "0"),
        ("start_ticks", "１２３"),
        ("argv", []),
        ("argv", "python"),
        ("argv", ["python", ""]),
        ("argv", ["python", "a\0b"]),
    ],
)
def test_invalid_process_schema(field, value):
    with pytest.raises(ValueError):
        validate_process({**TENANT, field: value})


def test_uuid_duplicates_and_self_whitelist_fail_closed():
    with pytest.raises(ValueError, match="UUID"):
        resource_readiness(
            {"gpu_uuid": "GPU-wrong"},
            "GPU-test",
            [],
            own_pid=22,
            starting=True,
            minimum_free_mib=26000,
        )
    with pytest.raises(ValueError, match="Duplicate"):
        ready(processes=[TENANT, TENANT])
    with pytest.raises(ValueError, match="Duplicate"):
        ready(allowed=[TENANT, TENANT])
    with pytest.raises(ValueError, match="whitelist itself"):
        ready(allowed=[OWN])
