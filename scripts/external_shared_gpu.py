"""Pure, fail-closed checks for explicitly registered GPU co-tenants."""

from __future__ import annotations


def validate_process(record: dict) -> None:
    if not isinstance(record, dict):
        raise ValueError("Process identity must be a mapping")
    if type(record.get("pid")) is not int or record["pid"] <= 0:
        raise ValueError("PID must be a positive integer")
    ticks = record.get("start_ticks")
    if type(ticks) is not str or not ticks.isascii() or not ticks.isdigit() or int(ticks) <= 0:
        raise ValueError("Process start ticks must be a positive decimal string")
    argv = record.get("argv")
    if (
        type(argv) is not list
        or not argv
        or any(type(arg) is not str or not arg or "\0" in arg for arg in argv)
    ):
        raise ValueError("A complete, nonempty process argv is required")


def process_is_exact(actual: dict | None, expected: dict) -> bool:
    validate_process(expected)
    if actual is None:
        return False
    validate_process(actual)
    return all(actual[key] == expected[key] for key in ("pid", "start_ticks", "argv"))


def resource_readiness(
    snapshot: dict,
    expected_uuid: str,
    allowed: list[dict],
    *,
    own_pid: int,
    starting: bool,
    minimum_free_mib: int,
) -> dict:
    if type(expected_uuid) is not str or not expected_uuid.startswith("GPU-"):
        raise ValueError("A physical GPU UUID is required")
    if snapshot.get("gpu_uuid") != expected_uuid:
        raise ValueError("GPU UUID mismatch")
    if type(own_pid) is not int or own_pid <= 0 or type(starting) is not bool:
        raise ValueError("Invalid own PID or resource phase")
    if type(minimum_free_mib) is not int or minimum_free_mib <= 0:
        raise ValueError("Minimum free memory must be a positive integer")
    free = snapshot.get("free_mib")
    if type(free) is not int or free < 0:
        raise ValueError("Free memory must be a nonnegative integer")
    processes = snapshot.get("processes")
    if type(allowed) is not list or type(processes) is not list:
        raise ValueError("Process lists must be explicit")
    for records in (allowed, processes):
        for record in records:
            validate_process(record)
        if len({record["pid"] for record in records}) != len(records):
            raise ValueError("Duplicate process identity")
    if own_pid in {record["pid"] for record in allowed}:
        raise ValueError("The experiment must not whitelist itself as another tenant")
    registered = {record["pid"]: record for record in allowed}
    unknown = []
    for record in processes:
        if record["pid"] == own_pid and not starting:
            continue
        expected = registered.get(record["pid"])
        if expected is None or not process_is_exact(record, expected):
            unknown.append(record["pid"])
    return {
        "ready": not unknown and free >= minimum_free_mib,
        "gpu_uuid": expected_uuid,
        "free_mib": free,
        "minimum_free_mib": minimum_free_mib,
        "unknown_pids": sorted(unknown),
        "active_pids": sorted(record["pid"] for record in processes),
    }
