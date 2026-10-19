"""Capacity-based sharing with foreign users; never signal any GPU process."""

from __future__ import annotations


def capacity_readiness(
    snapshot: dict, uuid: str, *, own_pid: int, own_uid: int, starting: bool, minimum_free_mib: int
) -> dict:
    if type(uuid) is not str or not uuid.startswith("GPU-") or snapshot.get("gpu_uuid") != uuid:
        raise ValueError("Physical GPU UUID mismatch")
    for name, value, minimum in (
        ("own_pid", own_pid, 1),
        ("own_uid", own_uid, 0),
        ("minimum_free_mib", minimum_free_mib, 1),
        ("free_mib", snapshot.get("free_mib"), 0),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid resource count {name}")
    if type(starting) is not bool or type(snapshot.get("processes")) is not list:
        raise ValueError("Explicit phase and process inventory required")
    pids, foreign, unregistered_own = set(), [], []
    for process in snapshot["processes"]:
        if type(process) is not dict:
            raise ValueError("Process ownership record must be a mapping")
        pid, uid = process.get("pid"), process.get("uid")
        if type(pid) is not int or pid <= 0 or type(uid) is not int or uid < 0 or pid in pids:
            raise ValueError("Unknown owner, malformed PID, or duplicate process")
        pids.add(pid)
        if pid == own_pid and uid != own_uid:
            raise ValueError("Current PID ownership disagrees")
        if uid != own_uid:
            foreign.append({"pid": pid, "uid": uid})
        elif pid != own_pid or starting:
            unregistered_own.append(pid)
    return {
        "ready": not unregistered_own and snapshot["free_mib"] >= minimum_free_mib,
        "gpu_uuid": uuid,
        "free_mib": snapshot["free_mib"],
        "minimum_free_mib": minimum_free_mib,
        "foreign_processes_observed_not_signaled": sorted(foreign, key=lambda x: x["pid"]),
        "unregistered_same_uid_pids": sorted(unregistered_own),
        "active_pids": sorted(pids),
    }
