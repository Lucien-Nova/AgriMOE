"""Stable-suite GPU2 cotenant guard for the fresh summary-LR rerun."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def argv_sha256(argv: list[str] | tuple[str, ...]) -> str:
    if not isinstance(argv, (list, tuple)) or any(not isinstance(value, str) for value in argv):
        raise ValueError("argv must be a sequence of strings")
    return hashlib.sha256("\0".join(argv).encode()).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_process(pid: int) -> dict[str, object] | None:
    """Read one Linux process without accepting a recycled PID."""

    root = Path(f"/proc/{pid}")
    try:
        argv_bytes = (root / "cmdline").read_bytes().rstrip(b"\0")
        argv = argv_bytes.decode().split("\0") if argv_bytes else []
        stat = (root / "stat").read_text()
        fields = stat[stat.rfind(")") + 2 :].split()
        return {
            "pid": pid,
            "ppid": int(fields[1]),
            "start_ticks": int(fields[19]),
            "owner_uid": root.stat().st_uid,
            "argv": argv,
        }
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError):
        return None


def ancestor_pids(pid: int, *, maximum_depth: int = 64) -> list[int]:
    ancestors: list[int] = []
    seen = {pid}
    current = pid
    for _ in range(maximum_depth):
        row = read_process(current)
        if row is None:
            break
        parent = int(row["ppid"])
        if parent <= 0 or parent in seen:
            break
        ancestors.append(parent)
        seen.add(parent)
        current = parent
        if parent == 1:
            break
    return ancestors


def process_with_ancestry(pid: int) -> dict[str, object]:
    row = read_process(pid)
    if row is None:
        return {
            "pid": pid,
            "ppid": None,
            "start_ticks": None,
            "owner_uid": None,
            "argv": [],
            "ancestor_pids": [],
        }
    return {**row, "ancestor_pids": ancestor_pids(pid)}


def _option(argv: list[str] | tuple[str, ...], name: str) -> str | None:
    positions = [index for index, value in enumerate(argv) if value == name]
    if len(positions) != 1 or positions[0] + 1 >= len(argv):
        return None
    return argv[positions[0] + 1]


def root_identity(binding: dict[str, object]) -> dict[str, object]:
    pid = binding["root_pid"]
    if type(pid) is not int or pid <= 0:
        raise ValueError("suite root PID must be a positive integer")
    row = read_process(pid)
    queue_script = Path(str(binding["queue_script"]))
    observed_script_sha = file_sha256(queue_script) if queue_script.is_file() else None
    valid = bool(
        row is not None
        and row["start_ticks"] == binding["root_start_ticks"]
        and row["owner_uid"] == binding["owner_uid"]
        and binding["queue_script"] in row["argv"]
        and argv_sha256(row["argv"]) == binding["root_argv_sha256"]
        and observed_script_sha == binding["queue_script_sha256"]
    )
    return {
        "valid": valid,
        "pid": pid,
        "observed": row,
        "observed_queue_script_sha256": observed_script_sha,
    }


def resource_readiness(
    config: dict[str, object],
    free_mib: int,
    processes: list[dict[str, object]],
    *,
    suite_root: dict[str, object],
    own_pid: int | None = None,
    starting: bool = True,
) -> dict[str, object]:
    """Allow only GPU jobs proven to descend from the registered stable suite root."""

    if own_pid is not None and (type(own_pid) is not int or own_pid <= 0):
        raise ValueError("Own PID must be a positive integer")
    binding = config["allowed_cotenant_suite"]
    unknown: list[dict[str, object]] = []
    accepted: list[int] = []
    active: list[int] = []
    external = [row for row in processes if row.get("pid") != own_pid]
    root_valid = bool(suite_root.get("valid"))
    for row in external:
        pid = row.get("pid")
        if type(pid) is int:
            active.append(pid)
        argv = row.get("argv")
        result_dir = _option(argv, "--result_dir") if isinstance(argv, (list, tuple)) else None
        reasons = []
        if not root_valid:
            reasons.append("suite_root_identity")
        if row.get("owner_uid") != binding["owner_uid"]:
            reasons.append("owner_uid")
        if binding["root_pid"] not in row.get("ancestor_pids", []):
            reasons.append("ancestry")
        if not isinstance(argv, (list, tuple)) or len(argv) < 2:
            reasons.append("argv")
        elif argv[1] != binding["compute_script"]:
            reasons.append("compute_script")
        if result_dir is None or not os.path.abspath(result_dir).startswith(
            str(binding["result_dir_prefix"])
        ):
            reasons.append("result_dir_prefix")
        if reasons:
            unknown.append({"pid": pid, "reasons": reasons})
        elif type(pid) is int:
            accepted.append(pid)

    minimum_key = "minimum_free_mib_at_launch" if starting else "minimum_free_mib_runtime"
    minimum = config[minimum_key]
    return {
        "ready": not unknown and free_mib >= minimum,
        "free_mib": free_mib,
        "minimum_free_mib": minimum,
        "suite_root_required": bool(external),
        "suite_root_valid": root_valid if external else None,
        "suite_root": suite_root,
        "accepted_cotenant_pids": accepted,
        "unknown_processes": unknown,
        "active_external_pids": active,
    }


__all__ = [
    "ancestor_pids",
    "argv_sha256",
    "file_sha256",
    "process_with_ancestry",
    "read_process",
    "resource_readiness",
    "root_identity",
]
