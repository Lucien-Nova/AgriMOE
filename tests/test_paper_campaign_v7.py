import os
import subprocess
import sys
import time

import pytest

from scripts import agrimoe_paper_campaign_v7 as v7


def test_zombie_exit_status_and_pid_identity_are_observable():
    proc = subprocess.Popen([sys.executable, "-c", "raise SystemExit(7)"])
    try:
        state = v7.process_state(proc.pid)
        spec = {"pid": proc.pid, "start_ticks": state["start_ticks"]}
        for _ in range(100):
            state = v7.checked_process(spec)
            if state["state"] == "Z":
                break
            time.sleep(0.01)
        assert state["state"] == "Z"
        assert os.waitstatus_to_exitcode(state["exit_status"]) == 7
        with pytest.raises(ValueError, match="reused"):
            v7.checked_process({**spec, "start_ticks": spec["start_ticks"] + 1})
    finally:
        proc.wait()


def test_source_shutdown_signals_term_before_cont():
    import signal
    from unittest.mock import patch

    c = {"live_handoff": {"controller": {"pid": 123, "start_ticks": 4}}}
    with (
        patch.object(v7, "checked_process", side_effect=[{"state": "T"}, FileNotFoundError()]),
        patch.object(v7.os, "kill") as kill,
    ):
        v7.stop_source(c)
    assert [call.args for call in kill.call_args_list] == [
        (123, signal.SIGTERM),
        (123, signal.SIGCONT),
    ]


def test_missing_source_controller_already_closed():
    from unittest.mock import patch

    c = {"live_handoff": {"controller": {"pid": 123, "start_ticks": 4}}}
    with (
        patch.object(v7, "checked_process", side_effect=FileNotFoundError()),
        patch.object(v7.os, "kill") as kill,
    ):
        v7.stop_source(c)
    kill.assert_not_called()


def test_controller_counts_adopted_worker_and_launches_only_four_new_jobs(tmp_path, monkeypatch):
    import json

    from scripts import aggregate_agrimoe_paper_campaign_v1 as aggregate

    root = tmp_path / "out"
    source = tmp_path / "source"
    source.mkdir()
    c = {
        "budget": {**v7.shared.BUDGET, "max_concurrent_jobs": 5},
        "initial_completed_jobs": [],
        "live_handoff": {
            "controller": {"pid": 11},
            "active": {
                "old": {"pid": 12, "gpu_uuid": v7.shared.GPU_UUIDS[0], "started_unix": time.time()}
            },
        },
        "resume_inheritance": {"jobs": {"old": {}}},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c))
    jobs = [{"id": j} for j in ["old", "new1", "new2", "new3", "new4", "new5"]]
    monkeypatch.setattr(v7, "validate", lambda *args: root)
    monkeypatch.setattr(v7.shared, "preflight", lambda *args: {"fixture": True})
    monkeypatch.setattr(v7.shared, "prepared", lambda *args: (tmp_path, jobs))
    monkeypatch.setattr(v7, "check_gpu_resource", lambda *args: None)
    monkeypatch.setattr(v7, "SOURCE", source)
    monkeypatch.setattr(aggregate, "aggregate", lambda *args: None)
    polls = [0]

    def checked(spec):
        if spec["pid"] == 11:
            return {"state": "T"}
        polls[0] += 1
        return {"state": "S" if polls[0] < 3 else "Z", "exit_status": 0}

    monkeypatch.setattr(v7, "checked_process", checked)

    def copy(c, path, root, job, **kwargs):
        out = root / job["id"]
        out.mkdir()
        for name in ["measurement_seal.json", "audit.json", "inheritance.json"]:
            (out / name).write_text("{}")
        receipt = {"exit_code": 0, "elapsed_seconds": 0.1}
        (out / "receipt.json").write_text(json.dumps(receipt))
        return receipt

    monkeypatch.setattr(v7, "copy_sealed", copy)
    monkeypatch.setattr(v7, "stop_source", lambda *args: None)
    monkeypatch.setattr(v7.shared, "audit_job", lambda *args: {"status": "PASS"})
    real_sleep = time.sleep
    seen = []

    def sleep(_):
        if (root / "progress.json").exists():
            snap = json.loads((root / "progress.json").read_text())
            seen.append(len(snap["active"]) + len(snap["adopted_active"]))
        real_sleep(0.05)

    monkeypatch.setattr(v7.time, "sleep", sleep)

    def command(path, job, gpu):
        return [
            sys.executable,
            "-c",
            "import sys,json,hashlib,time; from pathlib import Path; p=Path(sys.argv[1]); "
            "time.sleep(.1); (p/'marker').write_text('ok'); "
            "(p/'measurement_seal.json').write_text("
            "json.dumps({'marker':hashlib.sha256(b'ok').hexdigest()}))",
            str(root / job["id"]),
        ]

    monkeypatch.setattr(v7.shared, "worker_command", command)
    v7.run(c, path)
    assert max(seen) == 5
    assert seen[0] == 5
    assert (
        json.loads((root / "progress.json").read_text())["status"]
        == "COMPLETE_CPU_EVIDENCE_AUDIT_PASS"
    )
