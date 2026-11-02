from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scripts import transfer_agrimoe_uniform_sft_gpu7_v1 as t

CONFIG = Path(__file__).resolve().parents[1] / "configs/development" / (t.TRIAL + ".json")


@pytest.mark.parametrize("exit_code", [0, 7, -15])
def test_actual_unreaped_child_exit_can_be_audited_without_restarting(exit_code):
    command = (
        "import sys; sys.exit(" + str(exit_code) + ")"
        if exit_code >= 0
        else "import os,signal; os.kill(os.getpid(),signal.SIGTERM)"
    )
    proc = subprocess.Popen([sys.executable, "-c", command])
    try:
        deadline = time.monotonic() + 10
        initial = t.observed(proc.pid)
        while time.monotonic() < deadline:
            row = t.observed(proc.pid)
            if row["state"] == "Z":
                break
            time.sleep(0.01)
        else:
            pytest.fail("Child did not exit")
        assert row["start_ticks"] == initial["start_ticks"]
        assert row["ppid"] == os.getpid()
        assert os.waitstatus_to_exitcode(row["wait_status"]) == exit_code
    finally:
        proc.wait(timeout=10)


def test_stat_parser_handles_parentheses_in_process_names():
    fields = ["S", "42"] + ["0"] * 50
    fields[19] = "12345"
    fields[49] = "1792"
    result = t.process_record("9 (name with ) and spaces) " + " ".join(fields))
    assert result == {"state": "S", "ppid": 42, "start_ticks": 12345, "wait_status": 1792}


@pytest.mark.parametrize(
    "mutation", ["budget", "gpu", "scope", "generation", "updates", "authorization"]
)
def test_transfer_cannot_expand_training_or_devices(mutation):
    c = t.d.read(CONFIG)
    original = copy.deepcopy(c)
    t.validate(c)
    if mutation == "budget":
        c["budget"]["optimizer_updates"] += 1
    elif mutation == "gpu":
        c["resource"]["gpu_uuids"]["20261054"] = c["resource"]["gpu_uuids"]["20261052"]
    elif mutation == "scope":
        c["scope"]["test_access"] = True
    elif mutation == "generation":
        c["generation"]["min_new_tokens"] = 2
    elif mutation == "updates":
        c["training"]["updates_per_arm"] = 512
    else:
        c["approved_by_user"] = False
    with pytest.raises(ValueError):
        t.validate(c)
    assert t.d.read(CONFIG) == original


def test_failed_process_cannot_be_scored_even_if_receipt_claims_success(tmp_path):
    with pytest.raises(ValueError, match="Actual child completion"):
        t.verify_child(tmp_path, {"exit_code": 1, "launcher_succeeded": True}, {})


def test_missing_seal_is_not_a_successful_completion(tmp_path):
    t.d.write(tmp_path / "registration.json", {"synthetic": True})
    receipt = t.completion(tmp_path, {}, 20261054, 0, 1.0)
    assert receipt["exit_code"] == 0
    assert receipt["launcher_succeeded"] is False


@pytest.mark.parametrize("exit_code", [0, 5])
def test_transfer_launches_only_gpu7_and_preserves_inherited_worker(
    tmp_path, monkeypatch, exit_code
):
    from scripts import diagnose_agrimoe_prefix_ablation_v1 as prefix
    from scripts import diagnose_agrimoe_update_stability_v1 as legacy
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resource

    c = t.d.read(CONFIG)
    c["source_tree_sha256"] = "a" * 64
    assets = tmp_path / "project"
    assets.mkdir()
    oldout = tmp_path / "original/outputs/old"
    child52 = oldout / "seed20261052"
    child52.mkdir(parents=True)
    old = copy.deepcopy(c)
    old["experiment_id"] = "original"
    oldreg = tmp_path / "original.json"
    t.d.write(oldreg, old)
    t.d.write(child52 / "registration.json", old)
    t.d.write(child52 / "provenance.json", {"synthetic": True})
    t.d.write(child52 / "measurement_seal.json", {"synthetic": True})
    inherited = c["inherited"]
    inherited.update(
        registration={"path": str(oldreg), "sha256": t.d.digest(oldreg)}, output_dir=str(oldout)
    )
    path = tmp_path / "transfer.json"
    path.write_text(json.dumps(c, indent=4) + "\n")
    planpath = tmp_path / "autoresearch/plans" / Path(c["controller_plan"]).name
    planpath.parent.mkdir(parents=True)
    t.d.write(
        planpath,
        {
            "runtime_registration_sha256": t.d.digest(path),
            "source_tree_sha256": c["source_tree_sha256"],
            "resource": c["resource"],
            "approved_by_user": True,
        },
    )
    out = tmp_path / "outputs" / t.TRIAL
    monkeypatch.setattr(t, "ROOT", tmp_path)
    monkeypatch.setattr(t, "validate", lambda value: out)
    monkeypatch.setattr(prefix, "_clean_git", lambda *a: None)
    monkeypatch.setattr(legacy, "tree_digest", lambda: "a" * 64)
    monkeypatch.setattr(t.subprocess, "check_output", lambda *a, **kw: "f" * 40)
    checked, killed, spawned = [], [], []
    monkeypatch.setattr(resource, "check_gpu_resource", lambda value: checked.append(value))
    monkeypatch.setattr(t.os, "kill", lambda pid, sig: killed.append(pid))
    worker_reads = 0

    def observe(pid):
        nonlocal worker_reads
        for role in ("launcher", "supervisor"):
            if pid == inherited[role + "_pid"]:
                return {"state": "T", "start_ticks": inherited[role + "_start_ticks"]}
        assert pid == inherited["worker_pid"]
        worker_reads += 1
        return {
            "state": "R" if worker_reads == 1 else "Z",
            "start_ticks": inherited["worker_start_ticks"],
            "ppid": inherited["launcher_pid"],
            "wait_status": 0,
        }

    monkeypatch.setattr(t, "observed", observe)
    hz = os.sysconf("SC_CLK_TCK")
    monkeypatch.setattr(
        t.time, "clock_gettime", lambda clock: inherited["worker_start_ticks"] / hz + 1.0
    )

    class Process:
        pid = 123456

        def __init__(self, cmd, **kw):
            spawned.append(cmd)
            assert t.d.digest(out / "registration.json") == t.d.digest(path)
            assert t.d.digest(out / "seed20261054/registration.json") == t.d.digest(path)
            assert kw["env"]["CUDA_VISIBLE_DEVICES"] == c["resource"]["gpu_uuids"]["20261054"]
            assert int(kw["env"]["AGRIMOE_SFT_LEASE"]) in kw["pass_fds"]
            if exit_code == 0:
                t.d.write(out / "seed20261054/measurement_seal.json", {"synthetic": True})

        def poll(self):
            return exit_code

        def wait(self):
            return exit_code

    monkeypatch.setattr(t.subprocess, "Popen", Process)
    if exit_code == 0:
        t.run(c, path, assets)
        assert (out / "measurement_seal.json").is_file()
    else:
        with pytest.raises(ValueError, match="incomplete/failed"):
            t.run(c, path, assets)
        assert (out / "failure.json").is_file()
    assert len(spawned) == 1
    assert killed == [inherited["supervisor_pid"], inherited["launcher_pid"]]
    assert inherited["worker_pid"] not in killed
    receipt = t.d.read(out / "seed20261052_adopted_receipt.json")
    assert receipt["exit_code"] == 0 and receipt["launcher_succeeded"] is True
    assert checked[0]["require_no_compute_apps"] is False
    assert checked[0]["gpu_uuid"] == c["resource"]["gpu_uuids"]["20261054"]
