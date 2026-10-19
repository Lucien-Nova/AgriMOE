import pytest
from scripts import register_native_gpu2_continuation as worker


def report():
    return {
        "status": "NATIVE_RESIDENT_GPU2_ISOLATED_ENGINEERING_REPLAY_COMPLETE",
        "config_sha256": worker.REPLAY_CONFIG_SHA,
        "gpu_uuid": worker.target.GPU2,
        "passed": True,
        "reference_answers_read": False,
        "new_confirmation_cohort_consumed": False,
        "results": {
            a: {"n": 5, "exact_matches": 5, "frozen_weights_unchanged": True}
            for a in ["native", "native_lora"]
        },
    }


def test_true_reference_free_frozen_replay_pass_required():
    worker.replay_pass(report())
    for key, value in [
        ("passed", False),
        ("reference_answers_read", True),
        ("new_confirmation_cohort_consumed", True),
        ("config_sha256", "other"),
        ("gpu_uuid", "other"),
    ]:
        r = report()
        r[key] = value
        with pytest.raises(PermissionError):
            worker.replay_pass(r)
    r = report()
    r["results"]["native_lora"]["exact_matches"] = 4
    with pytest.raises(PermissionError):
        worker.replay_pass(r)


def test_snapshot_is_launched_only_after_confirmation_success(monkeypatch):
    import sys
    from pathlib import Path

    monkeypatch.setattr(worker, "register", lambda: (Path("/registered/config.json"), "sha"))
    monkeypatch.setattr(sys, "argv", ["register"])
    commands = []
    monkeypatch.setattr(worker.subprocess, "run", lambda command, **kw: commands.append(command))
    worker.main()
    assert len(commands) == 2
    assert "scripts.resume_native_dense_gpu2_confirmation" in commands[0]
    assert "scripts.assemble_agrimoe_paper_evidence" in commands[1]

    def fail(command, **kw):
        raise worker.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(worker.subprocess, "run", fail)
    with pytest.raises(worker.subprocess.CalledProcessError):
        worker.main()
