import copy

from scripts.queue_w35_lr_control_gpu2_v2 import readiness


def config():
    return {"allowed_cotenant": {"pid": 12, "start_ticks": 123,
                                "script": "scripts/external.py", "job": "known"},
            "minimum_free_mib_at_launch": 32000}


def known():
    return {"pid": 12, "start_ticks": "123",
            "argv": ["python", "scripts/external.py", "--job", "known"]}


def test_empty_gpu_or_exact_allowed_cotenant_can_start():
    assert readiness(config(), 32000, [])["ready"]
    assert readiness(config(), 32000, [known()])["ready"]


def test_low_memory_or_any_unknown_process_waits():
    assert not readiness(config(), 31999, [known()])["ready"]
    for key, value in [("pid", 13), ("start_ticks", "124"), ("argv", ["other.py"])]:
        row = copy.deepcopy(known())
        row[key] = value
        assert not readiness(config(), 40000, [row])["ready"]
    assert not readiness(config(), 40000, [known(), {"pid": 14, "start_ticks": None,
                                                   "argv": []}])["ready"]


def test_job_value_must_follow_flag_not_merely_appear():
    row = known()
    row["argv"] = ["python", "scripts/external.py", "--job", "wrong", "known"]
    assert not readiness(config(), 40000, [row])["ready"]
