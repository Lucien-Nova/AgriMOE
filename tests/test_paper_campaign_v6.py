import copy
import json
import os

import pytest

from scripts import agrimoe_paper_campaign_v6 as v6


@pytest.fixture
def config():
    return json.loads((v6.shared.ROOT / "configs/development" / (v6.TRIAL + ".json")).read_text())


def info(*pids, free=None, uuid=None):
    return {
        "uuid": uuid or v6.shared.GPU_UUIDS[0],
        "free_bytes": free if free is not None else 48 * 1024**3,
        "compute_apps": list(pids),
    }


def test_resource_race_waits_without_model_retry(tmp_path):
    samples = iter([info("123"), info("123"), info()])
    sleeps = []
    v6.wait_for_clean_gpu(
        v6.shared.GPU_UUIDS[0],
        tmp_path,
        60,
        query=lambda: next(samples),
        sleep=sleeps.append,
        monotonic=lambda: 0,
    )
    assert sleeps == [10, 10]
    assert (
        json.loads((tmp_path / "resource_wait.json").read_text())["status"] == "CLEAN_GPU_ADMITTED"
    )


def test_only_own_pid_is_exempt(tmp_path):
    samples = iter([info(str(os.getpid()), "123"), info(str(os.getpid()))])
    sleeps = []
    v6.wait_for_clean_gpu(
        v6.shared.GPU_UUIDS[0],
        tmp_path,
        60,
        query=lambda: next(samples),
        sleep=sleeps.append,
        monotonic=lambda: 0,
    )
    assert sleeps == [10]


def test_low_free_memory_still_blocks_own_pid(tmp_path):
    samples = iter([info(str(os.getpid()), free=1024), info()])
    sleeps = []
    v6.wait_for_clean_gpu(
        v6.shared.GPU_UUIDS[0],
        tmp_path,
        60,
        query=lambda: next(samples),
        sleep=sleeps.append,
        monotonic=lambda: 0,
    )
    assert sleeps == [10]


def test_busy_card_deadline_does_not_admit(tmp_path):
    ticks = iter([0, 61])
    with pytest.raises(ValueError, match="deadline"):
        v6.wait_for_clean_gpu(
            v6.shared.GPU_UUIDS[0],
            tmp_path,
            60,
            query=lambda: info("123"),
            monotonic=lambda: next(ticks),
        )


def test_wrong_uuid_cannot_be_admitted(tmp_path):
    ticks = iter([0, 61])
    with pytest.raises(ValueError, match="deadline"):
        v6.wait_for_clean_gpu(
            v6.shared.GPU_UUIDS[0],
            tmp_path,
            60,
            query=lambda: info(uuid=v6.shared.GPU_UUIDS[1]),
            monotonic=lambda: next(ticks),
        )


def test_real_registration_and_remaining_budget(config):
    v6.validate(config, True)
    assert len(config["resume_inheritance"]["jobs"]) == 37
    assert config["budget"]["total_gpu_seconds"] + v6.prior_worker_seconds() <= 1440000
    assert config["budget"]["automatic_retries"] == 0
    assert "test_28" not in config["resume_inheritance"]["jobs"]


@pytest.mark.parametrize("field", ["budget", "origin", "failed", "hash"])
def test_registration_rejects_drift(config, field):
    c = copy.deepcopy(config)
    if field == "budget":
        c["budget"]["total_gpu_seconds"] += 1
    elif field == "origin":
        c["resume_inheritance"]["jobs"]["test_24"]["origin"] = str(v6.SOURCE.parent / "invalid")
    elif field == "failed":
        c["resume_inheritance"]["jobs"]["test_28"] = c["resume_inheritance"]["jobs"]["test_25"]
    else:
        c["resume_inheritance"]["jobs"]["test_24"]["files"]["receipt.json"] = "f" * 64
    with pytest.raises((ValueError, FileNotFoundError)):
        v6.validate(c, True)


def test_efficiency_inheritance_keeps_flops_and_original_receipt(config, tmp_path, monkeypatch):
    path = tmp_path / "registration.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(
        v6.shared,
        "audit_job",
        lambda c, root, job, receipt: v6.shared.d.read(v6.source_job(c, job["id"]) / "audit.json"),
    )
    v6.inherit_job(config, path, tmp_path, {"id": "efficiency"})
    out = tmp_path / "efficiency"
    assert (out / "flops_profile.json").is_file()
    assert (out / "receipt.json").read_bytes() == (
        v6.source_job(config, "efficiency") / "receipt.json"
    ).read_bytes()
    v6.verify_inherited_job(config, path, out, "efficiency")
    (out / "flops_profile.json").write_text("{}")
    with pytest.raises(ValueError, match="drift"):
        v6.verify_inherited_job(config, path, out, "efficiency")


def test_controller_inherits_original_receipt_and_completes_new_job(config, tmp_path, monkeypatch):
    import sys

    from scripts import aggregate_agrimoe_paper_campaign_v1 as aggregate
    from scripts import agrimoe_paper_campaign_v3 as controller
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resource

    c = copy.deepcopy(config)
    c["resume_inheritance"]["jobs"] = {"efficiency": c["resume_inheritance"]["jobs"]["efficiency"]}
    c["budget"]["total_gpu_seconds"] = 5
    c["budget"]["seconds_per_job"] = 5
    path = tmp_path / "registration.json"
    path.write_text(json.dumps(c))
    root = tmp_path / "run"
    jobs = [
        {"id": j, "partition": "dev", "indices": [0], "condition": "correct"}
        for j in ["efficiency", "test_26"]
    ]
    monkeypatch.setattr(controller, "validate", lambda *args: root)
    monkeypatch.setattr(controller, "preflight", lambda *args: {"fixture": True})
    monkeypatch.setattr(v6.shared, "prepared", lambda c: (tmp_path, jobs))

    def audit(c, root, job, receipt):
        if job["id"] == "efficiency":
            return v6.shared.d.read(v6.source_job(c, "efficiency") / "audit.json")
        return {"status": "JOB_EVIDENCE_AUDIT_PASS"}

    monkeypatch.setattr(v6.shared, "audit_job", audit)
    monkeypatch.setattr(resource, "check_gpu_resource", lambda *args, **kwargs: None)
    monkeypatch.setattr(aggregate, "aggregate", lambda *args: None)
    real_sleep = controller.time.sleep
    monkeypatch.setattr(controller.time, "sleep", lambda _: real_sleep(0.01))

    def command(path, job, uuid):
        return [
            sys.executable,
            "-c",
            "from pathlib import Path; import hashlib,json,sys; p=Path(sys.argv[1]); "
            "(p/'marker').write_text('ok'); (p/'measurement_seal.json').write_text("
            "json.dumps({'marker':hashlib.sha256(b'ok').hexdigest()}))",
            str(root / job["id"]),
        ]

    monkeypatch.setattr(v6.shared, "worker_command", command)
    controller.run(c, path)
    status = json.loads((root / "progress.json").read_text())
    assert status["status"] == "COMPLETE_CPU_EVIDENCE_AUDIT_PASS"
    assert (root / "efficiency/flops_profile.json").is_file()
    assert "efficiency/inheritance.json" in json.loads((root / "measurement_seal.json").read_text())
    assert json.loads((root / "efficiency/receipt.json").read_text())["elapsed_seconds"] > 5
