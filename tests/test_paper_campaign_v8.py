import copy
import json
from pathlib import Path

import pytest

from scripts import agrimoe_paper_campaign_v8 as v8


@pytest.fixture
def config():
    return json.loads((v8.shared.ROOT / "configs/development" / (v8.TRIAL + ".json")).read_text())


def test_registration_has_48_completed_jobs_and_no_live_dependency(config):
    v8.validate(config, True)
    assert len(config["resume_inheritance"]["jobs"]) == 48
    assert "live_handoff" not in config
    assert config["budget"]["max_concurrent_jobs"] == 5
    assert config["budget"]["automatic_retries"] == 0
    assert v8.prior_worker_seconds() + config["budget"]["total_gpu_seconds"] <= 1440000


@pytest.mark.parametrize("change", ["budget", "ledger", "origin", "file", "failed_job", "live"])
def test_registration_rejects_drift(config, change):
    c = copy.deepcopy(config)
    if change == "budget":
        c["budget"]["total_gpu_seconds"] += 1
    elif change == "ledger":
        c["recovery_accounting"]["prior_worker_seconds_upper_bound"] -= 1
    elif change == "origin":
        c["resume_inheritance"]["jobs"]["test_26"]["origin"] = str(v8.V7)
    elif change == "file":
        c["resume_inheritance"]["jobs"]["test_26"]["files"]["interrupted_receipt.json"] = "f" * 64
    elif change == "failed_job":
        c["resume_inheritance"]["jobs"]["test_36"] = c["resume_inheritance"]["jobs"]["test_35"]
    else:
        c["live_handoff"] = {"controller": {"pid": 1}}
    with pytest.raises((ValueError, FileNotFoundError)):
        v8.validate(c, True)


@pytest.mark.parametrize("job_id", ["test_26", "test_27", "test_29", "efficiency"])
def test_original_exit0_receipt_preserved_and_bound(config, tmp_path, monkeypatch, job_id):
    path = tmp_path / "registration.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(v8.shared, "audit_job", lambda *args: {"status": "JOB_EVIDENCE_AUDIT_PASS"})
    # For an already audited job the independent audit must match its source.
    if job_id == "efficiency":
        source = Path(config["resume_inheritance"]["jobs"][job_id]["origin"]) / job_id
        monkeypatch.setattr(
            v8.shared, "audit_job", lambda *args: json.loads((source / "audit.json").read_text())
        )
    receipt = v8.inherit_job(config, path, tmp_path, {"id": job_id})
    out = tmp_path / job_id
    v8.verify_inherited_job(config, path, out, job_id)
    assert receipt["exit_code"] == 0
    if job_id in v8.HANDOFF_JOBS:
        source = Path(config["resume_inheritance"]["jobs"][job_id]["origin"]) / job_id
        assert (out / "interrupted_receipt.json").read_bytes() == (
            source / "interrupted_receipt.json"
        ).read_bytes()
        assert receipt["kind"] == "DERIVED_FROM_ORIGINAL_EXIT0_RECEIPT"
    else:
        assert (out / "flops_profile.json").exists()
    (out / "receipt.json").write_text(json.dumps({**receipt, "exit_code": 1}))
    with pytest.raises(ValueError):
        v8.verify_inherited_job(config, path, out, job_id)


def test_single_controller_inherits_then_launches_only_remaining_jobs(
    config, tmp_path, monkeypatch
):
    import sys

    from scripts import aggregate_agrimoe_paper_campaign_v1 as aggregate
    from scripts import agrimoe_paper_campaign_v3 as controller
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resource

    c = copy.deepcopy(config)
    c["resume_inheritance"]["jobs"] = {"test_26": c["resume_inheritance"]["jobs"]["test_26"]}
    # The source receipt exceeds this bound. It must not be charged twice.
    c["budget"]["total_gpu_seconds"] = 5
    c["budget"]["seconds_per_job"] = 5
    root = tmp_path / "run"
    path = tmp_path / "registration.json"
    path.write_text(json.dumps(c))
    jobs = [{"id": "test_26"}, {"id": "test_36"}]
    monkeypatch.setattr(controller, "validate", lambda *args: root)
    monkeypatch.setattr(controller, "preflight", lambda *args: {"fixture": True})
    monkeypatch.setattr(v8.shared, "prepared", lambda *args: (tmp_path, jobs))
    monkeypatch.setattr(v8.shared, "audit_job", lambda *args: {"status": "JOB_EVIDENCE_AUDIT_PASS"})
    monkeypatch.setattr(aggregate, "aggregate", lambda *args: None)
    monkeypatch.setattr(resource, "check_gpu_resource", lambda *args: None)
    real_sleep = controller.time.sleep
    monkeypatch.setattr(controller.time, "sleep", lambda _: real_sleep(0.01))
    launched = []

    def command(path, job, gpu):
        launched.append(job["id"])
        return [
            sys.executable,
            "-c",
            "import json,hashlib,sys; from pathlib import Path; p=Path(sys.argv[1]); "
            "(p/'marker').write_text('ok'); (p/'measurement_seal.json').write_text("
            "json.dumps({'marker':hashlib.sha256(b'ok').hexdigest()}))",
            str(root / job["id"]),
        ]

    monkeypatch.setattr(v8.shared, "worker_command", command)
    controller.run(c, path)
    assert launched == ["test_36"]
    assert (
        json.loads((root / "progress.json").read_text())["status"]
        == "COMPLETE_CPU_EVIDENCE_AUDIT_PASS"
    )
    assert "test_26/inheritance.json" in json.loads((root / "measurement_seal.json").read_text())


def test_nonzero_original_handoff_exit_is_rejected(config, monkeypatch):
    original_read = v8.shared.d.read
    target = v8.V6 / "test_26/interrupted_receipt.json"

    def read(path):
        value = original_read(path)
        return {**value, "exit_code": 7} if Path(path) == target else value

    monkeypatch.setattr(v8.shared.d, "read", read)
    with pytest.raises(ValueError, match="successful worker exits"):
        v8.validate(config, True)
