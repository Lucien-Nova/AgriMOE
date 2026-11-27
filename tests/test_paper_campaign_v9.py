import json
import os
import sys
import time
from collections import Counter

import pytest

from scripts import agrimoe_paper_campaign_v9 as v9

GPU = v9.shared.GPU_UUIDS[1]


def info(*pids, uuid=GPU, free=40 * 1024**3):
    return {"uuid": uuid, "free_bytes": free, "compute_apps": [str(p) for p in pids]}


def record(pid=101, gpu=GPU, ticks=1):
    return {"pid": pid, "gpu_uuid": gpu, "start_ticks": ticks}


def test_two_registered_peers_allowed():
    records = {"one": record(101), "two": record(202)}
    assert (
        len(v9.check_info(GPU, info(101, 202), records, self_pid=202, process_check=lambda _: True))
        == 2
    )


def test_foreign_pid_blocks_even_with_free_memory():
    with pytest.raises(RuntimeError, match="compute applications"):
        v9.check_info(GPU, info(101, 999), {"one": record()}, process_check=lambda _: True)


def test_pid_reuse_not_exempted():
    with pytest.raises(RuntimeError, match="compute applications"):
        v9.check_info(GPU, info(101), {"one": record()}, process_check=lambda _: False)


def test_unregistered_self_not_admitted():
    with pytest.raises(RuntimeError, match="not registered"):
        v9.check_info(GPU, info(202), {"one": record()}, self_pid=202, process_check=lambda _: True)


def test_third_slot_rejected():
    with pytest.raises(RuntimeError, match="More than two"):
        v9.check_info(
            GPU,
            info(101, 202, 303),
            {str(p): record(p) for p in [101, 202, 303]},
            process_check=lambda _: True,
        )


@pytest.mark.parametrize("observed", [info(101, free=1), info(101, uuid=v9.shared.GPU_UUIDS[2])])
def test_floor_and_uuid_checks_still_apply(observed):
    with pytest.raises(RuntimeError):
        v9.check_info(GPU, observed, {"one": record()}, process_check=lambda _: True)


def test_real_process_identity_rejects_wrong_start_time():
    assert v9.valid_process(record(os.getpid(), ticks=v9.start_ticks(os.getpid())))
    assert not v9.valid_process(record(os.getpid(), ticks=1))


def test_launch_limits_two_slots_and_five_cards(tmp_path):
    active = {j: {"gpu": GPU} for j in ["one", "two"]}
    with pytest.raises(RuntimeError, match="slot limit"):
        v9.check_launch({}, tmp_path / "unused", tmp_path, GPU, active)
    active = {str(i): {"gpu": gpu} for i, gpu in enumerate(v9.shared.GPU_UUIDS[:5])}
    with pytest.raises(RuntimeError, match="slot limit"):
        v9.check_launch({}, tmp_path / "unused", tmp_path, v9.shared.GPU_UUIDS[6], active)


def test_worker_waits_for_foreign_process_then_seals_admission(tmp_path):
    path = tmp_path / "registration.json"
    path.write_text("{}")
    root = tmp_path / "out"
    root.mkdir()
    out = root / "job"
    out.mkdir()
    own = record(os.getpid(), ticks=v9.start_ticks(os.getpid()))
    registry = {"config_sha256": v9.shared.d.digest(path), "workers": {"job": own}}
    (root / "registration.json").write_bytes(path.read_bytes())
    (root / "resource_registry.json").write_text(json.dumps(registry))
    samples = iter([info(os.getpid(), 999), info(os.getpid())])
    sleeps = []
    v9.wait_for_campaign_gpu(
        {"resource_wait_seconds": 60},
        path,
        out,
        GPU,
        query=lambda: next(samples),
        sleep=sleeps.append,
        monotonic=lambda: 0,
    )
    assert sleeps == [10]
    receipt = {"pid": os.getpid(), "gpu_uuid": GPU}
    v9.audit_admission({}, root, out, receipt)
    a = json.loads((out / "resource_admission.json").read_text())
    a["observed"]["compute_apps"].append("999")
    (out / "resource_admission.json").write_text(json.dumps(a))
    with pytest.raises(RuntimeError):
        v9.audit_admission({}, root, out, receipt)


def test_admission_timeout_does_not_ignore_foreign_worker(tmp_path):
    path = tmp_path / "registration.json"
    path.write_text("{}")
    out = tmp_path / "job"
    out.mkdir()
    (tmp_path / "resource_registry.json").write_text(
        json.dumps(
            {
                "config_sha256": v9.shared.d.digest(path),
                "workers": {"job": record(os.getpid(), ticks=v9.start_ticks(os.getpid()))},
            }
        )
    )
    ticks = iter([0, 61])
    with pytest.raises(ValueError, match="deadline"):
        v9.wait_for_campaign_gpu(
            {"resource_wait_seconds": 60},
            path,
            out,
            GPU,
            query=lambda: info(999),
            monotonic=lambda: next(ticks),
        )


def test_single_controller_fills_two_workers_on_each_of_three_clean_cards(tmp_path, monkeypatch):
    from scripts import aggregate_agrimoe_paper_campaign_v1 as aggregate
    from scripts import agrimoe_paper_campaign_v3 as controller

    root = tmp_path / "run"
    path = tmp_path / "registration.json"
    c = {
        "experiment_id": v9.TRIAL,
        "budget": {**v9.shared.BUDGET, "max_concurrent_jobs": 10, "total_gpu_seconds": 30},
        "resume_inheritance": {"jobs": {}},
    }
    path.write_text(json.dumps(c))
    jobs = [{"id": f"job{i}"} for i in range(6)]
    monkeypatch.setattr(controller, "validate", lambda *args: root)
    monkeypatch.setattr(controller, "preflight", lambda *args: {"fixture": True})
    monkeypatch.setattr(v9.shared, "prepared", lambda *args: (tmp_path, jobs))
    monkeypatch.setattr(v9.shared, "audit_job", lambda *args: {"status": "PASS"})
    monkeypatch.setattr(aggregate, "aggregate", lambda *args: None)
    allowed = v9.shared.GPU_UUIDS[:3]

    def query(gpu):
        if gpu not in allowed:
            return info(999, uuid=gpu)
        registry = json.loads((root / "resource_registry.json").read_text())
        return info(
            *[r["pid"] for r in registry["workers"].values() if r["gpu_uuid"] == gpu], uuid=gpu
        )

    monkeypatch.setattr(v9, "_nvidia_info", query)
    real_sleep = time.sleep
    seen = []

    def sleep(_):
        s = json.loads((root / "progress.json").read_text())
        counts = Counter(r["gpu_uuid"] for r in s["active"].values())
        seen.append(counts)
        real_sleep(0.02)

    monkeypatch.setattr(controller.time, "sleep", sleep)

    def command(path, job, gpu):
        return [
            sys.executable,
            "-c",
            "import sys,time,json,hashlib; from pathlib import Path; p=Path(sys.argv[1]); "
            "time.sleep(.4); (p/'marker').write_text('ok'); "
            "(p/'measurement_seal.json').write_text(json.dumps({'marker':hashlib.sha256(b'ok').hexdigest()}))",
            str(root / job["id"]),
        ]

    monkeypatch.setattr(v9.shared, "worker_command", command)
    controller.run(c, path)
    assert max(sum(s.values()) for s in seen) == 6
    assert all(max(s.values(), default=0) <= 2 for s in seen)
    assert (
        json.loads((root / "progress.json").read_text())["status"]
        == "COMPLETE_CPU_EVIDENCE_AUDIT_PASS"
    )


@pytest.mark.parametrize("job_id", ["efficiency", "test_26"])
def test_source_proof_and_receipt_survive_inheritance(tmp_path, monkeypatch, job_id):
    source = v9.SOURCE / job_id
    seal = v9.shared.d.read(source / "measurement_seal.json")
    names = set(seal) | {"receipt.json", "audit.json", "measurement_seal.json", "inheritance.json"}
    if (source / "interrupted_receipt.json").exists():
        names.add("interrupted_receipt.json")
    c = {
        "resume_inheritance": {
            "source_registration_sha256": v9.shared.d.digest(v9.SOURCE / "registration.json"),
            "jobs": {job_id: {"files": {n: v9.shared.d.digest(source / n) for n in names}}},
        }
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c))
    monkeypatch.setattr(
        v9.shared, "audit_job", lambda *args: v9.shared.d.read(source / "audit.json")
    )
    v9.inherit_job(c, path, tmp_path, {"id": job_id})
    out = tmp_path / job_id
    assert (out / "receipt.json").read_bytes() == (source / "receipt.json").read_bytes()
    assert (out / "source_inheritance.json").read_bytes() == (
        source / "inheritance.json"
    ).read_bytes()
    v9.verify_inherited_job(c, path, out, job_id)
    (out / "source_inheritance.json").write_text("{}")
    with pytest.raises(ValueError, match="drift"):
        v9.verify_inherited_job(c, path, out, job_id)
