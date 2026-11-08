import copy
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import run_agrimoe_lora_migration_v1 as migration
from scripts import train_agrimoe_lora_scale_v1 as worker


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.25]))
        self.unused = torch.nn.Parameter(torch.tensor([0.5]))
        self.register_buffer("frozen", torch.tensor([3.0]))


class Observed:
    def begin(self, *args):
        pass

    def end(self):
        pass


def setup_tiny(monkeypatch):
    monkeypatch.setattr(worker, "entity_record", lambda sample: None)
    monkeypatch.setattr(worker, "visual_sha", lambda sample: "a" * 64)
    monkeypatch.setattr(worker.strict, "require_strict_snapshot", lambda snapshot: None)
    monkeypatch.setattr(worker.training, "progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        worker,
        "training_batch",
        lambda samples, collator: SimpleNamespace(
            stage2=SimpleNamespace(
                visual_tokens=torch.stack([s.stage2.visual_tokens for s in samples])
            ),
            to=lambda device: None,
        ),
    )

    def batch(samples, collator):
        b = SimpleNamespace(
            stage2=SimpleNamespace(
                visual_tokens=torch.stack([s.stage2.visual_tokens for s in samples])
            )
        )
        b.to = lambda device: b
        return b

    monkeypatch.setattr(worker, "training_batch", batch)

    def loss(model, batch, answers, auxiliary):
        target = random.random() + float(np.random.random()) + float(torch.rand(()))
        value = (model.weight - target).square().sum() + 0.01
        return value, {
            "answer_token_ids": [[1, 2]],
            "ce": float(value.detach()),
            "auxiliary": 0.0,
            "total": float(value.detach()),
        }

    monkeypatch.setattr(worker.training, "_ce_loss", loss)


def run_tiny(out, model, batches, parent, resume=None):
    samples = [
        SimpleNamespace(
            stage2=SimpleNamespace(visual_tokens=torch.ones(1), sample_id="train0"),
            answer="private",
        )
    ]
    return worker.train(
        model,
        ["weight", "unused"],
        samples,
        batches,
        Observed(),
        "control",
        {"tables": {}, "spec": {"classes": {}}},
        out,
        parent,
        None,
        device="cpu",
        bindings={"test": True},
        resume=resume,
    )


def seed():
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)


@pytest.fixture
def saved_run(tmp_path, monkeypatch):
    setup_tiny(monkeypatch)
    full = tmp_path / "full"
    full.mkdir()
    model = Tiny()
    parent = {n: v.detach().clone() for n, v in model.state_dict().items()}
    batches = [[0, 0] for _ in range(259)]
    seed()
    states = run_tiny(full, model, batches, parent)
    cp = full / "checkpoints/update000256.pt"
    saved = torch.load(cp, map_location="cpu", weights_only=False)
    resumed = tmp_path / "resumed"
    resumed.mkdir()
    for name, count, field in [
        ("reports.jsonl", 256, "reports_sha256"),
        ("target_receipts.jsonl", 512, "target_receipts_sha256"),
    ]:
        migration.prefix_copy(full / name, resumed / name, count, saved[field])
    return full, resumed, model, parent, batches, states, saved


def test_checkpoint_resume_is_bitwise_equal_to_uninterrupted_training(saved_run):
    full, resumed, model, parent, batches, states, saved = saved_run
    # Deliberately consume every RNG and initialize a fresh model/AdamW.
    random.random()
    np.random.random(17)
    torch.rand(21)
    other = Tiny()
    actual = run_tiny(resumed, other, batches, parent, resume=saved)
    assert evidence.exact_tree(model.state_dict(), other.state_dict())
    assert evidence.exact_tree(states, actual)
    assert (full / "reports.jsonl").read_bytes() == (resumed / "reports.jsonl").read_bytes()
    assert (full / "target_receipts.jsonl").read_bytes() == (
        resumed / "target_receipts.jsonl"
    ).read_bytes()
    result = worker.d.read(resumed / "resume_state.json")
    assert result["completed_updates"] == 256
    assert result["data_position"] == 512
    assert result["optimizer_parameter_steps"] == {"weight": 256, "unused": 0}
    assert result["model_exact"] and result["optimizer_exact"] and result["rng_exact"]


@pytest.mark.parametrize(
    "drift",
    [
        "step",
        "position",
        "bindings",
        "prefix",
        "order",
        "frozen",
        "dtype",
        "nonfinite",
        "optimizer",
    ],
)
def test_resume_rejects_corrupt_or_unbound_state(saved_run, drift):
    _, out, _, parent, batches, _, saved = saved_run
    saved = copy.deepcopy(saved)
    if drift == "step":
        saved["completed_updates"] = 255
    elif drift == "position":
        saved["data_position"] -= 1
    elif drift == "bindings":
        saved["bindings"] = {"test": False}
    elif drift == "prefix":
        with (out / "reports.jsonl").open("a") as f:
            f.write("{}\n")
    elif drift == "order":
        file = out / "reports.jsonl"
        rows = file.read_text().splitlines()
        rows[0], rows[1] = rows[1], rows[0]
        file.write_text("\n".join(rows) + "\n")
        saved["reports_sha256"] = worker.d.digest(file)
    elif drift == "frozen":
        saved["trainable_model"]["frozen"].add_(1)
    elif drift == "dtype":
        saved["trainable_model"]["weight"] = saved["trainable_model"]["weight"].double()
    elif drift == "nonfinite":
        saved["trainable_model"]["weight"].fill_(float("nan"))
    else:
        saved["optimizer_states"]["weight"]["exp_avg"] = (
            saved["optimizer_states"]["weight"]["exp_avg"].clone() + 1
        )
    with pytest.raises(ValueError):
        run_tiny(out, Tiny(), batches, parent, resume=saved)


def test_prefix_copy_rejects_truncation_and_wrong_hash(tmp_path):
    src = tmp_path / "src"
    src.write_bytes(b"{}\n{}")
    with pytest.raises(ValueError, match="complete prefix"):
        migration.prefix_copy(src, tmp_path / "dst", 2, "a" * 64)
    with pytest.raises(ValueError, match="prefix differs"):
        migration.prefix_copy(src, tmp_path / "dst2", 1, "a" * 64)


def test_process_identity_rejects_pid_reuse_and_exited_child():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        identity = migration.process_identity(child.pid)
        assert migration.alive(identity)
        stale = {**identity, "start_ticks": identity["start_ticks"] + 1}
        assert not migration.alive(stale)
        with pytest.raises(ValueError):
            migration.send(stale, signal.SIGTERM)
        assert child.poll() is None
    finally:
        child.terminate()
        child.wait()
    assert not migration.alive(identity)


@pytest.fixture
def registered(tmp_path, monkeypatch):
    source, root = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    config = tmp_path / "config.json"
    config.write_text("{}")
    (source / "registration.json").write_bytes(config.read_bytes())
    live = {"controller_pid": 101, "workers": {"control": {"pid": 102}, "candidate": {"pid": 103}}}
    evidence.durable_json(source / "live_processes.json", live)
    evidence.durable_json(source / "provenance.json", {})
    m = {
        "schema": migration.SCHEMA,
        "approved_by_user": True,
        "execution_enabled": True,
        "authorization_reference": "explicit test authorization",
        "original_config_sha256": worker.d.digest(config),
        "gpu_uuids": migration.GPUS,
        "automatic_retries": 0,
        "maximum_tail_exposures_per_arm": 32,
        "maximum_tail_updates_per_arm": 1,
        "maximum_wait_seconds": 10800,
        "source_root": str(source),
        "source_live_processes": live,
        "source_provenance_sha256": worker.d.digest(source / "provenance.json"),
        "source_tree_sha256": "a" * 64,
        "checkpoint_updates": {"control": 768, "candidate": 1536},
        "processes": {
            "controller": {"pid": 101},
            "control": {"pid": 102},
            "candidate": {"pid": 103},
        },
    }
    c = {"schema": "agrimoe.lora_balance_run.v2", "source_tree_sha256": "a" * 64}
    monkeypatch.setattr(worker, "validate", lambda c, ready: root)
    return m, c, config, root, source


@pytest.mark.parametrize(
    "field", ["gpu", "auth", "retry", "exposure", "update", "wait", "target", "source", "process"]
)
def test_migration_refuses_registration_drift(registered, field):
    m, c, config, root, source = registered
    assert migration.validate(m, c, config) == (root, source)
    if field == "gpu":
        m["gpu_uuids"] = {"control": "other", "candidate": "other2"}
    elif field == "auth":
        m["approved_by_user"] = False
    elif field == "retry":
        m["automatic_retries"] = 1
    elif field == "exposure":
        m["maximum_tail_exposures_per_arm"] += 1
    elif field == "update":
        m["maximum_tail_updates_per_arm"] += 1
    elif field == "wait":
        m["maximum_wait_seconds"] += 1
    elif field == "target":
        m["checkpoint_updates"]["control"] += 1
    elif field == "source":
        m["source_tree_sha256"] = "b" * 64
    else:
        m["processes"]["control"]["pid"] += 1
    with pytest.raises(ValueError):
        migration.validate(m, c, config)


def test_boundary_wait_interrupts_only_after_checkpoint_and_releases_supervisor(
    tmp_path, monkeypatch
):
    source, root = tmp_path / "source", tmp_path / "root"
    source.mkdir()
    root.mkdir()
    children = []
    try:
        controller = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        children.append(controller)
        processes = {"controller": migration.process_identity(controller.pid)}
        for arm in ["control", "candidate"]:
            out = source / arm / "checkpoints"
            out.mkdir(parents=True)
            code = """import json,signal,time,sys
from pathlib import Path
out=Path(sys.argv[1]); time.sleep(.2)
(out/'update000256.pt.sha256.json').write_text(json.dumps({'completed_updates':256,'data_position':8192}))
try:
 time.sleep(30)
except KeyboardInterrupt:
 (out/'interrupted').write_text('after checkpoint')
"""
            child = subprocess.Popen(
                [sys.executable, "-c", code, str(out)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            children.append(child)
            processes[arm] = migration.process_identity(child.pid)
        m = {
            "processes": processes,
            "maximum_wait_seconds": 5,
            "source_live_processes": {"started_unix": time.time()},
            "checkpoint_updates": {"control": 256, "candidate": 256},
        }
        monkeypatch.setattr(migration, "check_targets", lambda c: None)
        migration.interrupt_at_boundaries(m, {"budget": {"controller_seconds": 10}}, source, root)
        for arm in ["control", "candidate"]:
            assert (source / arm / "checkpoints/interrupted").read_text() == "after checkpoint"
        assert not migration.alive(processes["controller"])
    finally:
        for child in children:
            if child.poll() is None:
                os.kill(child.pid, signal.SIGCONT)
                child.terminate()
            child.wait()


def test_no_checkpoint_timeout_resumes_original_supervisor(tmp_path, monkeypatch):
    source, root = tmp_path / "source", tmp_path / "root"
    source.mkdir()
    root.mkdir()
    children = [
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) for _ in range(3)
    ]
    identities = dict(
        zip(
            ["controller", "control", "candidate"],
            [migration.process_identity(p.pid) for p in children],
        )
    )
    m = {
        "processes": identities,
        "maximum_wait_seconds": 0.05,
        "source_live_processes": {"started_unix": time.time()},
        "checkpoint_updates": {"control": 256, "candidate": 256},
    }
    try:
        with pytest.raises(ValueError, match="deadline"):
            migration.interrupt_at_boundaries(
                m, {"budget": {"controller_seconds": 30}}, source, root
            )
        assert all(migration.alive(i) for i in identities.values())
        stat = Path(f"/proc/{children[0].pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        assert stat != "T"
    finally:
        for p in children:
            os.kill(p.pid, signal.SIGCONT)
            p.terminate()
            p.wait()


@pytest.mark.parametrize("failure", [False, True])
def test_resumed_launcher_binds_actual_gpu_and_receipts_and_stops_peer(
    tmp_path, monkeypatch, failure
):
    root = tmp_path / "out"
    root.mkdir()
    path, spec = tmp_path / "config.json", tmp_path / "migration.json"
    path.write_text("{}")
    spec.write_text("{}")
    for name in [
        "registration.json",
        "provenance.json",
        "baseline_barrier.json",
        "migration_seal.json",
    ]:
        (root / name).write_text("{}")
    for arm in ["control", "candidate"]:
        (root / arm).mkdir()
    m = {"source_live_processes": {"started_unix": time.time() - 1}}
    c = {"budget": {"seconds_per_worker": 120, "controller_seconds": 120}}
    monkeypatch.setattr(migration, "check_targets", lambda c: None)
    monkeypatch.setattr(
        migration.original, "audit", lambda c, path, migration: {"status": "audit-called"}
    )
    real_popen = subprocess.Popen
    observed = []

    def popen(cmd, **kwargs):
        arm = cmd[-1]
        code = """import json,os,sys,time
from pathlib import Path
out=Path(os.environ['AGRIMOE_MIGRATION_WORKER'])
os.fstat(int(os.environ['AGRIMOE_MIGRATION_LEASE']))
(out/'actual_env.json').write_text(json.dumps({'gpu':os.environ['CUDA_VISIBLE_DEVICES'],'cublas':os.environ['CUBLAS_WORKSPACE_CONFIG']}))
if sys.argv[1]=='fail': sys.exit(7)
if sys.argv[1]=='wait': time.sleep(60)
(out/'measurement_seal.json').write_text('{}')
"""
        mode = ("fail" if arm == "control" else "wait") if failure else "success"
        proc = real_popen([sys.executable, "-c", code, mode], **kwargs)
        observed.append(proc)
        ready = Path(kwargs["env"]["AGRIMOE_MIGRATION_WORKER"]) / "actual_env.json"
        deadline = time.time() + 5
        while not ready.exists() and proc.poll() is None and time.time() < deadline:
            time.sleep(0.01)
        assert ready.exists()
        return proc

    monkeypatch.setattr(migration.subprocess, "Popen", popen)
    with (root / "launcher.lock").open("x") as lease:
        if failure:
            with pytest.raises(ValueError, match="failed"):
                migration.launch_remaining(m, c, path, spec, root, lease)
        else:
            assert migration.launch_remaining(m, c, path, spec, root, lease) == {
                "status": "audit-called"
            }
    assert all(p.poll() is not None for p in observed)
    for arm in ["control", "candidate"]:
        actual = worker.d.read(root / arm / "actual_env.json")
        assert actual == {"gpu": migration.GPUS[arm], "cublas": ":4096:8"}
        receipt = worker.d.read(root / arm / "completion_receipt.json")
        assert receipt["gpu_uuid"] == migration.GPUS[arm]
        assert receipt["launcher_succeeded"] is (not failure)
        assert receipt["elapsed_seconds"] < 120
    assert (root / "measurement_seal.json").exists() is (not failure)


@pytest.fixture
def handoff(registered, monkeypatch):
    m, c, path, root, source = registered
    m["checkpoint_updates"] = {"control": 256, "candidate": 256}
    m["migration_source_tree_sha256"] = "b" * 64
    root.mkdir()
    spec = root / "migration_registration.json"
    evidence.durable_json(spec, m)
    for arm in ["control", "candidate"]:
        old = source / arm
        (old / "checkpoints").mkdir(parents=True)
        reports = [{"step": i + 1} for i in range(256)]
        targets = [{"position": i} for i in range(8192)]
        for name, rows in [("reports.jsonl", reports), ("target_receipts.jsonl", targets)]:
            (old / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        saved = {
            "completed_updates": 256,
            "data_position": 8192,
            "bindings": {
                "config_sha256": worker.d.digest(path),
                "source_tree_sha256": c["source_tree_sha256"],
            },
            "reports_sha256": worker.d.digest(old / "reports.jsonl"),
            "target_receipts_sha256": worker.d.digest(old / "target_receipts.jsonl"),
        }
        cp = old / "checkpoints/update000256.pt"
        torch.save(saved, cp)
        evidence.durable_json(
            Path(str(cp) + ".sha256.json"),
            {"sha256": worker.d.digest(cp), "completed_updates": 256, "data_position": 8192},
        )
        trace = [{"kind": "gen", "position": i, "arm": "baseline"} for i in range(2283)]
        trace += [{"kind": "train", "position": i, "arm": arm} for i in range(8193)]
        evidence.durable_json(
            old / "partial_request_trace.json",
            {
                "error_type": "KeyboardInterrupt",
                "completed_requests": trace,
                "active_request": None,
            },
        )
        for name in [*migration.original.BASELINE_FILES, "baseline_seal.json", "initial_bank.pt"]:
            (old / name).write_text("{}")
    (source / "baseline_barrier.json").write_text("{}")
    migration.make_handoff(m, c, path, source, root)
    evidence.durable_json(
        root / "provenance.json",
        {
            "migration_source_tree_sha256": m["migration_source_tree_sha256"],
            "migration_config_sha256": worker.d.digest(spec),
        },
    )
    monkeypatch.setattr(migration, "tree_digest", lambda: "b" * 64)
    monkeypatch.setattr(migration.strict, "require_strict_snapshot", lambda snapshot: None)
    for arm in ["control", "candidate"]:
        out = root / arm
        evidence.durable_json(
            out / "request_trace.json", worker.d.read(out / "resume_request_prefix.json")
        )
        evidence.durable_json(
            out / "resume_state.json",
            {
                "model_exact": True,
                "optimizer_exact": True,
                "rng_exact": True,
                "completed_updates": 256,
                "data_position": 8192,
                "execution": {},
            },
        )
    return m, c, path, root, source, spec


def test_handoff_preserves_original_prefix_and_audits_linkage(handoff):
    m, c, path, root, source, spec = handoff
    assert migration.verify_migration(root, c, path, spec) == migration.GPUS
    for arm in ["control", "candidate"]:
        h = worker.d.read(root / arm / "migration_handoff.json")
        assert h["additional_exposure_upper_bound"] == 1
        assert h["discarded_optimizer_updates"] == 0
        assert (source / arm / "partial_request_trace.json").is_file()
        assert len(worker.d.read(root / arm / "resume_request_prefix.json")) == 2283 + 8192


@pytest.mark.parametrize(
    "field", ["source", "prefix", "trace", "model", "optimizer", "rng", "seal"]
)
def test_migration_audit_refuses_tampered_evidence(handoff, field):
    m, c, path, root, source, spec = handoff
    if field == "source":
        (source / "control/reports.jsonl").write_text("{}\n")
    elif field == "prefix":
        p = root / "control/reports.jsonl"
        p.write_bytes(p.read_bytes().replace(b"1", b"9", 1))
    elif field == "trace":
        (root / "control/request_trace.json").write_text("[]")
    elif field == "seal":
        (root / "control/migration_handoff.json").write_text("{}")
    else:
        p = root / "control/resume_state.json"
        state = worker.d.read(p)
        state[field + "_exact"] = False
        p.write_text(json.dumps(state))
    with pytest.raises(ValueError):
        migration.verify_migration(root, c, path, spec)
