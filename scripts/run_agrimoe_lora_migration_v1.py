"""One explicit, bounded two-arm checkpoint migration; no automatic retries."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

from agrimoe.data.stage4_cache import atomic_write_json
from scripts import agrimoe_lora_scale_data_v1 as data
from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts import run_agrimoe_lora_scale_v1 as original
from scripts import train_agrimoe_content_replay_sft_v3 as strict
from scripts import train_agrimoe_lora_scale_v1 as worker
from scripts.agrimoe_arm_integrity_v1 import assert_arm_integrity, capture_arm_integrity
from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint, tree_digest
from scripts.train_agrimoe_mean_residual_v1 import Requests

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "agrimoe.lora_checkpoint_migration.v1"
GPUS = {
    "control": "GPU-cda6fe81-63da-c256-362d-226bd355b6e1",
    "candidate": "GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25",
}


def process_identity(pid):
    stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return {
        "pid": pid,
        "start_ticks": int(stat[19]),
        "command_sha256": hashlib.sha256(Path(f"/proc/{pid}/cmdline").read_bytes()).hexdigest(),
    }


def alive(identity):
    try:
        return (
            process_identity(identity["pid"]) == identity
            and Path(f"/proc/{identity['pid']}/stat").read_text().rsplit(")", 1)[1].split()[0]
            != "Z"
        )
    except FileNotFoundError:
        return False


def send(identity, sig):
    d.require(alive(identity), "Owned process identity changed/exited")
    os.kill(identity["pid"], sig)


def validate(m, c, path):
    d.require(
        m["schema"] == SCHEMA
        and m["approved_by_user"] is True
        and m["execution_enabled"] is True
        and bool(m["authorization_reference"]),
        "Explicit migration authorization required",
    )
    d.require(
        c["schema"] == "agrimoe.lora_balance_run.v2"
        and m["original_config_sha256"] == d.digest(path)
        and m["gpu_uuids"] == GPUS
        and m["automatic_retries"] == 0
        and m["maximum_tail_exposures_per_arm"] == 32
        and m["maximum_tail_updates_per_arm"] == 1
        and m["maximum_wait_seconds"] == 10800,
        "Fixed migration science/resources/overhead bounds",
    )
    root = worker.validate(c, True)
    source = Path(m["source_root"])
    d.require(
        root.resolve() != source.resolve()
        and source.is_dir()
        and d.digest(source / "registration.json") == d.digest(path)
        and d.read(source / "live_processes.json") == m["source_live_processes"]
        and d.digest(source / "provenance.json") == m["source_provenance_sha256"]
        and m["source_tree_sha256"] == c["source_tree_sha256"],
        "Distinct source/destination and original provenance required",
    )
    for arm in data.ARMS:
        step = m["checkpoint_updates"][arm]
        d.require(
            type(step) is int and 0 < step < data.UPDATES and step % 256 == 0,
            "Periodic unfinished checkpoint required",
        )
        d.require(
            m["processes"][arm]["pid"] == m["source_live_processes"]["workers"][arm]["pid"],
            "Registered source worker identity",
        )
    d.require(
        m["processes"]["controller"]["pid"] == m["source_live_processes"]["controller_pid"],
        "Registered source controller identity",
    )
    return root, source


def check_targets(c):
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    for uuid in GPUS.values():
        check_gpu_resource(
            {
                "gpu_uuid": uuid,
                "min_free_bytes": c["resource"]["minimum_free_bytes"],
                "require_no_compute_apps": True,
            }
        )


def prefix_copy(source, target, count, digest):
    with source.open("rb") as src, target.open("xb") as dst:
        for _ in range(count):
            line = src.readline()
            d.require(line.endswith(b"\n"), "Missing complete prefix line")
            json.loads(line)
            dst.write(line)
        dst.flush()
        os.fsync(dst.fileno())
    d.require(d.digest(target) == digest, "Checkpoint prefix differs")


def read_lines(path):
    rows = []
    with path.open() as stream:
        for line in stream:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                d.require(not stream.read(), "Malformed non-tail JSONL")
    return rows


def interrupt_at_boundaries(m, c, source, root):
    """Pause the old supervisor, interrupt only after durable target checkpoints exist."""
    controller = m["processes"]["controller"]
    for identity in m["processes"].values():
        d.require(alive(identity), "All registered source processes must be alive")
    deadline = min(
        time.time() + m["maximum_wait_seconds"],
        m["source_live_processes"]["started_unix"] + c["budget"]["controller_seconds"],
    )
    send(controller, signal.SIGSTOP)
    evidence.durable_json(
        root / "boundary_wait_started.json",
        {"unix": time.time(), "checkpoint_updates": m["checkpoint_updates"]},
    )
    atomic_write_json(root / "supervisor_state.json", {"status": "WAITING_FOR_CHECKPOINTS"})
    interrupted = {}
    try:
        while len(interrupted) < len(data.ARMS):
            d.require(time.time() < deadline, "Migration boundary deadline")
            for arm in data.ARMS:
                identity = m["processes"][arm]
                if arm in interrupted:
                    continue
                d.require(alive(identity), "Original worker exited before boundary")
                step = m["checkpoint_updates"][arm]
                sidecar = source / arm / f"checkpoints/update{step:06d}.pt.sha256.json"
                try:
                    value = d.read(sidecar)
                except (FileNotFoundError, json.JSONDecodeError):
                    continue
                d.require(
                    value["completed_updates"] == step and value["data_position"] == step * 32,
                    "Checkpoint sidecar position differs",
                )
                progress_path = source / arm / "progress.json"
                if progress_path.exists():
                    progress = d.read(progress_path)
                    d.require(
                        progress["phase"] == "training" and progress["step"] == step,
                        "Missed the registered next checkpoint boundary",
                    )
                check_targets(c)
                send(identity, signal.SIGINT)
                interrupted[arm] = time.time()
                evidence.durable_json(
                    root / f"{arm}_interrupt.json",
                    {
                        "unix": interrupted[arm],
                        "completed_updates": step,
                        "signal": "SIGINT",
                        "process": identity,
                    },
                )
            for arm, started in interrupted.items():
                d.require(
                    not alive(m["processes"][arm]) or time.time() - started < 90,
                    "Original worker did not exit after planned interrupt",
                )
            time.sleep(0.01)
        while any(alive(m["processes"][a]) for a in data.ARMS):
            d.require(
                all(
                    not alive(m["processes"][a]) or time.time() - interrupted[a] < 90
                    for a in data.ARMS
                ),
                "Original worker interrupt timeout",
            )
            time.sleep(0.05)
    finally:
        # Restore the original supervisor so it can reap its own workers, preserve
        # their interruption receipts and release its lease. Never signal other jobs.
        if alive(controller):
            if interrupted:
                os.kill(controller["pid"], signal.SIGTERM)
            os.kill(controller["pid"], signal.SIGCONT)
    if interrupted:
        until = time.time() + 60
        while alive(controller) and time.time() < until:
            time.sleep(0.1)
        d.require(not alive(controller), "Original supervisor did not release its lease")
    return interrupted


def make_handoff(m, c, path, source, root):
    for arm in data.ARMS:
        old, out = source / arm, root / arm
        out.mkdir()
        step = m["checkpoint_updates"][arm]
        cp = old / f"checkpoints/update{step:06d}.pt"
        sidecar = d.read(Path(str(cp) + ".sha256.json"))
        d.require(d.digest(cp) == sidecar["sha256"], "Interrupted recovery checkpoint hash")
        saved = torch.load(cp, map_location="cpu", weights_only=False)
        d.require(
            saved["completed_updates"] == step
            and saved["data_position"] == step * 32
            and saved["bindings"]["config_sha256"] == d.digest(path)
            and saved["bindings"]["source_tree_sha256"] == c["source_tree_sha256"],
            "Original recovery binding/position",
        )
        prefix_copy(old / "reports.jsonl", out / "reports.jsonl", step, saved["reports_sha256"])
        prefix_copy(
            old / "target_receipts.jsonl",
            out / "target_receipts.jsonl",
            saved["data_position"],
            saved["target_receipts_sha256"],
        )
        trace = d.read(old / "partial_request_trace.json")
        d.require(trace["error_type"] == "KeyboardInterrupt", "Planned interrupt trace missing")
        prefix, tail = [], []
        for row in trace["completed_requests"]:
            if row["kind"] == "gen" or row["position"] < saved["data_position"]:
                prefix.append(row)
            else:
                tail.append(row)
        d.require(
            sum(r["kind"] == "gen" for r in prefix) == 2283
            and [r["position"] for r in prefix if r["kind"] == "train"]
            == list(range(saved["data_position"])),
            "Original baseline/train trace prefix",
        )
        d.require(
            all(r["kind"] == "train" for r in tail)
            and len(tail) + int(trace["active_request"] is not None)
            <= m["maximum_tail_exposures_per_arm"],
            "In-flight migration exposure bound",
        )
        reports = read_lines(old / "reports.jsonl")
        d.require(
            0 <= len(reports) - step <= m["maximum_tail_updates_per_arm"],
            "In-flight migration update bound",
        )
        evidence.durable_json(out / "resume_request_prefix.json", prefix)
        for name in [*original.BASELINE_FILES, "baseline_seal.json", "initial_bank.pt"]:
            shutil.copy2(old / name, out / name)
        (out / "checkpoints").mkdir()
        for n in range(256, step + 1, 256):
            for suffix in [".pt", ".pt.sha256.json"]:
                name = f"update{n:06d}{suffix}"
                shutil.copy2(old / "checkpoints" / name, out / "checkpoints" / name)
        evidence.durable_json(
            out / "migration_handoff.json",
            {
                "source_checkpoint": {"path": str(cp), "sha256": d.digest(cp)},
                "checkpoint_updates": step,
                "data_position": saved["data_position"],
                "reports_sha256": saved["reports_sha256"],
                "target_receipts_sha256": saved["target_receipts_sha256"],
                "request_prefix_sha256": d.digest(out / "resume_request_prefix.json"),
                "source_partial_trace_sha256": d.digest(old / "partial_request_trace.json"),
                "source_reports_sha256": d.digest(old / "reports.jsonl"),
                "source_target_receipts_sha256": d.digest(old / "target_receipts.jsonl"),
                "discarded_completed_requests": len(tail),
                "discarded_inflight_request": trace["active_request"],
                "discarded_optimizer_updates": len(reports) - step,
                "additional_exposure_upper_bound": len(tail)
                + int(trace["active_request"] is not None),
                "new_gpu_uuid": GPUS[arm],
                "original_gpu_uuid": worker.registered_gpus(c)[arm],
            },
        )
    shutil.copy2(source / "baseline_barrier.json", root / "baseline_barrier.json")
    worker.seal_directory(
        root,
        "migration_seal.json",
        [
            "migration_registration.json",
            "control/migration_handoff.json",
            "candidate/migration_handoff.json",
        ],
    )


def verify_migration(root, c, path, migration):
    """Audit the linkage before allowing the unchanged scientific audit to score."""
    m = d.read(migration)
    actual_root, source = validate(m, c, path)
    d.require(
        root == actual_root
        and d.digest(migration) == d.digest(root / "migration_registration.json"),
        "Migration registration differs",
    )
    worker.verify_seal(
        root,
        "migration_seal.json",
        [
            "migration_registration.json",
            "control/migration_handoff.json",
            "candidate/migration_handoff.json",
        ],
    )
    pro = d.read(root / "provenance.json")
    d.require(
        pro["migration_source_tree_sha256"] == m["migration_source_tree_sha256"]
        and pro["migration_config_sha256"] == d.digest(migration)
        and tree_digest() == m["migration_source_tree_sha256"],
        "Migration source provenance",
    )
    for arm in data.ARMS:
        out, old = root / arm, source / arm
        h = d.read(out / "migration_handoff.json")
        cp = d.checked(ROOT, h["source_checkpoint"])
        saved = torch.load(cp, map_location="cpu", weights_only=False)
        d.require(
            saved["completed_updates"] == m["checkpoint_updates"][arm] == h["checkpoint_updates"]
            and saved["data_position"] == h["data_position"],
            "Audited migration checkpoint position",
        )
        for name, field in [
            ("reports.jsonl", "reports_sha256"),
            ("target_receipts.jsonl", "target_receipts_sha256"),
        ]:
            digest = hashlib.sha256()
            count = (
                saved["completed_updates"] if name == "reports.jsonl" else saved["data_position"]
            )
            with (out / name).open("rb") as stream:
                for _ in range(count):
                    digest.update(stream.readline())
            d.require(
                digest.hexdigest() == saved[field] == h[field], "Final retained prefix changed"
            )
        d.require(
            d.digest(old / "partial_request_trace.json") == h["source_partial_trace_sha256"]
            and d.digest(old / "reports.jsonl") == h["source_reports_sha256"]
            and d.digest(old / "target_receipts.jsonl") == h["source_target_receipts_sha256"],
            "Original interrupted evidence changed",
        )
        d.require(
            d.digest(out / "resume_request_prefix.json") == h["request_prefix_sha256"],
            "Original request prefix changed",
        )
        prefix = d.read(out / "resume_request_prefix.json")
        d.require(
            d.read(out / "request_trace.json")[: len(prefix)] == prefix,
            "Final combined request prefix differs",
        )
        state = d.read(out / "resume_state.json")
        d.require(
            state["model_exact"] is True
            and state["optimizer_exact"] is True
            and state["rng_exact"] is True
            and state["completed_updates"] == saved["completed_updates"]
            and state["data_position"] == saved["data_position"],
            "Actual recovery equality failed",
        )
        strict.require_strict_snapshot(state["execution"])
        d.require(
            0 <= h["additional_exposure_upper_bound"] <= m["maximum_tail_exposures_per_arm"]
            and 0 <= h["discarded_optimizer_updates"] <= m["maximum_tail_updates_per_arm"],
            "Migration overhead bound",
        )
    return GPUS


def resumed_worker(m, c, path, arm):
    from scripts.agrimoe_deterministic_update_v1 import strict_determinism
    from scripts.diagnose_agrimoe_supervision import normalized_uuid

    root, _ = validate(m, c, path)
    out = root / arm
    d.require(
        d.read(root / "migration_registration.json") == m, "Worker migration registration differs"
    )
    worker.verify_seal(root, "migration_seal.json")
    worker.verify_seal(out, "baseline_seal.json", original.BASELINE_FILES)
    d.require(
        os.environ.get("AGRIMOE_MIGRATION_WORKER") == str(out)
        and tree_digest() == m["migration_source_tree_sha256"],
        "Migration source/worker identity",
    )
    fd = int(os.environ["AGRIMOE_MIGRATION_LEASE"])
    held, wanted = os.fstat(fd), (root / "launcher.lock").stat()
    d.require((held.st_dev, held.st_ino) == (wanted.st_dev, wanted.st_ino), "Migration lease")
    props = torch.cuda.get_device_properties(0)
    d.require(
        torch.cuda.device_count() == 1 and normalized_uuid(props.uuid) == GPUS[arm],
        "Actual resumed GPU UUID",
    )
    torch.cuda.set_per_process_memory_fraction(
        c["resource"]["allocator_cap_bytes"] / props.total_memory
    )
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(1)
    with strict_determinism():
        _, directory, records, plans = data.prepared(c)
        source, record, original_config, train_samples, dev, _ = data.base_inputs(c)
        samples = data.Samples(records, train_samples, d.read(directory / "chunk_hashes.json"))
        model, collator, crop, blind = d.load_model(source, record, Path(c["asset_root"]))
        assets = Path(c["asset_root"])
        parent = torch.load(
            d.checked(assets, c["checkpoint"]), map_location="cpu", weights_only=False
        )["trainable_model"]
        pc = d.read(d.checked(assets, original_config["parent_registration"]))
        roles = d.read(d.checked(assets, pc["bindings"]["optimizer_audit"]))["trainable_names"]
        semantic = torch.load(
            d.checked(assets, c["semantic_targets"]), map_location="cpu", weights_only=False
        )
        initial_full = fingerprint(model.state_dict())
        d.require(
            initial_full == d.read(out / "setup.json")["initial_full"],
            "Original full model initialization differs",
        )
        names = strict.select_arm(model, roles, arm, parent)
        d.require(
            sum(dict(model.named_parameters())[n].numel() for n in names) == 3686400, "LoRA count"
        )
        integrity = capture_arm_integrity(model, names)
        before = evidence.execution_snapshot()
        step = m["checkpoint_updates"][arm]
        handoff = d.read(out / "migration_handoff.json")
        d.require(
            d.digest(out / f"checkpoints/update{step:06d}.pt")
            == handoff["source_checkpoint"]["sha256"],
            "Copied recovery checkpoint differs",
        )
        saved = torch.load(
            out / f"checkpoints/update{step:06d}.pt", map_location="cpu", weights_only=False
        )
        with Requests(model, out / "partial_request_trace.json") as observed:
            observed.records = d.read(out / "resume_request_prefix.json")
            states = worker.train(
                model,
                names,
                samples,
                plans[arm],
                observed,
                arm,
                semantic,
                out,
                parent,
                collator,
                bindings=saved["bindings"],
                resume=saved,
            )
            bank = {n: model.state_dict()[n].detach().cpu() for n in parent}
            worker.checkpoint(
                out / "final.pt", {"trainable_model": bank, "optimizer_states": states}
            )
            after = assert_arm_integrity(model, integrity)
            evidence.durable_json(
                out / "training_runtime.json",
                {
                    "initial_full": initial_full,
                    "active_names": names,
                    "frozen_before": integrity["frozen_sha256"],
                    "frozen_after": after["frozen_sha256"],
                    "controls_before": integrity["controls"],
                    "controls_after": after["controls"],
                    "active_before": fingerprint({n: parent[n] for n in names}),
                    "active_after": fingerprint({n: bank[n] for n in names}),
                    "active_parameter_count": 3686400,
                    "before_execution": before,
                    "after_execution": evidence.execution_snapshot(),
                },
            )
            worker.seal_directory(
                out,
                "training_seal.json",
                ["final.pt", "target_receipts.jsonl", "reports.jsonl", "training_runtime.json"],
            )
            worker.generate(model, collator, crop, blind, dev, "final", arm, observed, out)
            evidence.durable_json(out / "request_trace.json", observed.records)
        evidence.durable_json(
            out / "runtime.json",
            {
                "gpu_uuid": GPUS[arm],
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "execution": evidence.execution_snapshot(),
                "resumed_from_update": step,
            },
        )
        d.require(
            tree_digest() == m["migration_source_tree_sha256"],
            "Migration source changed during run",
        )
        files = [
            str(p.relative_to(out))
            for p in sorted(out.rglob("*"))
            if p.is_file() and p.name not in {"run.log", "progress.json", "latest_checkpoint.json"}
        ]
        worker.seal_directory(out, "measurement_seal.json", files)


def launch_remaining(m, c, path, migration_path, root, lease):
    procs, logs, elapsed = {}, {}, {}
    error = None
    original_start = m["source_live_processes"]["started_unix"]
    try:
        check_targets(c)
        for arm in data.ARMS:
            out = root / arm
            env = {
                k: v
                for k, v in os.environ.items()
                if k
                not in {
                    "GITHUB_TOKEN",
                    "GH_TOKEN",
                    "OPENAI_API_KEY",
                    "HF_TOKEN",
                    "HUGGING_FACE_HUB_TOKEN",
                }
            }
            env.update(
                CUDA_VISIBLE_DEVICES=GPUS[arm],
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                HF_HUB_DISABLE_TELEMETRY="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                AGRIMOE_MIGRATION_WORKER=str(out),
                AGRIMOE_MIGRATION_LEASE=str(lease.fileno()),
            )
            logs[arm] = (out / "run.log").open("x")
            procs[arm] = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "scripts.run_agrimoe_lora_migration_v1",
                    "--mode",
                    "worker",
                    "--config",
                    str(path),
                    "--config-sha256",
                    d.digest(path),
                    "--migration",
                    str(migration_path),
                    "--migration-sha256",
                    d.digest(migration_path),
                    "--arm",
                    arm,
                ],
                cwd=ROOT,
                env=env,
                pass_fds=(lease.fileno(),),
                stdout=logs[arm],
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        evidence.durable_json(
            root / "live_processes.json",
            {
                "controller_pid": os.getpid(),
                "started_unix": original_start,
                "migration_started_unix": time.time(),
                "workers": {a: {"pid": p.pid, "gpu_uuid": GPUS[a]} for a, p in procs.items()},
            },
        )
        atomic_write_json(root / "supervisor_state.json", {"status": "RESUMED_WORKERS_RUNNING"})
        while True:
            for arm, proc in procs.items():
                if proc.poll() is not None:
                    elapsed.setdefault(arm, time.time() - original_start)
                d.require(proc.poll() in (None, 0), f"{arm} resumed worker failed")
                d.require(
                    elapsed.get(arm, time.time() - original_start)
                    <= c["budget"]["seconds_per_worker"],
                    "Original end-to-end worker deadline",
                )
            d.require(
                time.time() - original_start <= c["budget"]["controller_seconds"],
                "Original controller deadline",
            )
            if all(p.poll() == 0 for p in procs.values()):
                break
            time.sleep(2)
    except BaseException as exc:
        error = type(exc).__name__ + ": " + str(exc)
    finally:
        for arm, proc in procs.items():
            strict.stop_process(proc)
            elapsed.setdefault(arm, time.time() - original_start)
            logs[arm].close()
            seal = root / arm / "measurement_seal.json"
            evidence.durable_json(
                root / arm / "completion_receipt.json",
                {
                    "launcher_succeeded": error is None and proc.returncode == 0 and seal.is_file(),
                    "exit_code": proc.returncode,
                    "elapsed_seconds": elapsed[arm],
                    "config_sha256": d.digest(path),
                    "provenance_sha256": d.digest(root / "provenance.json"),
                    "measurement_seal_sha256": d.digest(seal) if seal.is_file() else None,
                    "error_type": error,
                    "gpu_uuid": GPUS[arm],
                },
            )
    d.require(error is None and len(procs) == 2, error or "Incomplete resumed launch")
    worker.seal_directory(
        root,
        "measurement_seal.json",
        [
            "registration.json",
            "provenance.json",
            "baseline_barrier.json",
            "migration_seal.json",
            "control/measurement_seal.json",
            "candidate/measurement_seal.json",
            "control/completion_receipt.json",
            "candidate/completion_receipt.json",
        ],
    )
    atomic_write_json(root / "supervisor_state.json", {"status": "WORKERS_EXITED_AUDIT_PENDING"})
    return original.audit(c, path, migration=migration_path)


def preflight(m, c, path, migration_path):
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git

    d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU migration supervisor")
    root, source = validate(m, c, path)
    d.require(
        not root.exists() and tree_digest() == m["migration_source_tree_sha256"],
        "Fresh migration output and committed code",
    )
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    plan_path = Path(m["controller_plan"])
    plan = d.read(plan_path)
    d.require(
        plan["execution_enabled"] is True
        and plan["approved_by_user"] is True
        and plan["migration_registration_sha256"] == d.digest(migration_path)
        and plan["migration_source_tree_sha256"] == tree_digest()
        and plan["gpu_uuids"] == GPUS,
        "Frozen migration controller approval",
    )
    _clean_git(plan_path.parents[1], ["plans/" + plan_path.name])
    source_hash = hashlib.sha256()
    for directory in ("scripts", "agrimoe", "tests"):
        for file in sorted((source.parents[1] / directory).rglob("*.py")):
            source_hash.update(str(file.relative_to(source.parents[1])).encode() + b"\0")
            source_hash.update(d.digest(file).encode())
    d.require(source_hash.hexdigest() == c["source_tree_sha256"], "Original worker source changed")
    check_targets(c)
    data.prepared(c)
    for arm in data.ARMS:
        progress = d.read(source / arm / "progress.json")
        d.require(
            progress["phase"] == "training" and progress["step"] < m["checkpoint_updates"][arm],
            "Registered boundary must still be ahead of the live worker",
        )
    for identity in m["processes"].values():
        d.require(alive(identity), "Source process changed before migration")
    return root, source


def run(m, c, path, migration_path):
    root, source = preflight(m, c, path, migration_path)
    root.mkdir(parents=True)
    shutil.copy2(path, root / "registration.json")
    shutil.copy2(migration_path, root / "migration_registration.json")
    evidence.durable_json(
        root / "provenance.json",
        {
            "config_sha256": d.digest(path),
            "source_tree_sha256": c["source_tree_sha256"],
            "original_provenance_sha256": d.digest(source / "provenance.json"),
            "migration_config_sha256": d.digest(migration_path),
            "migration_source_tree_sha256": tree_digest(),
            "project_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "controller_plan_sha256": d.digest(Path(m["controller_plan"])),
        },
    )
    with strict.termination_guard(), (root / "launcher.lock").open("x") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            interrupt_at_boundaries(m, c, source, root)
            make_handoff(m, c, path, source, root)
            return launch_remaining(m, c, path, migration_path, root, lease)
        except BaseException as exc:
            file = (
                "audit_failure.json"
                if (root / "measurement_seal.json").exists()
                else "failure.json"
            )
            evidence.durable_json(
                root / file,
                {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "automatic_retry": False,
                    "valid_performance_metrics": False,
                },
            )
            atomic_write_json(root / "supervisor_state.json", {"status": "MIGRATION_FAILED"})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "run", "worker", "audit"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--migration", type=Path, required=True)
    parser.add_argument("--migration-sha256", required=True)
    parser.add_argument("--arm", choices=data.ARMS)
    args = parser.parse_args()
    d.require(
        d.digest(args.config) == args.config_sha256
        and d.digest(args.migration) == args.migration_sha256,
        "Frozen migration/config hashes",
    )
    c, m = d.read(args.config), d.read(args.migration)
    if args.mode == "check":
        preflight(m, c, args.config, args.migration)
        print("CPU_MIGRATION_PREFLIGHT_PASS; no signals/model forwards", flush=True)
    elif args.mode == "run":
        run(m, c, args.config, args.migration)
    elif args.mode == "worker":
        d.require(args.arm is not None, "Explicit resumed arm required")
        resumed_worker(m, c, args.config, args.arm)
    else:
        original.audit(c, args.config, migration=args.migration)


if __name__ == "__main__":
    main()
