"""Bounded first-two-update replay: original versus opt-in deterministic execution."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from scripts import agrimoe_deterministic_update_v1 as deterministic
from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import train_agrimoe_content_replay_sft_v2 as parent

ROOT = Path(__file__).resolve().parents[1]
TRIAL = "agrimoe_update_replay_20261104_v1"
MODES = ("original", "strict")
RESOURCE = {**parent.RESOURCE, "seconds_total": 3600}
BUDGET = {
    "optimizer_updates": 8,
    "training_exposures": 256,
    "generation_requests": 0,
    "max_seconds": 3600,
    "automatic_retries": 0,
}


def validate(c, ready=False):
    parent.d.require(c["experiment_id"] == TRIAL and c["budget"] == BUDGET, "Exact replay budget")
    parent.d.require(
        c["seed"] == 20261052
        and c["updates_per_repeat"] == 2
        and c["repeats"] == 2
        and c["modes"] == list(MODES),
        "Fixed diagnostic factors",
    )
    parent.d.require(
        c["output_dir"] == "outputs/" + TRIAL and c["test_native_access"] is False,
        "Train-only fresh output",
    )
    parent.d.require(c["resource"] == RESOURCE, "Registered GPU0/20GiB bound")
    if ready:
        parent.d.require(
            c["execution_enabled"] is True and c["approved_by_user"] is True,
            "Explicit diagnostic execution approval",
        )
    return ROOT / c["output_dir"]


def worker(c, path, assets):
    import torch

    from scripts.agrimoe_arm_integrity_v1 import assert_arm_integrity, capture_arm_integrity
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint, tree_digest
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.train_agrimoe_mean_residual_v1 import Requests

    out = validate(c, True)
    parent.d.require(os.environ.get("UPDATE_REPLAY_WORKER") == str(out), "Launcher required")
    fd = int(os.environ["UPDATE_REPLAY_LEASE"])
    parent.d.require(os.fstat(fd).st_ino == (out / "launcher.lock").stat().st_ino, "Lease identity")
    parent.d.require(
        tree_digest() == c["source_tree_sha256"]
        and parent.d.digest(path) == parent.d.digest(out / "registration.json"),
        "Frozen source/config",
    )
    p = parent.d.read(parent.d.checked(ROOT, c["parent_registration"]))
    source, record, original, train, dev, refs, plans, expected, baseline, previous = parent.inputs(
        p, assets
    )
    props = torch.cuda.get_device_properties(0)
    from scripts.diagnose_agrimoe_supervision import normalized_uuid

    parent.d.require(
        normalized_uuid(props.uuid) == c["resource"]["gpu_uuid"] and torch.cuda.device_count() == 1,
        "Exact diagnostic GPU",
    )
    torch.cuda.set_per_process_memory_fraction(
        c["resource"]["allocator_cap_bytes"] / props.total_memory
    )
    model, collator, crop, blind = parent.d.load_model(source, record, assets)
    bank = torch.load(
        parent.d.checked(assets, p["checkpoint"]), map_location="cpu", weights_only=False
    )["trainable_model"]
    pc = parent.d.read(parent.d.checked(assets, original["parent_registration"]))
    roles = parent.d.read(parent.d.checked(assets, pc["bindings"]["optimizer_audit"]))[
        "trainable_names"
    ]
    targets = torch.load(
        parent.d.checked(assets, p["semantic_targets"]), map_location="cpu", weights_only=False
    )
    names = parent.active_names(roles, "control")
    parent.d.restore_bank(model, bank)
    initial = fingerprint(model.state_dict())
    parent.d.require(initial == baseline["initial_full"], "Exact full initial model")
    # CPU evidence stays private; no predictions or Development execution occurs.
    evidence.durable_json(
        out / "setup.json",
        {
            "initial_full": initial,
            "ordered_first_two_batches": plans["control"][:2],
            "before_execution": evidence.execution_snapshot(),
        },
    )
    traces = {}
    files = ["registration.json", "provenance.json", "setup.json"]
    for mode in MODES:
        for repeat in range(2):
            label = f"{mode}_{repeat}"
            directory = out / label
            directory.mkdir()
            records = []
            for v in model.parameters():
                v.grad = None
            parent.d.restore_bank(model, bank)
            parent.d.require(
                fingerprint(model.state_dict()) == initial, "Independent restored initial state"
            )
            parent.select_arm(model, roles, "candidate", bank)
            integrity = capture_arm_integrity(model, names)
            seed_everything(c["seed"])
            policy = deterministic.strict_determinism() if mode == "strict" else nullcontext()
            reports = receipts = states = None
            try:
                with policy, Requests(model, directory / "partial_requests.json") as requests:
                    before = evidence.execution_snapshot()
                    with patch(
                        "scripts.agrimoe_accumulated_step_v1.AccumulatedStepAudit",
                        deterministic.observing_stepper(records),
                    ):
                        reports, receipts, states = parent.training.train_arm(
                            model,
                            names,
                            train,
                            collator,
                            requests,
                            label,
                            c["seed"],
                            "cuda:0",
                            targets["spec"],
                            targets["tables"],
                            batches=plans["control"][:2],
                        )
                    after = evidence.execution_snapshot()
                    trace = requests.records
                assert_arm_integrity(model, integrity)
            except Exception as exc:
                evidence.durable_json(
                    directory / "failure.json",
                    {
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:1200],
                        "observed": records,
                    },
                )
                raise
            final = {n: model.state_dict()[n].detach().cpu() for n in bank}
            evidence.persist_stage(
                directory,
                "control_training",
                {
                    "observed.json": records,
                    "reports.json": reports,
                    "receipts.json": receipts,
                    "requests.json": trace,
                    "execution.json": {"before": before, "after": after},
                },
                {"checkpoint.pt": {"trainable_model": final, "optimizer_states": states}},
            )
            traces[label] = records
            files.append(label + "/stages/control_training/stage_seal.json")
            evidence.durable_json(
                out / f"{label}_done.json", {"completed_updates": 2, "exposures": 64}
            )
            print(label + " completed", flush=True)
    result = {
        mode: {
            "trace_exact": traces[mode + "_0"] == traces[mode + "_1"],
            "first_divergence": next(
                (
                    i
                    for i, (a, b) in enumerate(zip(traces[mode + "_0"], traces[mode + "_1"]))
                    if a != b
                ),
                None,
            ),
        }
        for mode in MODES
    }
    parent.d.require(tree_digest() == c["source_tree_sha256"], "Source unchanged")
    evidence.durable_json(out / "comparison.json", result)
    files.append("comparison.json")
    evidence.durable_json(
        out / "measurement_seal.json", {n: parent.d.digest(out / n) for n in files}
    )


def run(c, path, assets):
    import fcntl

    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest

    out = validate(c, True)
    parent.d.require(not out.exists(), "No retry/overwrite")
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    parent.d.require(tree_digest() == c["source_tree_sha256"], "Frozen diagnostic source")
    plan_path = assets / c["controller_plan"]
    plan = parent.d.read(plan_path)
    parent.d.require(
        plan["execution_enabled"] and plan["runtime_registration_sha256"] == parent.d.digest(path),
        "Controller plan approval",
    )
    parent.d.require(
        plan.get("approved_by_user") is True
        and plan.get("resource") == RESOURCE
        and plan.get("budget") == BUDGET
        and plan.get("source_tree_sha256") == c["source_tree_sha256"],
        "Exact controller resource/budget approval",
    )
    _clean_git(plan_path.resolve().parents[1], ["plans/" + plan_path.name])
    parent.check_resource()
    out.mkdir(parents=True)
    (out / "registration.json").write_bytes(path.read_bytes())
    evidence.durable_json(
        out / "provenance.json",
        {
            "project_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "source_tree_sha256": tree_digest(),
            "config_sha256": parent.d.digest(path),
            "controller_plan_sha256": parent.d.digest(plan_path),
        },
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {"GH_TOKEN", "GITHUB_TOKEN", "OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
    }
    env.update(
        CUDA_VISIBLE_DEVICES=c["resource"]["gpu_uuid"],
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        UPDATE_REPLAY_WORKER=str(out),
    )
    started = time.monotonic()
    proc = None
    error = None
    with (
        parent.termination_guard(),
        (out / "launcher.lock").open("x") as lease,
        (out / "worker.log").open("x") as log,
    ):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env["UPDATE_REPLAY_LEASE"] = str(lease.fileno())
        try:
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "scripts.diagnose_agrimoe_update_replay_v1",
                "--mode",
                "worker",
                "--config",
                str(path),
                "--config-sha256",
                parent.d.digest(path),
                "--asset-root",
                str(assets),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                pass_fds=(lease.fileno(),),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            evidence.durable_json(
                out / "live_processes.json", {"worker_pid": proc.pid, "controller_pid": os.getpid()}
            )
            code = proc.wait(timeout=BUDGET["max_seconds"])
        except BaseException as exc:
            error = type(exc).__name__
        finally:
            if proc is not None:
                parent.stop_process(proc)
            code = proc.returncode if proc else None
            good = error is None and code == 0 and (out / "measurement_seal.json").exists()
            evidence.durable_json(
                out / "completion_receipt.json",
                {
                    "exit_code": code,
                    "launcher_succeeded": good,
                    "error_type": error,
                    "elapsed_seconds": time.monotonic() - started,
                    "measurement_seal_sha256": parent.d.digest(out / "measurement_seal.json")
                    if good
                    else None,
                },
            )
    parent.d.require(good, "Diagnostic worker failed; preserve evidence and stop")
    audit(c, out)


def audit(c, out):
    import torch

    from scripts.audit_agrimoe_direct_residual_formal_v1 import check_reports

    receipt = parent.d.read(out / "completion_receipt.json")
    parent.d.require(
        receipt["exit_code"] == 0
        and receipt["launcher_succeeded"] is True
        and receipt["elapsed_seconds"] <= 3600
        and receipt["measurement_seal_sha256"] == parent.d.digest(out / "measurement_seal.json"),
        "Successful bounded receipt",
    )
    seal = parent.d.read(out / "measurement_seal.json")
    parent.d.require(all(parent.d.digest(out / n) == h for n, h in seal.items()), "Diagnostic seal")
    baseline = None
    comparisons = {}
    for mode in MODES:
        records = []
        banks = []
        for repeat in range(2):
            stage = out / f"{mode}_{repeat}"
            evidence.verify_stage(stage, "control_training")
            d = stage / "stages/control_training"
            reports = parent.d.read(d / "reports.json")
            receipts = parent.d.read(d / "receipts.json")
            ckpt = torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=False)
            names = list(ckpt["optimizer_states"])
            check_reports(
                reports, names, ckpt["optimizer_states"], [32] * 2, parent.optimizer_groups(names)
            )
            parent.d.require(len(receipts) == 64, "Exact exposure count")
            target = [
                {k: v for k, v in r.items() if k not in ("ce", "total", "auxiliary")}
                for r in receipts
            ]
            if baseline is None:
                baseline = target
            parent.d.require(target == baseline, "Identical actual target/stream receipts")
            observed = parent.d.read(d / "observed.json")
            parent.d.require(
                len(observed) == 68 and len(parent.d.read(d / "requests.json")) == 64,
                "Exact observed backward/update count",
            )
            parent.d.require(
                sum(v["kind"] == "post_micro_backward" for v in observed) == 64
                and sum(v["kind"] == "post_update" for v in observed) == 2,
                "Observed phase counts",
            )
            if mode == "strict":
                settings = parent.d.read(d / "execution.json")["before"]
                parent.d.require(
                    settings["deterministic_algorithms"]
                    and not settings["deterministic_warn_only"]
                    and not settings["cuda_flash_sdp"]
                    and not settings["cuda_mem_efficient_sdp"],
                    "Strict backend actually enabled",
                )
            records.append(observed)
            banks.append(ckpt)
        comparisons[mode] = {
            "trace_exact": records[0] == records[1],
            "final_bank_optimizer_exact": evidence.exact_tree(banks[0], banks[1]),
        }
    result = {
        "status": "CPU_AUDIT_PASS",
        "comparisons": comparisons,
        "budget": BUDGET,
        "strict_two_update_replay_pass": all(comparisons["strict"].values()),
        "automatic_next_stage": False,
        "claim_sota": False,
    }
    evidence.durable_json(out / "audit_summary.json", result)
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("run", "worker"), required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--config-sha256", required=True)
    p.add_argument(
        "--asset-root", type=Path, default=Path("/home/remote/lichen/code/AgriMoE/AgriMoE")
    )
    a = p.parse_args()
    path = a.config.resolve()
    parent.d.require(parent.d.digest(path) == a.config_sha256, "Explicit config hash")
    c = parent.d.read(path)
    validate(c, True)
    (run if a.mode == "run" else worker)(c, path, a.asset_root)


if __name__ == "__main__":
    main()
