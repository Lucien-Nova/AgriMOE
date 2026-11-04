"""Matched Plant sampling under strict deterministic training and generation."""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from agrimoe.data.stage4_cache import atomic_write_json
from scripts import agrimoe_content_replay_plan_v1 as sampling
from scripts import agrimoe_deterministic_update_v1 as deterministic
from scripts import agrimoe_replay_evidence_v2 as stages
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts import train_agrimoe_direct_residual_formal_v1 as training
from scripts import train_agrimoe_task_weighted_sft_v1 as prior
from scripts import train_agrimoe_uniform_sft_replicates_v1 as replication
from scripts.agrimoe_accumulated_step_v1 import AccumulatedStepAudit
from scripts.agrimoe_mean_residual_protocol_v1 import EXTRA_NAME

ROOT = Path(__file__).resolve().parents[1]
TRIAL = "agrimoe_content_replay_strict_20261104_v3"
ARMS = ("control", "candidate")
SEED = 20261052
TRAINING = {
    **prior.TRAINING,
    "updates_per_arm": 128,
    "exposures_per_arm": 4096,
    "roles": {"control": ["lora"], "candidate": ["lora"]},
}
BUDGET = {
    "optimizer_updates": 256,
    "backward_calls": 8192,
    "training_lm_forwards": 8192,
    "generation_requests": 6849,
    "stage2_forwards": 15041,
    "generation_lm_forwards_max": 657504,
    "automatic_retries": 0,
}
RESOURCE = {
    "gpu_uuid": "GPU-cda6fe81-63da-c256-362d-226bd355b6e1",
    "allocator_cap_bytes": 20 * 1024**3,
    "minimum_free_bytes": 24000 * 1024**2,
    "seconds_total": 43200,
    "max_concurrent_jobs": 1,
    "require_no_compute_apps": True,
}
SCOPE = {
    "train": 23999,
    "development": 2283,
    "test_access": False,
    "native_access": False,
    "independent_confirmation": False,
    "automatic_next_stage": False,
}
SEALED = (
    "registration.json",
    "provenance.json",
    "initial_bank.pt",
    "control.pt",
    "candidate.pt",
    "baseline_predictions.json",
    "baseline_seal.json",
    "deterministic_replay.json",
    "stages_manifest.json",
    "private_training.json",
    "private_predictions.json",
    "private_references.json",
    "generation_inputs.json",
    "request_trace.json",
    "runtime.json",
)


def validate(c, ready=False):
    d.require(
        c["schema"] == "agrimoe.content_replay_sft.v3"
        and c["experiment_id"] == TRIAL
        and c["seed"] == SEED,
        "Retention trial identity",
    )
    d.require(
        c["training"] == TRAINING and c["budget"] == BUDGET and c["scope"] == SCOPE,
        "Fixed retention science/budget/scope",
    )
    d.require(
        c["generation"]
        == {"min_new_tokens": 1, "max_new_tokens": 96, "do_sample": False, "batch_size": 1},
        "Fixed generation",
    )
    d.require(c["resource"] == RESOURCE, "Exact single GPU0 resource bound")
    d.require(c["execution_policy"] == "strict-v1", "Strict policy required")
    d.require(
        c["sampling"]
        == {
            "cddm_per_batch": 16,
            "plant_task_quotas": {"control": [2, 4, 4, 2, 2, 2], "candidate": [3, 2, 2, 3, 3, 3]},
        },
        "Only Plant task quotas differ",
    )
    d.require(c["output_dir"] == "outputs/" + TRIAL, "Fresh dedicated output")
    if ready:
        d.require(
            c["execution_enabled"] is True
            and c["approved_by_user"] is True
            and c["authorization_reference"]
            and d.sha(c["source_tree_sha256"]),
            "Explicit bounded execution approval",
        )
    return ROOT / c["output_dir"]


def active_names(roles, arm):
    d.require(arm in ARMS and roles["lora"] and roles["bridge"], "Explicit parameter roles")
    names = list(roles["lora"])
    d.require(
        len(set(names)) == len(names)
        and EXTRA_NAME not in names
        and not set(names) & set(roles["bridge"]),
        "Disjoint trainable roles",
    )
    return names


def select_arm(model, roles, arm, parent):
    names = active_names(roles, arm)
    parameters = dict(model.named_parameters())
    d.require(set(names) <= set(parent) and set(names) <= set(parameters), "Parameter whitelist")
    model.requires_grad_(False).eval()
    for name in names:
        parameters[name].requires_grad_(True)
    return names


def optimizer_groups(names):
    common = {"lr": 1e-5, "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8}
    groups = [{**common, "names": [n for n in names if n != EXTRA_NAME]}]
    if EXTRA_NAME in names:
        groups.append({**common, "names": [EXTRA_NAME], "lr": 1e-3})
    return groups


def inputs(c, assets):
    validate(c)
    reference = d.read(d.checked(ROOT, c["reference_registration"]))
    d.require(c["scorer"] == reference["scorer"], "Original scorer contract")
    source, record, original, train, dev, refs, _, _ = replication.inputs(reference, assets, SEED)
    d.require(
        record["checkpoint"] == c["checkpoint"]
        and record["semantic_targets"] == c["semantic_targets"],
        "Frozen original parent",
    )
    baseline_path = d.checked(ROOT, c["baseline_predictions"])
    baseline_seal = d.read(d.checked(ROOT, c["baseline_seal"]))
    measurement = d.read(d.checked(ROOT, c["baseline_measurement_seal"]))
    baseline_audit = d.read(d.checked(ROOT, c["baseline_audit"]))
    d.require(
        measurement["baseline_predictions.json"] == d.digest(baseline_path)
        and measurement["baseline_seal.json"] == c["baseline_seal"]["sha256"]
        and baseline_seal["predictions_sha256"] == d.digest(baseline_path)
        and baseline_seal["sealed_before_training"] is True
        and baseline_seal["checkpoint_sha256"] == c["checkpoint"]["sha256"]
        and baseline_audit["status"] == "CPU_AUDIT_PASS",
        "Audited first min1 baseline",
    )
    expected = d.read(baseline_path)
    d.require(
        [p["sample_id"] for p in expected] == [r["sample_id"] for r in refs],
        "Baseline Development identity",
    )
    d.checked(ROOT, c["prior_diagnosis"])
    d.require(
        d.digest(ROOT / "scripts/agrimoe_content_replay_plan_v1.py") == c["sampling_sha256"],
        "Frozen sampling implementation",
    )
    plans = sampling.preflight(train)
    for arm, batches in plans.items():
        identity = "\n".join(train[i].stage2.sample_id for batch in batches for i in batch)
        d.require(
            d.prompt_hash(identity) == c["ordered_train_identity_sha256"][arm],
            "Frozen Train stream",
        )
    probe = d.read(d.checked(ROOT, c["deterministic_probe_audit"]))
    d.require(
        probe["status"] == "CPU_AUDIT_PASS" and probe["strict_two_update_replay_pass"],
        "Verified strict probe required",
    )
    probe_trace = d.read(d.checked(ROOT, c["deterministic_probe_trace"]))
    return (
        source,
        record,
        original,
        train,
        dev,
        refs,
        plans,
        expected,
        baseline_seal,
        probe_trace,
    )


def trace_budget(trace, plans, dev_count=2283):
    d.require(set(plans) == set(ARMS), "Both registered sampling arms required")
    return prior.trace_budget(trace, plans, dev_count, arms=ARMS)


def checked_probe_stepper(out, expected):
    records = []
    observed = deterministic.observing_stepper(records)

    class ProbeStep(observed):
        def step(self, losses, micro_count=4):
            if self.completed >= 2:
                return AccumulatedStepAudit.step(self, losses, micro_count)
            report = super().step(losses, micro_count)
            if self.completed == 2:
                stages.durable_json(
                    out / "deterministic_replay.json",
                    {
                        "passed": records == expected,
                        "observed": records,
                        "expected_trace_sha256": d.prompt_hash(str(expected)),
                    },
                )
                d.require(records == expected, "Strict first-two-update replay differs")
            return report

    return ProbeStep


def require_strict_snapshot(snapshot):
    d.require(
        snapshot["deterministic_algorithms"]
        and not snapshot["deterministic_warn_only"]
        and not snapshot["cuda_flash_sdp"]
        and not snapshot["cuda_mem_efficient_sdp"]
        and snapshot["cuda_math_sdp"]
        and not snapshot["cuda_matmul_allow_tf32"]
        and not snapshot["cudnn_allow_tf32"]
        and snapshot["cudnn_deterministic"]
        and not snapshot["cudnn_benchmark"]
        and snapshot["cublas_workspace_config"] == ":4096:8",
        "Strict execution policy required",
    )


def worker(c, path, assets):
    import torch

    from scripts.agrimoe_arm_integrity_v1 import assert_arm_integrity, capture_arm_integrity
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint, tree_digest
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.train_agrimoe_mean_residual_v1 import Requests

    out = validate(c, True)
    d.require(os.environ.get("AGRIMOE_CONTENT_REPLAY_WORKER") == str(out), "Launcher required")
    fd = int(os.environ.get("AGRIMOE_CONTENT_REPLAY_LEASE", "-1"))
    held, wanted = os.fstat(fd), (out / "launcher.lock").stat()
    d.require((held.st_dev, held.st_ino) == (wanted.st_dev, wanted.st_ino), "Lease identity")
    d.require(
        d.digest(path) == d.digest(out / "registration.json")
        and tree_digest() == c["source_tree_sha256"],
        "Frozen config/source",
    )
    props = torch.cuda.get_device_properties(0)
    d.require(
        torch.cuda.device_count() == 1 and normalized_uuid(props.uuid) == RESOURCE["gpu_uuid"],
        "Actual GPU0 UUID",
    )
    torch.cuda.set_per_process_memory_fraction(RESOURCE["allocator_cap_bytes"] / props.total_memory)
    torch.cuda.reset_peak_memory_stats()
    training.progress(out, "loading_assets", seed=SEED)
    source, record, original, train, dev, refs, plans, expected, baseline, probe_trace = inputs(
        c, assets
    )
    model, collator, crop, blind = d.load_model(source, record, assets)
    parent = torch.load(d.checked(assets, c["checkpoint"]), map_location="cpu", weights_only=False)[
        "trainable_model"
    ]
    pc = d.read(d.checked(assets, original["parent_registration"]))
    roles = d.read(d.checked(assets, pc["bindings"]["optimizer_audit"]))["trainable_names"]
    targets = torch.load(
        d.checked(assets, c["semantic_targets"]), map_location="cpu", weights_only=False
    )
    torch.save({"trainable_model": parent}, out / "initial_bank.pt")
    initial_full = fingerprint(model.state_dict())
    stages.persist_stage(
        out,
        "setup",
        {
            "references.json": refs,
            "plans.json": plans,
            "runtime.json": {
                "execution": stages.execution_snapshot(),
                "initial_full": initial_full,
                "expected_initial_full": baseline["initial_full"],
            },
        },
        {"initial_bank.pt": {"trainable_model": parent}},
    )
    d.require(initial_full == baseline["initial_full"], "Historical full model initialization")
    require_strict_snapshot(stages.execution_snapshot())
    raw, evidence, reports, receipts, metadata = {}, {}, {}, {}, {}
    with Requests(model, out / "partial_request_trace.json") as observed:

        def generate(label):
            model.requires_grad_(False).eval()
            before, controls = fingerprint(model.state_dict()), runtime_contract(model)
            seed_everything(SEED)
            start_execution = stages.execution_snapshot()
            rows, input_rows = [], []
            for i, sample in enumerate(dev):
                batch = collator(crop.base.blind([sample])).to("cuda:0")
                blind.assert_label_blind(batch)
                d.require(
                    batch.answers == ("__INFERENCE_ONLY__",)
                    and torch.equal(
                        batch.stage2.visual_tokens[0].cpu(), sample.stage2.visual_tokens
                    ),
                    "Label-blind original generation inputs",
                )
                crop.mode_guard(model)
                input_rows.append(
                    {
                        "visual_sha256": visual_sha(sample),
                        "prompt_sha256": d.prompt_hash(batch.questions[0]),
                    }
                )
                observed.begin("gen", label, "correct", i)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    answer = model.generate(batch, max_new_tokens=96, min_new_tokens=1)
                observed.end()
                d.require(len(answer) == 1 and isinstance(answer[0], str), "Generation shape")
                rows.append({"sample_id": sample.stage2.sample_id, "prediction": answer[0]})
                if (i + 1) % 25 == 0 or i + 1 == len(dev):
                    training.progress(out, "generation", arm=label, completed=i + 1, total=len(dev))
            stages.persist_stage(
                out,
                label + "_generation",
                {
                    "predictions.json": rows,
                    "generation_inputs.json": input_rows,
                    "request_trace.json": observed.records,
                    "runtime.json": {
                        "before_execution": start_execution,
                        "after_execution": stages.execution_snapshot(),
                        "before_model": before,
                        "after_model": fingerprint(model.state_dict()),
                        "before_controls": controls,
                        "after_controls": runtime_contract(model),
                    },
                },
            )
            d.require(
                before == fingerprint(model.state_dict())
                and controls == runtime_contract(model)
                and not any(p.requires_grad or p.grad is not None for p in model.parameters()),
                "Frozen generation state",
            )
            raw[label], evidence[label] = rows, input_rows

        generate("baseline")
        # Fresh deterministic baseline; historical nondeterministic strings are not a v3 target.
        replication.freeze_baseline(out, raw["baseline"], None, initial_full, c["checkpoint"])
        for arm in ARMS:
            for parameter in model.parameters():
                parameter.grad = None
            d.restore_bank(model, parent)
            d.require(fingerprint(model.state_dict()) == initial_full, "Common full initialization")
            names = select_arm(model, roles, arm, parent)
            integrity = capture_arm_integrity(model, names)
            seed_everything(SEED)
            start_execution = stages.execution_snapshot()
            stepper = (
                checked_probe_stepper(out, probe_trace)
                if arm == "control"
                else AccumulatedStepAudit
            )
            with patch("scripts.agrimoe_accumulated_step_v1.AccumulatedStepAudit", stepper):
                reports[arm], receipts[arm], states = training.train_arm(
                    model,
                    names,
                    train,
                    collator,
                    observed,
                    arm,
                    SEED,
                    "cuda:0",
                    targets["spec"],
                    targets["tables"],
                    batches=plans[arm],
                    on_step=lambda step, count, label=arm: training.progress(
                        out,
                        "training",
                        arm=label,
                        step=step,
                        total_steps=128,
                        completed=count,
                        total=4096,
                    ),
                )
            bank = {n: model.state_dict()[n].detach().cpu() for n in parent}
            stages.persist_stage(
                out,
                arm + "_training",
                {
                    "plans.json": plans[arm],
                    "reports.json": reports[arm],
                    "receipts.json": receipts[arm],
                    "request_trace.json": observed.records,
                    "runtime.json": {
                        "before_execution": start_execution,
                        "after_execution": stages.execution_snapshot(),
                        "before_integrity": integrity,
                        "initial_full": initial_full,
                        "after_controls": runtime_contract(model),
                    },
                },
                {"checkpoint.pt": {"trainable_model": bank, "optimizer_states": states}},
            )
            after = assert_arm_integrity(model, integrity)
            metadata[arm] = {
                "initial_full": initial_full,
                "active_names": names,
                "frozen_before": integrity["frozen_sha256"],
                "frozen_after": after["frozen_sha256"],
                "controls_before": integrity["controls"],
                "controls_after": after["controls"],
                "active_before": fingerprint({n: parent[n] for n in names}),
                "active_after": fingerprint({n: bank[n] for n in names}),
                "active_parameter_count": sum(
                    dict(model.named_parameters())[n].numel() for n in names
                ),
            }
            torch.save({"trainable_model": bank, "optimizer_states": states}, out / f"{arm}.pt")
            for parameter in model.parameters():
                parameter.grad = None
            generate(arm)
        budget = trace_budget(observed.records, plans)
    d.require(tree_digest() == c["source_tree_sha256"], "Source changed during worker")
    runtime = {
        **budget,
        "optimizer_updates": sum(r["optimizer_updates"] for v in reports.values() for r in v),
        "arms": metadata,
        "gpu_uuid": RESOURCE["gpu_uuid"],
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    for name, value in (
        (
            "private_training.json",
            {"plans": plans, "reports": reports, "receipts": receipts},
        ),
        ("private_predictions.json", raw),
        ("private_references.json", refs),
        ("generation_inputs.json", evidence),
        ("request_trace.json", observed.records),
        ("runtime.json", runtime),
    ):
        d.write(out / name, value)
    stages.complete_stages(out)
    d.write(out / "measurement_seal.json", {n: d.digest(out / n) for n in SEALED})


def check_resource():
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    check_gpu_resource(
        {
            "gpu_uuid": RESOURCE["gpu_uuid"],
            "min_free_bytes": RESOURCE["minimum_free_bytes"],
            "require_no_compute_apps": True,
        }
    )


def provenance(c, path, assets):
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest

    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    d.require(tree_digest() == c["source_tree_sha256"], "Committed source hash")
    plan_path = (assets / c["controller_plan"]).resolve()
    plan = d.read(plan_path)
    d.require(
        plan["execution_enabled"] is True
        and plan["approved_by_user"] is True
        and plan["runtime_registration_sha256"] == d.digest(path)
        and plan["source_tree_sha256"] == c["source_tree_sha256"]
        and plan["resource"] == c["resource"]
        and plan["budget"] == c["budget"],
        "Frozen controller approval",
    )
    _clean_git(plan_path.parents[1], ["plans/" + plan_path.name])
    return {
        "config_sha256": d.digest(path),
        "source_tree_sha256": tree_digest(),
        "controller_plan_sha256": d.digest(plan_path),
        "project_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "controller_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=plan_path.parents[1], text=True
        ).strip(),
        "gpu_uuid": RESOURCE["gpu_uuid"],
    }


def worker_command(path, assets):
    return [
        sys.executable,
        "-u",
        "-m",
        "scripts.train_agrimoe_content_replay_sft_v3",
        "--mode",
        "worker",
        "--config",
        str(path),
        "--config-sha256",
        d.digest(path),
        "--asset-root",
        str(assets),
    ]


def stop_process(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)


@contextmanager
def termination_guard():
    def interrupted(signum, frame):
        raise InterruptedError("Controller interrupted")

    old = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def run(c, path, assets):
    import fcntl

    d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU launcher environment")
    out = validate(c, True)
    d.require(not out.exists(), "No overwrite or automatic retry")
    pro = provenance(c, path, assets)
    inputs(c, assets)
    check_resource()
    out.mkdir(parents=True)
    (out / "registration.json").write_bytes(path.read_bytes())
    d.write(out / "provenance.json", pro)
    proc, started, code, error = None, time.monotonic(), None, None
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {"GITHUB_TOKEN", "GH_TOKEN", "OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
    }
    env.update(
        CUDA_VISIBLE_DEVICES=RESOURCE["gpu_uuid"],
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        AGRIMOE_CONTENT_REPLAY_WORKER=str(out),
    )
    with (
        termination_guard(),
        (out / "launcher.lock").open("x") as lease,
        (out / "run.log").open("x") as log,
    ):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env["AGRIMOE_CONTENT_REPLAY_LEASE"] = str(lease.fileno())
        try:
            proc = subprocess.Popen(
                worker_command(path, assets),
                cwd=ROOT,
                env=env,
                pass_fds=(lease.fileno(),),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            d.write(
                out / "live_processes.json",
                {
                    "controller_pid": os.getpid(),
                    "worker_pid": proc.pid,
                    "gpu_uuid": RESOURCE["gpu_uuid"],
                    "started_unix": time.time(),
                },
            )
            atomic_write_json(
                out / "supervisor_state.json", {"status": "WORKER_RUNNING", "worker_pid": proc.pid}
            )
            code = proc.wait(timeout=RESOURCE["seconds_total"])
        except BaseException as exc:
            error = type(exc).__name__
        finally:
            if proc is not None:
                stop_process(proc)
                code = proc.returncode
            elapsed = time.monotonic() - started
            succeeded = (
                error is None
                and code == 0
                and elapsed <= RESOURCE["seconds_total"]
                and (out / "measurement_seal.json").is_file()
            )
            receipt = {
                "launcher_succeeded": succeeded,
                "exit_code": code,
                "elapsed_seconds": elapsed,
                "config_sha256": d.digest(path),
                "provenance_sha256": d.digest(out / "provenance.json"),
                "measurement_seal_sha256": d.digest(out / "measurement_seal.json")
                if (out / "measurement_seal.json").exists()
                else None,
                "error_type": error,
            }
            d.write(out / "completion_receipt.json", receipt)
            if not succeeded:
                d.write(
                    out / "failure.json",
                    {"phase": "worker_or_launcher", "exit_code": code, "error_type": error},
                )
            atomic_write_json(
                out / "supervisor_state.json",
                {
                    "status": "WORKER_COMPLETED_AUDIT_PENDING" if succeeded else "FAILED",
                    "exit_code": code,
                },
            )
    d.require(succeeded, "Worker failed; no retry or scoring")


def verify_measurement(c, path, out):
    d.require(not (out / "failure.json").exists(), "Failed retention run cannot be scored")
    receipt, pro = d.read(out / "completion_receipt.json"), d.read(out / "provenance.json")
    d.require(
        receipt["launcher_succeeded"] is True
        and receipt["exit_code"] == 0
        and receipt["error_type"] is None
        and math.isfinite(receipt["elapsed_seconds"])
        and 0 <= receipt["elapsed_seconds"] <= RESOURCE["seconds_total"]
        and receipt["config_sha256"] == d.digest(path) == d.digest(out / "registration.json")
        and d.read(out / "registration.json") == c
        and receipt["provenance_sha256"] == d.digest(out / "provenance.json")
        and receipt["measurement_seal_sha256"] == d.digest(out / "measurement_seal.json")
        and pro["source_tree_sha256"] == c["source_tree_sha256"]
        and pro["config_sha256"] == d.digest(path)
        and pro["gpu_uuid"] == RESOURCE["gpu_uuid"],
        "Actual successful bounded completion",
    )
    seal = d.read(out / "measurement_seal.json")
    d.require(
        set(seal) == set(SEALED) and all(d.digest(out / n) == h for n, h in seal.items()),
        "Joint baseline/control/candidate seal",
    )


def check_checkpoint(saved, parent, names, roles, meta):
    import torch

    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint

    values = saved["trainable_model"]
    d.require(
        set(values) == set(parent)
        and all(
            v.shape == parent[n].shape
            and v.dtype == parent[n].dtype
            and bool(torch.isfinite(v).all())
            for n, v in values.items()
        ),
        "Final bank topology/finite",
    )
    d.require(
        all(torch.equal(v, parent[n]) for n, v in values.items() if n not in names),
        "Frozen bank changed",
    )
    d.require(
        meta["active_names"] == names
        and meta["frozen_before"] == meta["frozen_after"]
        and meta["controls_before"] == meta["controls_after"]
        and meta["active_before"] == fingerprint({n: parent[n] for n in names})
        and meta["active_after"] == fingerprint({n: values[n] for n in names})
        and meta["active_before"] != meta["active_after"]
        and any(not torch.equal(values[n], parent[n]) for n in roles["lora"])
        and meta["active_parameter_count"] == sum(parent[n].numel() for n in names),
        "Arm update integrity",
    )


def checks(metrics):
    candidate = metrics["candidate"]["primary"]
    result = {}
    for label in ("baseline", "control"):
        other = metrics[label]["primary"]
        result[label] = {
            "overall_macro_not_lower": candidate["macro_dataset_task"]
            >= other["macro_dataset_task"],
            "overall_micro_not_lower": candidate["micro"] >= other["micro"],
            "plant_primary_gain_ge_02": candidate["dataset"]["plantexpertvqa"]
            - other["dataset"]["plantexpertvqa"]
            >= 0.02,
            "plant_short_not_lower": candidate["answer_mode"]["short"]
            >= other["answer_mode"]["short"],
            "cddm_no_task_drop_over_02": all(
                candidate["dataset_task"][k] - v >= -0.02
                for k, v in other["dataset_task"].items()
                if k.startswith("cddm::")
            ),
        }
    return result


def expected_target_receipts(train, batches, tokenizer, targets):
    from scripts.agrimoe_plant_answer_pack_v1 import entity_record, visual_sha
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint

    expected_targets = []
    order = [i for batch in batches for i in batch]
    for index in order:
        sample = train[index]
        record = entity_record(sample)
        target, table_sha = None, None
        if record and record["entity"] in targets["spec"]["classes"][record["source"]]:
            source_name = record["source"]
            target = targets["spec"]["classes"][source_name].index(record["entity"])
            table_sha = fingerprint({"table": targets["tables"][source_name]})
        expected_targets.append(
            {
                "sample_id": sample.stage2.sample_id,
                "answer_token_ids": tokenizer.encode(
                    sample.answer, add_special_tokens=False, truncation=True, max_length=256
                )
                + [tokenizer.eos_token_id],
                "visual_sha256": visual_sha(sample),
                "semantic_target": target,
                "table_sha256": table_sha,
            }
        )
    return expected_targets


def check_target_receipts(receipts, reports, expected_targets):
    losses = [v for report in reports for v in report["micro_losses"]]
    d.require(
        len(receipts) == len(losses) == len(expected_targets) == 4096, "Train exposure/target count"
    )
    for pos, (row, wanted, loss) in enumerate(zip(receipts, expected_targets, losses)):
        d.require(
            row["position"] == pos and all(row[k] == v for k, v in wanted.items()),
            "Actual Train-only target receipt",
        )
        d.require(
            all(
                type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] >= 0
                for k in ("ce", "auxiliary", "total")
            )
            and math.isclose(
                row["total"], row["ce"] + 0.1 * row["auxiliary"], abs_tol=3e-6, rel_tol=3e-6
            )
            and row["total"] == loss,
            "Loss reconstruction",
        )


def audit(c, path, assets):
    d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU audit required")
    out = validate(c, True)
    verify_measurement(c, path, out)
    stages.verify_stages(out)
    d.require(not (out / "audit_summary.json").exists(), "No audit overwrite")
    import torch
    from transformers import AutoTokenizer

    from scripts.aggregate_agrimoe_direct_residual_formal_v1 import compact_metrics
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
    from scripts.audit_agrimoe_direct_residual_formal_v1 import check_reports
    from scripts.evaluate_uft_r2s_w24_development_answer_modes import grouped_metrics

    _, _, original, train, dev, refs, plans, expected, historical, probe_trace = inputs(c, assets)
    parent = torch.load(d.checked(assets, c["checkpoint"]), map_location="cpu", weights_only=False)[
        "trainable_model"
    ]
    pc = d.read(d.checked(assets, original["parent_registration"]))
    roles = d.read(d.checked(assets, pc["bindings"]["optimizer_audit"]))["trainable_names"]
    source = d.read(d.checked(assets, pc["bindings"]["source_config"]))
    tokenizer = AutoTokenizer.from_pretrained(source["qwen"]["path"], local_files_only=True)
    targets = torch.load(
        d.checked(assets, c["semantic_targets"]), map_location="cpu", weights_only=False
    )
    initial = torch.load(out / "initial_bank.pt", map_location="cpu", weights_only=False)[
        "trainable_model"
    ]
    d.require(
        set(initial) == set(parent) and all(torch.equal(v, initial[n]) for n, v in parent.items()),
        "Initial bank identity",
    )
    evidence = d.read(out / "private_training.json")
    d.require(evidence["plans"] == plans, "Exact registered per-arm Train streams")
    runtime = d.read(out / "runtime.json")
    budget = trace_budget(d.read(out / "request_trace.json"), plans)
    d.require(
        all(runtime[k] == v for k, v in budget.items())
        and runtime["optimizer_updates"] == 256
        and set(runtime["arms"]) == set(ARMS)
        and runtime["gpu_uuid"] == RESOURCE["gpu_uuid"]
        and 0 <= runtime["peak_reserved_bytes"] <= RESOURCE["allocator_cap_bytes"]
        and all(budget[k] == BUDGET[k] for k in budget if k != "generation_lm_forwards")
        and budget["generation_lm_forwards"] <= BUDGET["generation_lm_forwards_max"],
        "Complete runtime budget",
    )
    for arm in ARMS:
        expected_targets = expected_target_receipts(train, plans[arm], tokenizer, targets)
        names = active_names(roles, arm)
        saved = torch.load(out / f"{arm}.pt", map_location="cpu", weights_only=False)
        meta = runtime["arms"][arm]
        d.require(
            meta["initial_full"] == historical["initial_full"],
            "Common original full initialization",
        )
        check_checkpoint(saved, parent, names, roles, meta)
        stage_dir = out / "stages" / (arm + "_training")
        d.require(
            d.read(stage_dir / "plans.json") == plans[arm]
            and d.read(stage_dir / "reports.json") == evidence["reports"][arm]
            and d.read(stage_dir / "receipts.json") == evidence["receipts"][arm],
            "Stage training evidence differs from final evidence",
        )
        stage_bank = torch.load(stage_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
        d.require(stages.exact_tree(stage_bank, saved), "Stage checkpoint/optimizer differs")
        check_reports(
            evidence["reports"][arm],
            names,
            stage_bank["optimizer_states"],
            [32] * 128,
            optimizer_groups(names),
        )
        reports = evidence["reports"][arm]
        check_reports(
            reports, names, saved["optimizer_states"], [32] * 128, optimizer_groups(names)
        )
        check_target_receipts(evidence["receipts"][arm], reports, expected_targets)
    raw = d.read(out / "private_predictions.json")
    setup = out / "stages" / "setup"
    d.require(
        d.read(setup / "plans.json") == plans
        and d.read(setup / "references.json") == refs
        and stages.exact_tree(
            torch.load(setup / "initial_bank.pt", map_location="cpu", weights_only=False),
            {"trainable_model": parent},
        ),
        "Setup stage differs from registered inputs",
    )
    for label, rows in raw.items():
        directory = out / "stages" / (label + "_generation")
        d.require(
            d.read(directory / "predictions.json") == rows
            and d.read(directory / "generation_inputs.json")
            == d.read(out / "generation_inputs.json")[label],
            "Stage generation differs from final evidence",
        )
    replay = d.read(out / "deterministic_replay.json")
    d.require(
        replay["passed"] and replay["observed"] == probe_trace, "Strict two-update replay receipt"
    )
    for stage in stages.STAGES:
        runtime_stage = d.read(out / "stages" / stage / "runtime.json")
        if stage == "setup":
            require_strict_snapshot(runtime_stage["execution"])
        else:
            require_strict_snapshot(runtime_stage["before_execution"])
            require_strict_snapshot(runtime_stage["after_execution"])
    d.require(
        set(raw) == {"baseline", *ARMS}
        and d.read(out / "baseline_predictions.json") == raw["baseline"]
        and d.read(out / "baseline_seal.json")
        == {
            "sealed_before_training": True,
            "predictions_sha256": d.digest(out / "baseline_predictions.json"),
            "initial_full": historical["initial_full"],
            "checkpoint_sha256": c["checkpoint"]["sha256"],
        }
        and d.read(out / "private_references.json") == refs,
        "Pre-update min1 replay/references",
    )
    expected_inputs = [
        {
            "visual_sha256": visual_sha(sample),
            "prompt_sha256": d.prompt_hash(sanitize_sample(sample).question),
        }
        for sample in dev
    ]
    generation = d.read(out / "generation_inputs.json")
    d.require(
        set(generation) == set(raw)
        and all(rows == expected_inputs for rows in generation.values()),
        "Original label-blind inference inputs",
    )
    metrics = {}
    for arm, predictions in raw.items():
        d.require(
            len(predictions) == len(refs)
            and all(
                p["sample_id"] == r["sample_id"] and isinstance(p["prediction"], str)
                for p, r in zip(predictions, refs)
            ),
            "Whole Development row identity",
        )
        metrics[arm] = compact_metrics(
            grouped_metrics(
                [{**r, "prediction": p["prediction"]} for r, p in zip(refs, predictions)]
            )
        )
    gates = checks(metrics)
    result = {
        "experiment_id": TRIAL,
        "status": "CPU_AUDIT_PASS",
        "metrics": metrics,
        "checks": gates,
        "registered_checks_pass": all(all(v.values()) for v in gates.values()),
        "budget": {**budget, "optimizer_updates": 256},
        "worker_elapsed_seconds": d.read(out / "completion_receipt.json")["elapsed_seconds"],
        "active_parameter_counts": {a: runtime["arms"][a]["active_parameter_count"] for a in ARMS},
        "config_sha256": d.digest(path),
        "measurement_seal_sha256": d.digest(out / "measurement_seal.json"),
        "promote": False,
        "automatic_next_stage": False,
        "claim_sota": False,
        "independent_confirmation": False,
        "limitation": (
            "One seed, consumed Development; CPU receipts/banks audit, "
            "not independent full GPU replay. "
            "Only Plant task sampling differs between LoRA arms; "
            "answer-length/FLOP costs may differ."
        ),
    }
    d.write(out / "audit_summary.json", result)
    atomic_write_json(
        out / "supervisor_state.json",
        {
            "status": "CPU_AUDIT_PASS",
            "registered_checks_pass": result["registered_checks_pass"],
            "automatic_next_stage": False,
        },
    )
    print("CPU_AUDIT_PASS; no automatic retry, additional seed, Test or merge", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode", choices=("validate", "preflight", "run", "worker", "audit"), required=True
    )
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--config-sha256", required=True)
    p.add_argument(
        "--asset-root", type=Path, default=Path("/home/remote/lichen/code/AgriMoE/AgriMoE")
    )
    args = p.parse_args()
    path = args.config.resolve()
    d.require(d.digest(path) == args.config_sha256, "Explicit config hash")
    c = d.read(path)
    validate(c, args.mode in ("run", "worker", "audit"))
    if args.mode == "worker":
        with deterministic.strict_determinism():
            worker(c, path, args.asset_root)
    elif args.mode in ("run", "audit"):
        if args.mode == "run":
            run(c, path, args.asset_root)
        try:
            audit(c, path, args.asset_root)
        except Exception as exc:
            d.write(
                ROOT / c["output_dir"] / "audit_failure.json",
                {"status": "CPU_AUDIT_FAILED", "error_type": type(exc).__name__},
            )
            raise
    elif args.mode == "preflight":
        values = inputs(c, args.asset_root)
        print(
            "CPU_PREFLIGHT_PASS",
            len(values[3]),
            len(values[4]),
            {a: len(b) for a, b in values[6].items()},
        )
    else:
        print("METADATA_VALID")


if __name__ == "__main__":
    main()
