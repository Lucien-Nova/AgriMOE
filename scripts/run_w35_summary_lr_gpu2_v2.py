"""GPU2 fresh summary-adapter LR contrast with stable-suite resource admission."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
import random
import subprocess
import time
import weakref
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from scripts.evaluate_w35_label_blind_development import append_row, checked, sha256, write_json
from scripts.w35_controlled_alignment import (
    coverage_order,
    early_stop_decision,
    monitor_metrics,
)
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge
from scripts.w35_runtime_integrity import (
    release_legacy_model_reference,
    validate_bound_artifact,
    verify_runtime_manifest,
)
from scripts.w35_summary_lr import (
    ACCUMULATION,
    ARMS,
    EXPOSURE_CAP,
    clip_global,
    common_exposure_snapshots,
    exposure_schedule,
    is_monitor_step,
    paired_train_pack,
    phase_for_arm,
)


def ensure_gpu(config, *, starting):
    """Fail this experiment while accepting only the registered suite descendants."""
    from scripts.w35_summary_lr_resource_v2 import (
        process_with_ancestry,
        resource_readiness,
        root_identity,
    )

    uuid, free = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "2",
                "--query-gpu=uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .split(",")
    )
    if uuid.strip() != config["gpu_uuid"]:
        raise PermissionError("Wrong physical GPU2")
    processes = []
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()
    for line in lines:
        gpu, pid_text = (value.strip() for value in line.split(","))
        if gpu == config["gpu_uuid"]:
            processes.append(process_with_ancestry(int(pid_text)))
    snapshot = resource_readiness(
        config,
        int(free),
        processes,
        suite_root=root_identity(config["allowed_cotenant_suite"]),
        own_pid=os.getpid(),
        starting=starting,
    )
    if not snapshot["ready"]:
        raise RuntimeError(f"GPU2 no longer safely available to this experiment: {snapshot}")
    return snapshot


def prepare_schedules(records, config):
    order = coverage_order(
        [
            f"{r['metadata']['dataset']}::{r['metadata']['task_category']}::{r['sample'].answer_mode}"
            for r in records["fit"]
        ],
        config["seed"],
    )[:EXPOSURE_CAP]
    ids = [records["fit"][i]["sample"].stage2.sample_id for i in order]
    schedules = {arm: exposure_schedule(ids, arm) for arm in ARMS}
    source = json.loads(checked(config["batch_grouping_plan"]).read_text())
    for arm in ARMS:
        preview = source["profiles"][str(ACCUMULATION[arm])]
        if [sid for batch in preview["batches"] for sid in batch["sample_ids"]] != ids:
            raise ValueError("Prospective fixed exposure order did not replay")
        if preview["updates_at_cap"] != schedules[arm]["optimizer_update_budget"]:
            raise ValueError("Update budget differs from CPU planning evidence")
    return schedules


def persistent_buffer_snapshot(model):
    keys = set(model.state_dict())
    return {n: b.detach().cpu().clone() for n, b in model.named_buffers() if n in keys}


def assert_persistent_buffers_unchanged(model, expected, torch):
    current = persistent_buffer_snapshot(model)
    if current.keys() != expected.keys() or any(
        current[n].dtype != expected[n].dtype or not torch.equal(current[n], expected[n])
        for n in expected
    ):
        raise RuntimeError("Persistent buffers changed outside saved trainable deltas")


def verify_config(path, digest):
    if sha256(path) != digest:
        raise ValueError("Summary-LR registration changed")
    config = json.loads(path.read_text())
    fixed = {
        "status": "TRAIN_SUMMARY_LR_CONTROLLED_REGISTERED",
        "source_partition": "train",
        "test_allowed": False,
        "development_forwards": 0,
        "automatic_full_finetune": False,
        "automatic_model_replacement": False,
        "arms": list(ARMS),
        "seed": 20260907,
        "micro_batch": 1,
        "accumulations": ACCUMULATION,
        "exposure_cap": 320,
        "evaluation_exposures": [64, 128, 192, 256, 320],
        "maximum_optimizer_updates": 160,
        "fit_probe_samples_per_group": 2,
        "fit_samples_per_group": 64,
        "monitor_samples_per_group": 16,
        "minimum_free_mib_at_launch": 24000,
        "minimum_free_mib_runtime": 3072,
        "target_length_policy": "native_128_prefix_for_generation_only_no_sample_reselection",
        "gpu_uuid": "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0",
        "cuda_memory_fraction": 0.45,
        "persistent_buffers_unchanged_required": True,
        "generated_output_promotion": False,
        "audit_output": "outputs/w35_summary_lr_audit_20260911_v2",
        "output": "outputs/w35_summary_lr_gpu2_20260911_v2",
        "logdir": "logs/w35_summary_lr_gpu2_20260911_v2",
        "gpu_lock": "logs/w35_summary_lr_gpu2_20260911_v2/run.lock",
    }
    if any(
        type(config.get(key)) is not type(value) or config.get(key) != value
        for key, value in fixed.items()
    ):
        raise PermissionError("Summary-LR fixed contract changed")
    if config["early_stopping"] != {
        "max_relative_regression": 0.10,
        "absolute_regression_floor": 0.02,
        "minimum_relative_improvement": 0.01,
        "patience": 2,
    }:
        raise PermissionError("Original monitor stopping rule changed")
    if config.get("allowed_cotenant_suite") != {
        "root_pid": 1346050,
        "root_start_ticks": 362382778,
        "root_argv_sha256": "70cf6a84fdaaef2efe306e674036bb15d8c78c8ca811c6de3da447c1fbf1c6fa",
        "owner_uid": 1010,
        "queue_script": "/tmp/a1a3_3seed_queue.sh",
        "queue_script_sha256": "2da31d839e2719a73e31c4d5623de37883751d33270094c9224a7e08c7fbd932",
        "compute_script": (
            "/home/kuromi88/.virtualenvs/Zclcode/"
            "hierarchical_rgb_temperature_upload_20260910/src/legacy/train_baseline_v.py"
        ),
        "result_dir_prefix": (
            "/home/kuromi88/.virtualenvs/Zclcode/"
            "hierarchical_rgb_temperature_upload_20260910/results1/"
            "a1_a3_3seed_single_gpu/suite_20260911_100308/"
        ),
    }:
        raise PermissionError("Stable cotenant suite binding changed")

    source_entry = config["source_role_clip_config"]
    if (
        checked(source_entry).resolve()
        != ROOT / "configs/formal_comparisons/stage3/w35_role_clip_gpu2_v2.json"
        or source_entry["sha256"]
        != "4ee3ffea2c31d98efe1b3c0fd9e5484b89e15890ae54ac16321c59115bffb691"
    ):
        raise ValueError("Exact completed fresh global-clip source is required")
    source = json.loads(checked(source_entry).read_text())
    invariants = (
        "seed",
        "micro_batch",
        "fit_samples_per_group",
        "monitor_samples_per_group",
        "selection_salt",
        "frozen_config",
        "tokenizer_root",
        "tokenizer_artifacts",
        "train_phase",
        "weight_decay",
        "ranking_margin",
        "gold_ce_weight",
        "ranking_weight",
        "answer_mode_weights",
        "gpu_uuid",
        "controlled_parent_config",
        "fit_probe_samples_per_group",
        "early_stopping",
        "parent_audit",
        "runtime_dependency_manifest",
        "exposure_cap",
        "evaluation_exposures",
        "historical_baseline_monitor",
    )
    for key in invariants:
        if config[key] != source[key]:
            raise PermissionError(f"Single-variable source invariant changed: {key}")

    from scripts.w35_summary_lr import CLIPPING, CONTROL_RATES, LOW_SUMMARY_RATES

    if config["clipping"] != CLIPPING:
        raise PermissionError("Both arms must retain global unit-L2 clipping")
    if config["learning_rate_intervention"] != {
        "control": CONTROL_RATES,
        "treatment": LOW_SUMMARY_RATES,
        "only_changed_role": "w25_summary_adapter",
        "ratio": 0.1,
        "selection_source": "Train-only role-update terminal audit; no Development/Test fit",
    }:
        raise PermissionError("Unregistered summary-adapter LR intervention")
    phases = {arm: phase_for_arm(config["train_phase"], arm) for arm in ARMS}
    if phases[ARMS[0]]["learning_rates"] != CONTROL_RATES:
        raise PermissionError("Control LR profile changed")
    if phases[ARMS[1]]["learning_rates"] != LOW_SUMMARY_RATES:
        raise PermissionError("Treatment LR profile changed")

    actual_implementation = [checked(entry).resolve() for entry in config["implementation"]]
    expected_implementation = {
        *(checked(entry).resolve() for entry in source["implementation"]),
        Path(__file__).resolve(),
        ROOT / "scripts/w35_summary_lr.py",
        ROOT / "scripts/w35_summary_lr_resource_v2.py",
        ROOT / "tests/test_w35_summary_lr.py",
        ROOT / "tests/test_w35_summary_lr_resource_v2.py",
        ROOT / "tests/test_w35_summary_lr_runner_v2.py",
    }
    if set(actual_implementation) != expected_implementation or len(actual_implementation) != len(
        expected_implementation
    ):
        raise PermissionError("Exact source and summary-LR implementation closure required")
    for entry in config["tokenizer_artifacts"]:
        checked(entry)
    checked(config["protocol"])
    checked(config["role_clip_terminal_audit"])
    checked(config["role_clip_output_terminal_audit"])
    checked(config["gradient_diagnostic"])
    checked(config["choice_contract_audit"])
    checked(config["failed_resource_attempt"])
    verify_runtime_manifest(config["runtime_dependency_manifest"])
    for key in ("output", "audit_output", "logdir", "gpu_lock"):
        if (ROOT / config[key]).resolve() != ROOT / config[key]:
            raise ValueError("No symlinked output paths")
    return config


def prepare_cpu(config, digest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("CPU preflight must hide GPUs")
    audit_path = checked(config["parent_audit"])
    parent_audit = json.loads(audit_path.read_text())
    pack_path = checked(
        {
            "path": str(audit_path.parent / "small_train_pack.pt"),
            "sha256": parent_audit["small_pack_sha256"],
        }
    )
    frozen = json.loads(checked(config["frozen_config"]).read_text())
    install_registered_bridge(checked(frozen["runtime_snapshot"]))
    import torch

    from scripts.train_uft_r2s_w29_unified_batch1 import group_identity

    source = torch.load(pack_path, map_location="cpu", weights_only=False)
    pack = paired_train_pack(source, config["controlled_parent_config"]["sha256"], digest)
    manifest = json.loads(checked(config["runtime_dependency_manifest"]).read_text())
    validate_bound_artifact(
        source["context"]["training_audit"]["training_inputs"]["concept_vocabulary"], manifest
    )
    for key in ("w24_protocol", "w25_protocol", "w24_checkpoint", "w25_checkpoint"):
        validate_bound_artifact(source["context"]["training_audit"]["parents"][key], manifest)
    records = pack["arms"][ARMS[0]]
    counts = {key: len(records[key]) for key in ("fit", "monitor", "fit_probe")}
    if counts != {"fit": 1449, "monitor": 332, "fit_probe": 52}:
        raise ValueError("Train cohort changed")
    for partition in ("fit", "monitor"):
        if [r["sample"].stage2.sample_id for r in records[partition]] != parent_audit[
            f"{partition}_sample_ids"
        ]:
            raise ValueError("Complete original fit/monitor identity/order changed")
    schedules = prepare_schedules(records, config)
    fit_groups = {group_identity(r["sample"]) for r in records["fit"]}
    monitor_groups = {group_identity(r["sample"]) for r in records["monitor"]}
    if fit_groups & monitor_groups:
        raise ValueError("Train fit/monitor group overlap")
    checked(source["context"]["original"]["artifacts"]["w35_checkpoint"])
    out = ROOT / config["audit_output"]
    out.mkdir(parents=True, exist_ok=False)
    torch.save(pack, out / "small_train_pack.pt")
    report = {
        "status": "SUMMARY_LR_CPU_PREFLIGHT_PASS",
        "config_sha256": digest,
        "small_pack_sha256": sha256(out / "small_train_pack.pt"),
        "source_audit": config["parent_audit"],
        "counts": counts,
        "arms_share_identical_source_payload": True,
        "group_overlap": 0,
        "phases": {arm: phase_for_arm(config["train_phase"], arm) for arm in ARMS},
        "exposure_schedules": schedules,
        "source_scientific_recipe": config["source_training_config"],
        "model_forwards": 0,
        "parameter_updates": 0,
    }
    write_json(out / "audit.json", report)
    write_json(
        out / "state.json",
        {
            "phase": "CPU_PREFLIGHT_PASS",
            "config_sha256": digest,
            "audit_sha256": sha256(out / "audit.json"),
        },
    )
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args()
    config = verify_config(args.config, args.sha256)
    if args.mode == "cpu":
        prepare_cpu(config, args.sha256)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["gpu_uuid"]:
        raise PermissionError("Only physical GPU2 is authorized")
    (ROOT / config["logdir"]).mkdir(parents=True, exist_ok=True)
    run_guard = (ROOT / config["gpu_lock"]).open("a")
    fcntl.flock(run_guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    launch_resources = ensure_gpu(config, starting=True)
    audit_dir = ROOT / config["audit_output"]
    state = json.loads((audit_dir / "state.json").read_text())
    if state["phase"] != "CPU_PREFLIGHT_PASS" or state["config_sha256"] != args.sha256:
        raise ValueError("Registered CPU preflight required")
    audit_path = checked({"path": str(audit_dir / "audit.json"), "sha256": state["audit_sha256"]})
    audit = json.loads(audit_path.read_text())
    if (
        audit["status"] != "SUMMARY_LR_CPU_PREFLIGHT_PASS"
        or audit["config_sha256"] != args.sha256
        or audit["counts"] != {"fit": 1449, "monitor": 332, "fit_probe": 52}
    ):
        raise ValueError("Exact complete CPU preflight identity required")
    pack_path = checked(
        {"path": str(audit_dir / "small_train_pack.pt"), "sha256": audit["small_pack_sha256"]}
    )
    frozen = json.loads(checked(config["frozen_config"]).read_text())
    install_registered_bridge(checked(frozen["runtime_snapshot"]))

    import numpy as np
    import torch
    from torch.nn import functional as F

    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import train_uft_r2s_w29_unified_batch1 as w29
    from scripts.w35_role_clip_v2 import (
        adam_summary,
        assert_value_guard,
        paired_update_cosines,
        parameter_snapshot,
        update_geometry,
        update_vectors,
        value_guard,
        verify_optimizer_coverage,
    )
    from scripts.w35_training_alignment import (
        MODE_WEIGHTS,
        role_gradient_norms,
        supervised_content_length,
        token_loss_parts,
        weighted_objective,
    )

    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    if pack["config_sha256"] != args.sha256:
        raise ValueError("Pack registration differs")
    context = pack["context"]
    original = context["original"]
    checked(original["artifacts"]["w35_checkpoint"])
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "identity.json",
        {
            "config_sha256": args.sha256,
            "small_pack_sha256": audit["small_pack_sha256"],
            "parent": original["artifacts"]["w35_checkpoint"],
            "launch_resources": launch_resources,
        },
    )

    def status(phase, **values):
        payload = {
            "phase": phase,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "config_sha256": args.sha256,
            "test_forwards": 0,
            "development_forwards": 0,
            **values,
        }
        write_json(out / "state.json", payload)
        print(json.dumps(payload), flush=True)

    manifest = json.loads(checked(config["runtime_dependency_manifest"]).read_text())
    collator = VisionLanguageCollator(
        ConceptVocabulary.load(
            validate_bound_artifact(
                context["training_audit"]["training_inputs"]["concept_vocabulary"], manifest
            )
        )
    )
    summaries = {}
    forward_counts = {"labeled_answer": 0, "candidate_score_calls": 0}
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], device=0)

    def rng_audit():
        def digest(value):
            return hashlib.sha256(value).hexdigest()

        return {
            "python": digest(repr(random.getstate()).encode()),
            "numpy": digest(repr(np.random.get_state()).encode()),
            "torch_cpu": digest(torch.get_rng_state().numpy().tobytes()),
            "torch_cuda": [
                digest(v.cpu().numpy().tobytes()) for v in torch.cuda.get_rng_state_all()
            ],
        }

    write_json(
        out / "precision_audit.json",
        {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "autocast": "bfloat16",
            "optimizer": "AdamW",
            "clipping": config["clipping"],
            "adamw_betas": [0.9, 0.999],
            "adamw_eps": 1e-8,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "limitation": "Flags recorded, not a claim of bitwise CUDA determinism.",
        },
    )

    def forward_parts(model, batch):
        output = model.forward_with_answer_logits(batch)
        forward_counts["labeled_answer"] += 1
        parts = token_loss_parts(
            output["answer_logits"], output["answer_labels"], model.tokenizer.eos_token_id
        )
        expected = model.tokenizer.encode(batch.answers[0], add_special_tokens=False)
        length = supervised_content_length(
            expected, batch.answer_modes[0], model.tokenizer.eos_token_id
        )
        if parts["content_tokens"] != length:
            raise ValueError("Supervision differs from the declared native answer prefix")
        parts["original_content_tokens"] = len(expected)
        parts["native_prefix_truncated"] = int(len(expected) > 128)
        if not torch.allclose(
            parts["gold_ce"], output["per_sample_language_loss"].mean(), atol=1e-6, rtol=0
        ):
            raise ValueError("Differentiable CE disagrees with frozen bridge reduction")
        return output, parts

    def evaluate(model, records, arm, partition, phase):
        model.eval()
        rows = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for record in records:
                if len(rows) % 25 == 0:
                    ensure_gpu(config, starting=False)
                sample = record["sample"]
                batch = collator([sample]).to(device)
                output, parts = forward_parts(model, batch)
                rows.append(
                    {
                        "sample_id": sample.stage2.sample_id,
                        "answer_mode": sample.answer_mode,
                        "dataset": record["metadata"]["dataset"],
                        "task_category": record["metadata"]["task_category"],
                        **{
                            k: float(v) if isinstance(v, torch.Tensor) else v
                            for k, v in parts.items()
                        },
                    }
                )
                del output, parts
        grouped = defaultdict(list)
        for row in rows:
            grouped[f"{row['dataset']}::{row['task_category']}::{row['answer_mode']}"].append(row)
        report = {
            "count": len(rows),
            "means": {
                k: sum(r[k] for r in rows) / len(rows)
                for k in ["gold_ce", "content_ce", "eos_ce", "first_token_ce"]
            },
            "by_task_mode": {
                g: {
                    k: sum(r[k] for r in rs) / len(rs)
                    for k in ["gold_ce", "content_ce", "eos_ce", "first_token_ce"]
                }
                for g, rs in grouped.items()
            },
            "rows": rows,
        }
        write_json(out / f"{arm}_{partition}_{phase}.json", report)
        return report

    try:
        for arm in config["arms"]:
            accumulation = ACCUMULATION[arm]
            ensure_gpu(config, starting=True)
            dependency_check = verify_runtime_manifest(config["runtime_dependency_manifest"])
            write_json(out / f"{arm}_dependency_check.json", dependency_check)
            for key in ("w24_protocol", "w25_protocol", "w24_checkpoint", "w25_checkpoint"):
                validate_bound_artifact(context["training_audit"]["parents"][key], manifest)
            random.seed(config["seed"])
            np.random.seed(config["seed"])
            torch.manual_seed(config["seed"])
            torch.cuda.manual_seed_all(config["seed"])
            status("LOADING_FROZEN_PARENT", arm=arm)
            model, model_audit = w35.build_frozen_w35(
                context["training_protocol"],
                context["training_audit"],
                original["artifacts"]["w35_checkpoint"],
                original["artifacts"]["w35_training_protocol"]["sha256"],
                device,
            )
            optimizer_groups, phase_audit = w29.configure_phase(
                model, phase_for_arm(config["train_phase"], arm)
            )
            if not phase_audit["router_locked"] or phase_audit["top_decoder_layers"]:
                raise ValueError("Small-fit must not unlock router or full decoder")
            frozen_versions = {
                n: p._version for n, p in model.named_parameters() if not p.requires_grad
            }
            persistent_buffers = persistent_buffer_snapshot(model)
            frozen_values = value_guard(model, torch)
            write_json(out / f"{arm}_frozen_value_guard_before.json", frozen_values)
            initial = {
                n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad
            }
            write_json(
                out / f"{arm}_model_audit.json", {"model": model_audit, "phase": phase_audit}
            )
            records = pack["arms"][arm]
            before = {
                partition: evaluate(model, records[partition], arm, partition, "before")
                for partition in ["fit_probe", "monitor"]
            }
            if before["monitor"] != json.loads(
                checked(config["historical_baseline_monitor"]).read_text()
            ):
                raise ValueError("Frozen parent complete historical CE baseline did not replay")
            if arm == ARMS[1]:
                control = json.loads((out / f"{ARMS[0]}_monitor_before.json").read_text())
                if before["monitor"] != control:
                    raise ValueError("Paired arms do not reproduce the same baseline monitor")
            baseline_monitor = monitor_metrics(before["monitor"])
            best_monitor = baseline_monitor
            best_step, stale = 0, 0
            best_checkpoint = None
            monitor_history = [
                {"step": 0, "exposures": 0, "metrics": baseline_monitor, "parent_reference": True}
            ]
            stop_reason = "budget_or_unique_coverage_exhausted"

            def save_delta(model, path, step, scope):
                torch.save(
                    {
                        "format_version": 1,
                        "scope": scope,
                        "config_sha256": args.sha256,
                        "parent": original["artifacts"]["w35_checkpoint"],
                        "arm": arm,
                        "optimizer_updates": step,
                        "sample_exposures": step * accumulation,
                        "model_state": {
                            n: p.detach().cpu()
                            for n, p in model.named_parameters()
                            if p.requires_grad
                        },
                    },
                    path,
                )

            trainable_dtypes = {str(p.dtype) for p in model.parameters() if p.requires_grad}
            if trainable_dtypes != {"torch.float32"}:
                raise ValueError("Trainable precision differs from FP32 control")
            snapshots = []

            def snapshot(model, step):
                frozen_audit = assert_value_guard(model, frozen_values, torch)
                write_json(out / f"{arm}_frozen_value_guard_step_{step:04d}.json", frozen_audit)
                path = out / f"{arm}_step_{step:04d}_delta.pt"
                save_delta(model, path, step, "Train-only summary-LR diagnostic; not deployable")
                entry = {
                    "step": step,
                    "exposures": step * accumulation,
                    "path": str(path),
                    "sha256": sha256(path),
                    "rng": rng_audit(),
                    "trainable_dtypes": sorted(trainable_dtypes),
                }
                snapshots.append(entry)
                write_json(out / f"{arm}_snapshots.json", snapshots)
                return entry

            snapshot(model, 0)
            if arm == ARMS[1]:
                control_rng = json.loads((out / f"{ARMS[0]}_snapshots.json").read_text())[0]["rng"]
                if snapshots[0]["rng"] != control_rng:
                    raise ValueError("Paired pre-training RNG states differ")
            optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=config["weight_decay"])
            verify_optimizer_coverage(
                model, optimizer, lambda n: w29.parameter_role(n, top_decoder_layers=set())
            )
            bucket_keys = [
                f"{r['metadata']['dataset']}::{r['metadata']['task_category']}::"
                f"{r['sample'].answer_mode}"
                for r in records["fit"]
            ]
            order = coverage_order(bucket_keys, config["seed"])
            order = order[:EXPOSURE_CAP]
            schedule = exposure_schedule(
                [records["fit"][i]["sample"].stage2.sample_id for i in order],
                arm,
            )
            if schedule != audit["exposure_schedules"][arm]:
                raise ValueError("GPU exposure schedule differs from CPU preflight")
            budget = schedule["optimizer_update_budget"]
            write_json(out / f"{arm}_exposure_plan.json", schedule)
            if arm == ARMS[1]:
                control_plan = json.loads((out / f"{ARMS[0]}_exposure_plan.json").read_text())
                current_plan = json.loads((out / f"{arm}_exposure_plan.json").read_text())
                if current_plan["ordered_sample_ids"] != control_plan["ordered_sample_ids"]:
                    raise ValueError("Paired training sample order/budget changed")
            updates = 0
            seen_modes, role_max = set(), defaultdict(float)
            start = time.monotonic()
            for step in range(budget):
                ensure_gpu(config, starting=False)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                step_rng = rng_audit()
                audits = []
                for micro in range(accumulation):
                    record = records["fit"][order[step * accumulation + micro]]
                    sample = record["sample"]
                    batch = collator([sample]).to(device)
                    if (
                        batch.answer_modes != (sample.answer_mode,)
                        or batch.stage2.concept_mask.any()
                    ):
                        raise ValueError("Training contract or label-blind concepts differ")
                    seen_modes.add(sample.answer_mode)
                    candidates = tuple(record["candidates"])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        output, parts = forward_parts(model, batch)
                        ranking = parts["gold_ce"] * 0.0
                        if candidates:
                            forward_counts["candidate_score_calls"] += 1
                            scores = model.score_candidate_answers(batch, (candidates,))[0]
                            negatives = [
                                i
                                for i, v in enumerate(candidates)
                                if normalize_vqa_answer(v) != normalize_vqa_answer(sample.answer)
                            ]
                            if not negatives:
                                raise ValueError("Ranking lacks a negative candidate")
                            negative = max(negatives, key=lambda i: scores[i])
                            negative_output, negative_parts = forward_parts(
                                model, replace(batch, answers=(candidates[negative],))
                            )
                            ranking = F.softplus(
                                -negative_parts["gold_ce"]
                                + parts["gold_ce"]
                                + config["ranking_margin"]
                            )
                        loss, metrics = weighted_objective(
                            parts,
                            mode=sample.answer_mode,
                            stage2_loss=output["stage2_loss"],
                            moe_loss=output["moe_loss"],
                            auxiliary_weight=float(model.auxiliary_weight),
                            ranking_loss=ranking,
                            gold_ce_weight=config["gold_ce_weight"],
                            ranking_weight=config["ranking_weight"],
                            has_candidates=bool(candidates),
                        )
                    (loss / accumulation).backward()
                    audits.append(
                        {
                            "sample_id": sample.stage2.sample_id,
                            "answer_mode": sample.answer_mode,
                            "dataset": record["metadata"]["dataset"],
                            "task_category": record["metadata"]["task_category"],
                            **metrics,
                        }
                    )
                    del output, parts, loss, ranking
                    if candidates:
                        del negative_output, negative_parts
                grads = role_gradient_norms(
                    model, lambda n: w29.parameter_role(n, top_decoder_layers=set())
                )
                for role, value in grads.items():
                    role_max[role] = max(role_max[role], value)

                def role_for_name(n):
                    return w29.parameter_role(n, top_decoder_layers=set())

                norm, clip_audit = clip_global(model, role_for_name, arm, torch)
                before_update = parameter_snapshot(model)
                optimizer.step()
                update_audit = update_geometry(model, before_update, role_for_name, torch)
                update_pair = None
                if step + 1 in (1, 16, 32, 48, 64, 80):
                    vectors = update_vectors(model, before_update)
                    path = out / f"{arm}_update_step_{step + 1:04d}.pt"
                    torch.save(vectors, path)
                    control_path = out / f"{ARMS[0]}_update_step_{step + 1:04d}.pt"
                    if arm == ARMS[1] and control_path.exists():
                        control_vectors = torch.load(
                            control_path, map_location="cpu", weights_only=True
                        )
                        update_pair = paired_update_cosines(
                            control_vectors, vectors, role_for_name, torch
                        )
                        del control_vectors
                    del vectors
                moments = adam_summary(optimizer, torch)
                del before_update
                append_row(
                    out / f"{arm}_training.jsonl",
                    {
                        "step": step + 1,
                        "rng_before_update": step_rng,
                        "optimized_mean_loss": sum(r["optimized_total"] for r in audits)
                        / len(audits),
                        "role_gradient_norms_before_clip": grads,
                        "total_grad_norm_before_clip": float(norm),
                        "clip_applied": clip_audit["any_clipped"],
                        "clipping_audit": clip_audit,
                        "actual_parameter_update": update_audit,
                        "paired_update_cosine_at_registered_steps": update_pair,
                        "adam_moments": moments,
                        "learning_rates": {g["name"]: g["lr"] for g in optimizer.param_groups},
                        "samples": audits,
                    },
                )
                updates = step + 1
                if is_monitor_step(updates, arm):
                    status("MONITOR_EVALUATION", arm=arm, step=updates, target=budget)
                    step_snapshot = snapshot(model, updates)
                    monitor_rng = rng_audit()
                    monitor_report = evaluate(
                        model, records["monitor"], arm, "monitor", f"step_{updates:04d}"
                    )
                    if rng_audit() != monitor_rng:
                        raise ValueError("Monitor evaluation changed training RNG")
                    current_monitor = monitor_metrics(monitor_report)
                    decision = early_stop_decision(
                        baseline_monitor,
                        best_monitor,
                        current_monitor,
                        stale,
                        config["early_stopping"],
                    )
                    stale = decision["stale_evaluations"]
                    if decision["improved"]:
                        best_step, best_monitor = updates, current_monitor
                        best_checkpoint = str(out / f"{arm}_best_monitor_delta.pt")
                        save_delta(
                            model,
                            Path(best_checkpoint),
                            updates,
                            "Historical-Train monitor selected diagnostic; not deployable",
                        )
                    event = {
                        "step": updates,
                        "exposures": updates * accumulation,
                        "metrics": current_monitor,
                        **decision,
                        "best_step": best_step,
                        "snapshot": step_snapshot,
                    }
                    monitor_history.append(event)
                    append_row(out / f"{arm}_monitor_history.jsonl", event)
                    status("MONITOR_DECISION", arm=arm, **event)
                    if decision["stop"]:
                        stop_reason = decision["reason"]
                        break
                if (step + 1) % 10 == 0:
                    status(
                        "CONTROLLED_TRAIN_FIT",
                        arm=arm,
                        step=step + 1,
                        target=budget,
                        elapsed_seconds=time.monotonic() - start,
                    )
            optimizer.zero_grad(set_to_none=True)
            after = {
                partition: evaluate(model, records[partition], arm, partition, "after")
                for partition in ["fit_probe", "monitor"]
            }
            if frozen_versions != {
                n: p._version for n, p in model.named_parameters() if not p.requires_grad
            }:
                raise RuntimeError("A frozen parameter was modified")
            assert_persistent_buffers_unchanged(model, persistent_buffers, torch)
            write_json(
                out / f"{arm}_frozen_value_guard_after.json",
                assert_value_guard(model, frozen_values, torch),
            )
            changed_roles = defaultdict(int)
            for n, p in model.named_parameters():
                if n in initial and not torch.equal(initial[n], p.detach().cpu()):
                    changed_roles[w29.parameter_role(n, top_decoder_layers=set())] += 1
            checks = {
                "all_modes_exercised": seen_modes == set(MODE_WEIGHTS),
                "all_roles_received_gradient": all(role_max[r] > 0 for r in phase_audit["roles"]),
                "all_roles_updated": all(changed_roles[r] > 0 for r in phase_audit["roles"]),
                "frozen_parameters_unchanged": True,
                "persistent_buffers_unchanged": True,
            }
            summaries[arm] = {
                "before": {k: v["means"] for k, v in before.items()},
                "after": {k: v["means"] for k, v in after.items()},
                "checks": checks,
                "engineering_checks_passed": all(checks.values()),
                "monitor_candidate_available": best_step > 0 and all(checks.values()),
                "snapshots": snapshots,
                "best_step": best_step,
                "best_checkpoint": best_checkpoint,
                "best_monitor_metrics": best_monitor,
                "monitor_history": monitor_history,
                "sample_exposures": updates * accumulation,
                "accumulation": accumulation,
                "best_exposures": best_step * accumulation,
                "stop_reason": stop_reason,
                "changed_tensors_by_role": dict(changed_roles),
                "optimizer_updates": updates,
            }
            torch.save(
                {
                    "format_version": 1,
                    "scope": "Train-only controlled diagnostic final state, not deployable",
                    "config_sha256": args.sha256,
                    "parent": original["artifacts"]["w35_checkpoint"],
                    "arm": arm,
                    "optimizer_updates": updates,
                    "sample_exposures": updates * accumulation,
                    "model_state": {
                        n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad
                    },
                },
                out / f"{arm}_diagnostic_delta.pt",
            )
            model_ref = weakref.ref(model)
            release_legacy_model_reference(model)
            del model, optimizer, optimizer_groups, initial, batch, persistent_buffers, p, norm
            gc.collect()
            torch.cuda.empty_cache()
            if model_ref() is not None:
                raise RuntimeError("Completed arm model retained after cleanup")
            write_json(
                out / f"{arm}_cleanup.json",
                {
                    "legacy_reference_cleared": True,
                    "model_collected": True,
                    "cuda_allocated_bytes": torch.cuda.memory_allocated(),
                    "cuda_reserved_bytes": torch.cuda.memory_reserved(),
                },
            )
        write_json(
            out / "result.json",
            {
                "status": "TRAIN_SUMMARY_LR_CONTROLLED_COMPLETED",
                "config_sha256": args.sha256,
                "arms": summaries,
                "common_exposures": common_exposure_snapshots(summaries),
                "forward_counts": forward_counts,
                "optimizer_updates": sum(v["optimizer_updates"] for v in summaries.values()),
                "development_forwards": 0,
                "test_forwards": 0,
                "automatic_model_replacement": False,
                "next_action": (
                    "Verify all snapshots and CE eligibility; then register parent and the "
                    "pre-specified CE-selected snapshots for full332 label-blind outputs."
                ),
                "limitation": (
                    "Single non-replacement partial pass on expanded Train-fit. "
                    "Monitor is historical Train, "
                    "not independent validation."
                ),
            },
        )
        checked(original["artifacts"]["w35_checkpoint"])
        write_json(
            out / "completion.json",
            {
                "status": "TRAIN_SUMMARY_LR_CONTROLLED_COMPLETED",
                "config_sha256": args.sha256,
                "result_sha256": sha256(out / "result.json"),
                "test_forwards": 0,
                "development_forwards": 0,
                "optimizer_updates": sum(v["optimizer_updates"] for v in summaries.values()),
            },
        )
        status(
            "COMPLETED", optimizer_updates=sum(v["optimizer_updates"] for v in summaries.values())
        )
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
