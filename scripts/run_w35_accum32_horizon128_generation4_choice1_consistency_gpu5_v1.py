"""GPU5 generation-4/choice-1 parent consistency at the fixed 128-exposure horizon."""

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
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from scripts.evaluate_w35_label_blind_development import append_row, checked, sha256, write_json
from scripts.w35_accum32_horizon128_generation4_choice1_consistency import (
    ACCUMULATION,
    ARMS,
    CONSISTENCY_MODES,
    CONSISTENCY_WEIGHTS,
    DISTILLATION_TOP_K,
    EXPOSURE_CAP,
    MODE_WEIGHTS,
    clip_global,
    exposure_schedule,
    is_monitor_step,
    phase_for_arm,
    weighted_objective,
)
from scripts.w35_accum32_horizon128_generation4_choice1_consistency import (
    completed_exposure_snapshots as common_exposure_snapshots,
)
from scripts.w35_accum32_horizon128_generation4_choice1_consistency import (
    single_train_pack as paired_train_pack,
)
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


def ensure_gpu(config, *, starting):
    """Require physical GPU5 and preserve a registered free-memory safety margin."""
    uuid, free = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "5",
                "--query-gpu=uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .split(",")
    )
    if uuid.strip() != config["gpu_uuid"]:
        raise PermissionError("Wrong physical GPU5")
    own_pid = os.getpid()
    foreign_processes = []
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()
    for line in lines:
        gpu, pid_text = (value.strip() for value in line.split(","))
        pid = int(pid_text)
        if gpu == config["gpu_uuid"] and pid != own_pid:
            try:
                uid = Path(f"/proc/{pid}").stat().st_uid
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                uid = None
            foreign_processes.append({"pid": pid, "uid": uid})
    minimum = config["minimum_free_mib_at_launch" if starting else "minimum_free_mib_runtime"]
    snapshot = {
        "ready": int(free) >= minimum,
        "free_mib": int(free),
        "minimum_free_mib": minimum,
        "foreign_processes_observed_not_signaled": foreign_processes,
        "own_pid": own_pid,
    }
    if not snapshot["ready"]:
        raise RuntimeError(f"GPU5 no longer has the registered free-memory margin: {snapshot}")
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
        preview_ids = [sid for batch in preview["batches"] for sid in batch["sample_ids"]]
        if preview_ids[:EXPOSURE_CAP] != ids:
            raise ValueError("Prospective fixed exposure order did not replay")
        if schedules[arm]["optimizer_update_budget"] != EXPOSURE_CAP // ACCUMULATION[arm]:
            raise ValueError("The registered 128-exposure update budget changed")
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
        raise ValueError("Generation-choice-consistency registration changed")
    config = json.loads(path.read_text())
    fixed = {
        "status": "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_REGISTERED",
        "source_partition": "train",
        "test_allowed": False,
        "development_forwards": 0,
        "automatic_full_finetune": False,
        "automatic_model_replacement": False,
        "arms": list(ARMS),
        "seed": 20260907,
        "micro_batch": 1,
        "accumulations": ACCUMULATION,
        "exposure_cap": 128,
        "evaluation_exposures": [64, 128],
        "maximum_optimizer_updates": 4,
        "fit_probe_samples_per_group": 2,
        "fit_samples_per_group": 64,
        "monitor_samples_per_group": 16,
        "minimum_free_mib_at_launch": 28000,
        "minimum_free_mib_runtime": 8192,
        "target_length_policy": "native_128_prefix_for_generation_only_no_sample_reselection",
        "gpu_uuid": "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82",
        "cuda_memory_fraction": 0.45,
        "persistent_buffers_unchanged_required": True,
        "generated_output_promotion": False,
        "scientific_variable": "generation_parent_token_logit_consistency_weight:1.0_to_4.0",
        "parent_teacher_sample_counts": {"generation": 59, "choice": 10},
        "audit_output": (
            "outputs/w35_accum32_horizon128_generation4_choice1_consistency_"
            "gpu5_audit_20260914_v1"
        ),
        "output": (
            "outputs/w35_accum32_horizon128_generation4_choice1_consistency_"
            "gpu5_20260914_v1"
        ),
        "logdir": (
            "logs/w35_accum32_horizon128_generation4_choice1_consistency_"
            "gpu5_20260914_v1"
        ),
        "gpu_lock": (
            "logs/w35_accum32_horizon128_generation4_choice1_consistency_"
            "gpu5_20260914_v1/run.lock"
        ),
        "foreign_compute_policy": (
            "observe_and_never_signal; readiness_depends_only_on_registered_free_memory_margin"
        ),
    }
    if any(
        type(config.get(key)) is not type(value) or config.get(key) != value
        for key, value in fixed.items()
    ):
        raise PermissionError("Generation-choice-consistency fixed contract changed")
    if config.get("resource_policy") != {
        "user_authorization": "GPU5用于AgriMoE正式单变量受控优化；不停止外部实验",
        "physical_gpu_index": 5,
        "foreign_compute_allowed": True,
        "foreign_process_action": "observe_only_never_signal",
        "launch_min_free_mib": 28000,
        "runtime_min_free_mib": 8192,
        "allocator_fraction": 0.45,
        "checks": "before model loading, every optimizer update, every25 CE monitor samples",
        "failure": (
            "Fail only this experiment when the free-memory margin is violated; no signals, "
            "automatic retry, resume, budget reduction, or science change"
        ),
        "external_tasks_untouched": True,
    }:
        raise PermissionError("GPU5 resource policy changed")
    if config.get("answer_parent_consistency") != {
        "enabled_modes": ["generation", "choice"],
        "teacher": "fresh_frozen_parent_before_any_optimizer_update",
        "distribution": "top32_plus_gold_plus_residual_mass",
        "top_k": 32,
        "mode_weights": {"generation": 4.0, "choice": 1.0},
        "temperature": 1.0,
        "answer_positions": "content_plus_terminal_eos",
        "teacher_targets_detached": True,
    }:
        raise PermissionError("Generation-choice parent-consistency contract changed")
    if (
        DISTILLATION_TOP_K != 32
        or CONSISTENCY_WEIGHTS != {"generation": 4.0, "choice": 1.0}
        or CONSISTENCY_MODES != {"generation", "choice"}
    ):
        raise PermissionError("Generation-choice parent-consistency implementation changed")
    if config["early_stopping"] != {
        "max_relative_regression": 0.10,
        "absolute_regression_floor": 0.02,
        "minimum_relative_improvement": 0.01,
        "patience": 2,
    }:
        raise PermissionError("Original monitor stopping rule changed")
    from scripts.w35_accum32_horizon128 import CLIPPING
    from scripts.w35_lr_control import ORIGINAL

    if config["clipping"] != CLIPPING:
        raise PermissionError("Global unit-L2 clipping changed")
    if config["conservative_learning_rates"] != ORIGINAL:
        raise PermissionError("Registered low learning-rate profile changed")
    expected_mode_weights = {
        "generation": 1.5,
        "short": 1.5,
        "choice": 1.5,
        "numeric": 1.25,
        "numeric_range": 1.25,
    }
    if (
        config["answer_mode_weights"] != expected_mode_weights
        or MODE_WEIGHTS != expected_mode_weights
    ):
        raise PermissionError("Only the registered generation mode weight is allowed")
    phase = phase_for_arm(config["train_phase"], ARMS[0])
    if phase["learning_rates"] != ORIGINAL:
        raise PermissionError("Accumulation-32 phase differs from its source")

    source_entry = config["source_equal_exposure_config"]
    if (
        checked(source_entry).resolve()
        != ROOT / "configs/formal_comparisons/stage3/w35_equal_exposure_gpu2_v1.json"
        or source_entry["sha256"]
        != "d84d9a7e74c933fcc4580b15010c3e1969a5727e55aad86c80334f8ab989c25b"
    ):
        raise ValueError("Exact completed equal-exposure source is required")
    source = json.loads(checked(source_entry).read_text())
    if (
        source["gpu_uuid"] != "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0"
        or source["gpu_uuid"] == config["gpu_uuid"]
    ):
        raise PermissionError("GPU5 retarget must retain the registered GPU2 science source")
    for key in (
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
        "controlled_parent_config",
        "fit_probe_samples_per_group",
        "early_stopping",
        "parent_audit",
        "runtime_dependency_manifest",
        "historical_baseline_monitor",
        "target_length_policy",
        "conservative_learning_rates",
        "batch_grouping_plan",
    ):
        if config[key] != source[key]:
            raise PermissionError(f"Equal-exposure source science changed: {key}")

    training = json.loads(checked(config["source_training_result"]).read_text())
    source_arm = training["arms"]["accumulation_32"]
    boundary = [event for event in source_arm["monitor_history"] if event.get("exposures") == 128]
    if (
        training.get("status") != "TRAIN_EQUAL_EXPOSURE_CONTROLLED_COMPLETED"
        or len(boundary) != 1
        or boundary[0].get("step") != 4
        or boundary[0].get("improved") is not True
        or boundary[0].get("global_regression") is not False
        or boundary[0].get("regressed_modes") != []
    ):
        raise ValueError("Source 128-exposure CE boundary is not an eligible interim best")
    output = json.loads(checked(config["source_output_analysis"]).read_text())
    case = output["cases"]["accumulation_32_exposure_0128"]
    if (
        case["screen"].get("output_screen_pass") is not True
        or case["primary"]["macro_dataset_task"]
        <= output["cases"]["parent"]["primary"]["macro_dataset_task"]
    ):
        raise ValueError("Source 128-exposure output evidence no longer passes the fixed screen")

    failed = json.loads(checked(config["failed_replication_output_analysis"]).read_text())
    failed_case = failed["cases"]["accumulation_32_horizon128_exposure_0128"]
    if (
        failed_case["screen"]["output_screen_pass"] is not False
        or failed_case["screen"]["criteria"]["generation_not_lower"] is not False
        or failed["candidates_for_development_registration"] != []
    ):
        raise ValueError("Fresh replication failure evidence changed")
    scale_diagnosis = json.loads(checked(config["scale_diagnosis"]).read_text())
    if (
        scale_diagnosis.get("status") != "OFFLINE_SCALE_DIAGNOSIS_COMPLETED"
        or scale_diagnosis.get("decision", {}).get("register_for_development") != []
        or scale_diagnosis.get("decision", {}).get("continue_unbounded_scale_search") is not False
        or scale_diagnosis.get("model_forwards") != 0
        or scale_diagnosis.get("development_forwards") != 0
        or scale_diagnosis.get("test_forwards") != 0
    ):
        raise ValueError("Scale-failure diagnosis changed")
    failure = json.loads(checked(config["generation_weight_failure_diagnosis"]).read_text())
    if (
        failure.get("status") != "GENERATION_WEIGHT_FAILURE_DIAGNOSIS_COMPLETED"
        or failure.get("decision", {}).get("register_for_development") != []
        or failure.get("decision", {}).get(
            "continue_generation_weight_or_delta_scale_search"
        )
        is not False
        or failure.get("decision", {}).get("next_single_variable")
        != "generation_parent_token_logit_consistency"
        or any(failure.get(key) != 0 for key in (
            "model_forwards", "parameter_updates", "development_forwards", "test_forwards"
        ))
    ):
        raise ValueError("Generation-weight failure diagnosis changed")

    direct_parent_config_entry = config["source_generation_consistency_config"]
    direct_parent_config = json.loads(checked(direct_parent_config_entry).read_text())
    direct_parent = json.loads(checked(config["source_generation_consistency_result"]).read_text())
    parent_arm = direct_parent["arms"]["accumulation_32_horizon128_generation_consistency"]
    parent_terminal = json.loads(
        checked(config["source_generation_consistency_terminal"]).read_text()
    )
    if (
        direct_parent.get("config_sha256") != direct_parent_config_entry["sha256"]
        or any(
            config[key] != direct_parent_config[key]
            for key in (
                "source_partition",
                "seed",
                "micro_batch",
                "fit_samples_per_group",
                "monitor_samples_per_group",
                "selection_salt",
                "frozen_config",
                "train_phase",
                "weight_decay",
                "ranking_margin",
                "gold_ce_weight",
                "ranking_weight",
                "answer_mode_weights",
                "target_length_policy",
                "early_stopping",
                "conservative_learning_rates",
                "clipping",
                "batch_grouping_plan",
            )
        )
        or direct_parent_config.get("generation_parent_consistency")
        != {
            "enabled_modes": ["generation"],
            "teacher": "fresh_frozen_parent_before_any_optimizer_update",
            "distribution": "top32_plus_gold_plus_residual_mass",
            "top_k": 32,
            "weight": 1.0,
            "temperature": 1.0,
            "answer_positions": "content_plus_terminal_eos",
            "teacher_targets_detached": True,
        }
        or direct_parent.get("status")
        != "TRAIN_ACCUM32_HORIZON128_GENERATION_CONSISTENCY_COMPLETED"
        or parent_arm.get("best_step") != 0
        or parent_arm.get("monitor_candidate_available") is not False
        or parent_terminal.get("status")
        != "TRAIN_ACCUM32_HORIZON128_GENERATION_CONSISTENCY_GPU2_V4_TERMINAL_AUDIT_PASS"
        or parent_terminal.get("development_forwards") != 0
        or parent_terminal.get("test_forwards") != 0
    ):
        raise ValueError("Direct generation-consistency parent decision changed")

    choice_failure = json.loads(checked(config["choice_ranking_failure_diagnosis"]).read_text())
    if (
        choice_failure.get("status") != "W35_CHOICE_RANKING_FAILURE_DIAGNOSIS_COMPLETED"
        or choice_failure.get("decision", {}).get("next_single_variable")
        != "choice_parent_token_logit_consistency"
        or choice_failure.get("decision", {}).get("treatment_value") != 1.0
        or choice_failure.get("decision", {}).get("change_sampling_or_order") is not False
        or choice_failure.get("mechanism_conclusion", {}).get(
            "choice_ce_regression_is_content_token_dominated"
        )
        is not True
        or any(
            choice_failure.get(key) != 0
            for key in (
                "model_forwards",
                "parameter_updates",
                "development_forwards",
                "test_forwards",
            )
        )
    ):
        raise ValueError("Choice/ranking failure diagnosis changed")

    output_failure = json.loads(
        checked(config["generation_choice_output_failure_diagnosis"]).read_text()
    )
    if (
        output_failure.get("status")
        != "W35_GENERATION_CHOICE_CONSISTENCY_OUTPUT_FAILURE_DIAGNOSIS_COMPLETED"
        or output_failure.get("decision", {}).get("next_single_variable")
        != "generation_parent_token_logit_consistency_weight"
        or output_failure.get("decision", {}).get("source_value") != 1.0
        or output_failure.get("decision", {}).get("treatment_value") != 4.0
        or output_failure.get("decision", {}).get("choice_consistency_weight") != 1.0
        or output_failure.get("mechanism_conclusion", {}).get(
            "content_sequence_divergence_is_primary_cause"
        )
        is not True
        or any(
            output_failure.get(key) != 0
            for key in (
                "model_forwards",
                "parameter_updates",
                "development_forwards",
                "test_forwards",
            )
        )
    ):
        raise ValueError("Generation-choice output failure diagnosis changed")

    actual = [checked(entry).resolve() for entry in config["implementation"]]
    expected = {
        *(checked(entry).resolve() for entry in source["implementation"]),
        Path(__file__).resolve(),
        ROOT / "scripts/run_w35_accum32_horizon128_generation_consistency_gpu2_v4.py",
        ROOT / "scripts/w35_accum32_horizon128.py",
        ROOT / "scripts/w35_accum32_horizon128_generation_weight.py",
        ROOT / "scripts/w35_accum32_horizon128_generation_consistency.py",
        ROOT / "scripts/w35_accum32_horizon128_generation4_choice1_consistency.py",
        ROOT / "agrimoe/trainers/stage3_revision4_safety_trainer.py",
        ROOT / "tests/test_w35_accum32_horizon128.py",
        ROOT / "tests/test_w35_accum32_horizon128_generation_weight.py",
        ROOT / "tests/test_w35_accum32_horizon128_generation_consistency.py",
        ROOT / "tests/test_w35_accum32_horizon128_generation4_choice1_consistency.py",
        ROOT / "tests/test_w35_accum32_horizon128_generation_consistency_gpu2_v4_runner.py",
        ROOT
        / "tests/test_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_runner_v1.py",
    }
    if len(actual) != len(expected) or set(actual) != expected:
        raise PermissionError("Exact source and replication implementation closure required")
    for entry in config["tokenizer_artifacts"]:
        checked(entry)
    checked(config["protocol"])
    checked(config["source_output_result"])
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
        "status": "ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_CPU_PREFLIGHT_PASS",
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
        raise PermissionError("Only physical GPU5 is authorized")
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
        audit["status"] != "ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_CPU_PREFLIGHT_PASS"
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
    from agrimoe.trainers.stage3_revision4_safety_trainer import (
        AnswerTokenDistribution,
        answer_token_logit_distillation,
        compress_answer_token_distribution,
    )
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import train_uft_r2s_w29_unified_batch1 as w29
    from scripts.w35_role_clip_v2 import (
        adam_summary,
        assert_value_guard,
        parameter_snapshot,
        update_geometry,
        update_vectors,
        value_guard,
        verify_optimizer_coverage,
    )
    from scripts.w35_training_alignment import (
        role_gradient_norms,
        supervised_content_length,
        token_loss_parts,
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
    forward_counts = {
        "labeled_answer": 0,
        "candidate_score_calls": 0,
        "parent_teacher_answer": 0,
    }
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
                save_delta(
                    model,
                    path,
                    step,
                    "Train-only generation-choice-consistency treatment; not deployable",
                )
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

            def teacher_to_cpu(value):
                return AnswerTokenDistribution(
                    support_ids=value.support_ids.cpu(),
                    support_mask=value.support_mask.cpu(),
                    category_probabilities=value.category_probabilities.cpu(),
                    gold_ids=value.gold_ids.cpu(),
                    sample_indices=value.sample_indices.cpu(),
                    batch_size=value.batch_size,
                )

            def teacher_to_device(value):
                return AnswerTokenDistribution(
                    support_ids=value.support_ids.to(device),
                    support_mask=value.support_mask.to(device),
                    category_probabilities=value.category_probabilities.to(device),
                    gold_ids=value.gold_ids.to(device),
                    sample_indices=value.sample_indices.to(device),
                    batch_size=value.batch_size,
                )

            def tensor_sha(value):
                tensor = value.detach().cpu().contiguous()
                digest = hashlib.sha256()
                digest.update(str(tensor.dtype).encode())
                digest.update(json.dumps(list(tensor.shape)).encode())
                digest.update(tensor.numpy().tobytes())
                return digest.hexdigest()

            teacher_rng_before = rng_audit()
            teacher_targets = {}
            teacher_manifest = []
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for index in order:
                    record = records["fit"][index]
                    sample = record["sample"]
                    if sample.answer_mode not in CONSISTENCY_MODES:
                        continue
                    ensure_gpu(config, starting=False)
                    batch = collator([sample]).to(device)
                    if batch.stage2.concept_mask.any():
                        raise ValueError("Teacher cache received concept labels")
                    teacher_output = model.forward_with_answer_logits(batch)
                    forward_counts["parent_teacher_answer"] += 1
                    target = teacher_to_cpu(
                        compress_answer_token_distribution(
                            teacher_output["answer_logits"],
                            teacher_output["answer_labels"],
                            top_k=DISTILLATION_TOP_K,
                        )
                    )
                    sample_id = sample.stage2.sample_id
                    if sample_id in teacher_targets:
                        raise ValueError("Duplicate parent-consistency teacher target")
                    teacher_targets[sample_id] = target
                    teacher_manifest.append(
                        {
                            "sample_id": sample_id,
                            "answer_mode": sample.answer_mode,
                            "answer_tokens_including_eos": int(target.gold_ids.numel()),
                            "support_ids_sha256": tensor_sha(target.support_ids),
                            "category_probabilities_sha256": tensor_sha(
                                target.category_probabilities
                            ),
                        }
                    )
                    del teacher_output, target, batch
            if teacher_rng_before != rng_audit():
                raise RuntimeError("Deterministic parent teacher cache consumed RNG")
            expected_mode_counts = Counter(
                records["fit"][index]["sample"].answer_mode
                for index in order
                if records["fit"][index]["sample"].answer_mode in CONSISTENCY_MODES
            )
            if (
                len(teacher_targets) != sum(expected_mode_counts.values())
                or dict(expected_mode_counts) != config["parent_teacher_sample_counts"]
            ):
                raise ValueError("Generation/choice teacher target coverage changed")
            write_json(
                out / f"{arm}_parent_teacher_manifest.json",
                {
                    "teacher": config["answer_parent_consistency"]["teacher"],
                    "top_k": DISTILLATION_TOP_K,
                    "mode_weights": dict(CONSISTENCY_WEIGHTS),
                    "sample_count": len(teacher_targets),
                    "sample_counts_by_mode": dict(sorted(expected_mode_counts.items())),
                    "rng_unchanged": True,
                    "rows": teacher_manifest,
                },
            )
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
                        parent_token_kl = None
                        if sample.answer_mode in CONSISTENCY_MODES:
                            teacher = teacher_to_device(teacher_targets[sample.stage2.sample_id])
                            parent_token_kl, per_sample_kl, token_kl = (
                                answer_token_logit_distillation(
                                    output["answer_logits"], output["answer_labels"], teacher
                                )
                            )
                            if (
                                len(per_sample_kl) != 1
                                or not torch.allclose(parent_token_kl, per_sample_kl[0])
                                or token_kl.numel() != teacher.gold_ids.numel()
                            ):
                                raise ValueError("Parent-token KL reduction changed")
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
                            parent_token_kl=parent_token_kl,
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
                    del output, parts, loss, ranking, parent_token_kl
                    if sample.answer_mode in CONSISTENCY_MODES:
                        del teacher, per_sample_kl, token_kl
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
                            "Historical-Train monitor selected horizon128 replication; "
                            "not deployable",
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
                    "scope": "Train-only horizon128 final state, not deployable",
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
                "status": "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_COMPLETED",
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
                "status": "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_COMPLETED",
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
