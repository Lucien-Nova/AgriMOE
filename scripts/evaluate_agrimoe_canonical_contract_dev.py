#!/usr/bin/env python3
"""Run the one-shot fixed canonical Development contract for AgriMoE.

The default ``validate`` mode is deliberately model- and forward-free.  ``run`` handles
one arm per process; ``assemble`` only joins the three already-written arm reports.  This
is a Development protocol, not an independent confirmation or a Test evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import fcntl
import os
import sys
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

# This checkout intentionally keeps ``scripts`` as a source directory, while some
# environments also ship an unrelated site-package with that name.  Make this CLI
# import its audited local helpers when run directly or by an isolated test loader.
ROOT = Path(__file__).resolve().parents[1]
local_scripts = ROOT / "scripts"
installed_scripts = sys.modules.get("scripts")
if installed_scripts is None or not any(
    Path(path).resolve() == local_scripts for path in getattr(installed_scripts, "__path__", ())
):
    local_package = types.ModuleType("scripts")
    local_package.__path__ = [str(local_scripts)]
    sys.modules["scripts"] = local_package

from scripts import run_gpu2_shared_agrimoe_v2 as resources
from scripts import tune_agrimoe_public_routes_micro2 as profile
from scripts.prepare_w35_candidate_head_pilot import digest

ROOT = profile.pilot.ROOT
ARMS = profile.pilot.ARMS
CONFIG_REL = Path("configs/development/agrimoe_public_routes_dev_20261010_v3.json")
CONFIG_SHA256 = "230891d5328b0c7008fe414f762ce6f51397480d024d6ecc1a711d0826ae0a6b"
GPU2_UUID = "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0"
BASELINE_REL = Path("outputs/agrimoe_public_routes_dev_20261010_v3")
PROBE_REPORT_REL = Path("outputs/agrimoe_train_contract_probe_20261010_v2/report.json")
PROBE_REPORT_SHA256 = "887fe0e8cfe767b398696f5ca6dbae444deabe3d7f233748b6c3f2ff10e7278d"
# The baseline is a sealed source artifact for this interface.  It is not re-scored here.
BASELINE_SUMMARY_SHA256 = {
    "dense": "8b4cb3f488f62ccee90b4d9af12364d8e8710d2d5853de89b5503d966c137d6f",
    "token_moe": "d764b886ba82668a180a72a5d1abcde975fde53b49637e580d51378ef769fa7a",
    "public_semantic_moe": "1a0a262f2df7fdcd44149d1f4bc0431537d303e019865391828a192bf612930d",
}
BASELINE_CHECKPOINT_SHA256 = {
    "dense": "931313b57b3d376a2dab3414a9a00f30dc9dff695621ead54939f7b178b91d1a",
    "token_moe": "88944c9fcf02e2eb28dfacc8abc9baa9ed5a5c213265608fa349728382384476",
    "public_semantic_moe": "d0a893e7d639307761f0795df638ea4546d0bc01c9d0f839af59d3286faecc64",
}
RESOURCE_CONTRACT = {
    "gpu_uuid": GPU2_UUID,
    "memory_fraction": 0.25,
    "load_min_free_mib": 14000,
    "resident_min_free_mib": 6000,
    "approved_owner_uids": [],
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def checked(path: Path, expected_sha256: str) -> Path:
    path = path if path.is_absolute() else ROOT / path
    require(path.is_file() and not path.is_symlink(), f"missing or symlinked artifact: {path}")
    require(digest(path) == expected_sha256, f"SHA-256 mismatch: {path}")
    return path


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def sample_identity(sample: Any) -> str:
    return sha256_text(sample.stage2.sample_id)


def implementation_pin(config: dict[str, Any]) -> list[dict[str, str]]:
    """Pin the helper/source code used by the canonical worker, not a source snapshot."""

    relative = [
        Path("scripts/evaluate_agrimoe_canonical_contract_dev.py"),
        Path("scripts/diagnose_agrimoe_train_contract.py"),
        Path("scripts/run_gpu2_shared_agrimoe_v2.py"),
        Path("scripts/run_gpu2_shared_agrimoe.py"),
        Path("scripts/tune_agrimoe_adaptation_warmup_dev_v2.py"),
        Path("scripts/tune_agrimoe_public_routes_dev.py"),
        Path("scripts/tune_agrimoe_public_routes_micro2.py"),
        Path("scripts/agrimoe_development_repair.py"),
        Path("scripts/native_streaming_frozen_guard.py"),
        Path("scripts/tune_agrimoe_adaptation_warmup_dev.py"),
        Path("scripts/run_agrimoe_track_b.py"),
        Path("agrimoe/trainers/vision_language_trainer.py"),
        Path("agrimoe/evaluation/formal_vlm.py"),
    ]
    result = []
    for path in relative:
        absolute = checked(path, digest(ROOT / path))
        result.append({"path": str(path), "sha256": digest(absolute)})
    for arm in ARMS:
        relative_checkpoint = (
            Path(config["output_dir"]).relative_to(ROOT) / arm / "checkpoint_pilot.pt"
        )
        absolute = checked(relative_checkpoint, BASELINE_CHECKPOINT_SHA256[arm])
        result.append({"path": str(relative_checkpoint), "sha256": digest(absolute)})
    return result


def set_eval_capacity_factor(model: Any, arm: str) -> float | None:
    """Apply the eval-only MoE capacity fix after the registered arm configuration."""

    if arm == "dense":
        return None
    from dataclasses import replace

    controller = getattr(model, "moe_controller", None)
    require(controller is not None and controller.layers, "MoE eval capacity requires controller")
    for layer in controller.layers:
        config = getattr(layer, "config", None)
        require(config is not None, "MoE layer config missing")
        updated = replace(config, capacity_factor=2.0)
        layer.config = updated
        layer.router.config = updated
    return 2.0


def expected_groups(samples: Iterable[Any]) -> dict[str, int]:
    groups: dict[str, int] = defaultdict(int)
    for sample in samples:
        dataset = sample.stage2.sample_id.split("::", 1)[0]
        groups[f"{dataset}::task_{int(sample.stage2.semantics.task_id)}"] += 1
    return dict(sorted(groups.items()))


def _validate_summary_shape(summary: dict[str, Any], arm: str, groups: dict[str, int]) -> None:
    calibration = summary.get("calibration")
    require(summary.get("arm") == arm, f"baseline arm mismatch: {arm}")
    require(isinstance(calibration, dict), f"baseline calibration missing: {arm}")
    require(calibration.get("diagnostic_only") is True, f"baseline is not diagnostic-only: {arm}")
    require(calibration.get("count") == 256, f"baseline count is not 256: {arm}")
    actual = calibration.get("groups")
    require(
        isinstance(actual, dict) and set(actual) == set(groups),
        f"baseline cohort groups differ: {arm}",
    )
    require(
        {key: value.get("count") for key, value in actual.items()} == groups,
        f"baseline cohort counts differ: {arm}",
    )
    forbidden = {"records", "predictions", "references", "raw_predictions", "raw_references"}
    require(not forbidden.intersection(calibration), f"baseline contains raw row data: {arm}")


def validate_baseline(
    config: dict[str, Any], groups: dict[str, int] | None = None
) -> dict[str, Any]:
    """Verify the old raw-right summary identity without opening prediction/reference rows."""

    root = ROOT / BASELINE_REL
    registration = checked(root / "registration.json", CONFIG_SHA256)
    registered = json.loads(registration.read_text())
    require(registered == config, "raw-right baseline registration differs from science config")
    if groups is None:
        groups = {
            "cddm::task_0": 22,
            "cddm::task_1": 22,
            "cddm::task_2": 22,
            "cddm::task_3": 22,
            "cddm::task_4": 21,
            "cddm::task_5": 21,
            "plantexpertvqa::task_0": 21,
            "plantexpertvqa::task_1": 21,
            "plantexpertvqa::task_2": 21,
            "plantexpertvqa::task_3": 21,
            "plantexpertvqa::task_4": 21,
            "plantexpertvqa::task_5": 21,
        }
    result = {}
    for arm in ARMS:
        summary_path = checked(root / arm / "summary.json", BASELINE_SUMMARY_SHA256[arm])
        checkpoint_path = checked(
            root / arm / "checkpoint_pilot.pt", BASELINE_CHECKPOINT_SHA256[arm]
        )
        summary = json.loads(summary_path.read_text())
        _validate_summary_shape(summary, arm, groups)
        result[arm] = {
            "summary_path": str(summary_path.relative_to(ROOT)),
            "summary_sha256": digest(summary_path),
            "checkpoint_path": str(checkpoint_path.relative_to(ROOT)),
            "checkpoint_sha256": digest(checkpoint_path),
            "cohort_count": 256,
            "cohort_group_counts": groups,
            "metric": "historical raw-right answer_token_f1 summary; fixed baseline only",
        }
    return result


def validate_probe_report() -> dict[str, str]:
    path = checked(PROBE_REPORT_REL, PROBE_REPORT_SHA256)
    report = json.loads(path.read_text())
    require(report.get("status") == "TRAIN_CONTRACT_PROBE_COMPLETE", "wrong Train probe report")
    require(
        report.get("sample_count") == 96
        and report.get("optimizer_updates") == 0
        and report.get("calibration_forwards") == 0
        and report.get("test_forwards") == 0
        and report.get("independent_confirmation") is False
        and report.get("promote") is False,
        "Train probe is not a fixed non-promoting diagnostic",
    )
    return {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}


def load_fixed_registration(
    config_path: Path, config_sha256: str, *, verify_data: bool = False
) -> tuple[dict[str, Any], dict[str, Path], dict[str, Any]]:
    config_path = config_path.absolute()
    require(config_path == ROOT / CONFIG_REL, "only the fixed canonical science config is allowed")
    checked(config_path, config_sha256)
    config = json.loads(config_path.read_text())
    with profile.micro2_profile() as runner:
        runner.validate_registration(config, ROOT / config["output_dir"], GPU2_UUID)
        paths, _, data = runner.checked_inputs(config, verify_data=verify_data)
    require(config["budget"]["calibration_per_arm"] == 256, "canonical calibration count drift")
    require(config["noise"] == 0.0, "canonical route noise must be zero")
    return config, paths, data


def validate_contract(
    config_path: Path,
    config_sha256: str,
    *,
    verify_data: bool = False,
    baseline_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate all fixed identities without model construction or forward calls."""

    if baseline_dir is not None:
        require(baseline_dir.absolute() == ROOT / BASELINE_REL, "baseline path is fixed")
    config, paths, data = load_fixed_registration(
        config_path, config_sha256, verify_data=verify_data
    )
    if verify_data:
        calibration = data["calibration"]
        require(len(calibration) == 256, "verified calibration cohort is not 256")
        ids = [sample_identity(sample) for sample in calibration]
        require(ids == config["calibration_id_sha256"], "verified calibration order/hash differs")
        groups = expected_groups(calibration)
    else:
        groups = None
    baseline = validate_baseline(config, groups)
    probe = validate_probe_report()
    require(
        len(config["calibration_id_sha256"]) == 256, "registered calibration identity count drift"
    )
    return {
        "status": "AGRIMOE_CANONICAL_CONTRACT_DEV_VALIDATED_NO_MODEL_FORWARD",
        "config": {"path": str(config_path.relative_to(ROOT)), "sha256": config_sha256},
        "calibration_count": 256,
        "calibration_verified": verify_data,
        "baseline": baseline,
        "train_contract_probe": probe,
        "oracle_train_probe_used_for_promotion": False,
        "formal_test_used": False,
        "plantdoc400_raw_references_read": False,
        "independent_confirmation": False,
        "promote": False,
        "paths_checked": sorted(
            str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            for path in paths.values()
        ),
    }


def score_output(sample: Any, prediction: str) -> dict[str, Any]:
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer, parse_prediction
    from agrimoe.trainers.vision_language_trainer import answer_token_f1

    args = {
        "answer_mode": sample.answer_mode,
        "valid_letters": sample.valid_letters,
        "options": sample.options,
    }
    parsed = parse_prediction(prediction, **args)
    reference = parse_prediction(sample.answer, **args)
    return {
        "id_sha256": sample_identity(sample),
        "dataset": sample.stage2.sample_id.split("::", 1)[0],
        "task": int(sample.stage2.semantics.task_id),
        "answer_mode": sample.answer_mode,
        "numeric_f1": float(answer_token_f1(prediction, sample.answer)),
        "parsedcorrect": bool(reference) and parsed == reference,
        "parsefail": not bool(parsed),
        "predwords": len(normalize_vqa_answer(prediction).split()),
        "prediction_sha256": sha256_text(prediction),
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    require(len(records) == 256, "canonical arm must have exactly 256 records")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    require(len({r["id_sha256"] for r in records}) == 256, "canonical IDs duplicated")
    for record in records:
        require(
            math.isfinite(record["numeric_f1"]) and 0 <= record["numeric_f1"] <= 1,
            "invalid canonical numeric F1",
        )
        require(
            "reference" not in record and "prediction" not in record, "raw text in canonical report"
        )
        grouped[f'{record["dataset"]}::task_{record["task"]}'].append(record)
    groups = {}
    for key, values in sorted(grouped.items()):
        groups[key] = {
            "count": len(values),
            "answer_token_f1": sum(v["numeric_f1"] for v in values) / len(values),
            "parsedcorrect": sum(bool(v["parsedcorrect"]) for v in values) / len(values),
            "parsefail": sum(bool(v["parsefail"]) for v in values) / len(values),
            "predwords": sum(v["predwords"] for v in values) / len(values),
        }
    require(groups, "canonical result has no task groups")
    return {
        "count": len(records),
        "groups": groups,
        "macro_dataset_task_answer_token_f1": sum(
            value["answer_token_f1"] for value in groups.values()
        )
        / len(groups),
        "micro": {
            metric: sum(float(record[metric]) for record in records) / len(records)
            for metric in ("numeric_f1", "parsedcorrect", "parsefail", "predwords")
        },
    }


def _delta(summary: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    new_groups = summary["groups"]
    old_groups = baseline["groups"]
    require(set(new_groups) == set(old_groups), "canonical/baseline task groups differ")
    require(
        {k: v["count"] for k, v in new_groups.items()}
        == {k: v["count"] for k, v in old_groups.items()},
        "canonical/baseline task counts differ",
    )
    task = {
        key: new_groups[key]["answer_token_f1"] - old_groups[key]["token_f1"]
        for key in sorted(new_groups)
    }
    macro = summary["macro_dataset_task_answer_token_f1"] - baseline["macro_dataset_task_token_f1"]
    return {
        "macro_answer_token_f1_delta": macro,
        "task_answer_token_f1_delta": task,
        "minimum_task_delta": min(task.values()),
        "screen_pass": macro >= 0.02 and min(task.values()) >= -0.02,
        "paired_ci": None,
    }


def compare_canonical(
    arm_reports: dict[str, dict[str, Any]], baseline: dict[str, Any]
) -> dict[str, Any]:
    summaries = {arm: report["summary"] for arm, report in arm_reports.items()}
    old = {}
    for arm, item in baseline.items():
        old[arm] = json.loads((ROOT / item["summary_path"]).read_text())["calibration"]
    vs_rawright = {arm: _delta(summaries[arm], old[arm]) for arm in ARMS}
    independent = {}
    public = summaries["public_semantic_moe"]
    for control in ("dense", "token_moe"):
        task = {
            key: public["groups"][key]["answer_token_f1"]
            - summaries[control]["groups"][key]["answer_token_f1"]
            for key in public["groups"]
        }
        macro = (
            public["macro_dataset_task_answer_token_f1"]
            - summaries[control]["macro_dataset_task_answer_token_f1"]
        )
        independent[control] = {
            "macro_answer_token_f1_delta": macro,
            "task_answer_token_f1_delta": task,
            "minimum_task_delta": min(task.values()),
            "screen_pass": macro >= 0.02 and min(task.values()) >= -0.02,
            "paired_ci": None,
        }
    from agrimoe.evaluation.formal_vlm import paired_stratified_bootstrap, holm_bonferroni

    def paired_rows(arm):
        return [
            {
                "sample_id": r["id_sha256"],
                "dataset": r["dataset"],
                "task_category": str(r["task"]),
                "numeric_f1": r["numeric_f1"],
            }
            for r in arm_reports[arm]["records"]
        ]

    for control in ("dense", "token_moe"):
        independent[control]["paired_ci"] = paired_stratified_bootstrap(
            paired_rows("public_semantic_moe"),
            paired_rows(control),
            metric="numeric_f1",
            repeats=2000,
            seed=20261011,
        )
    holm = holm_bonferroni(
        {control: value["paired_ci"]["two_sided_p"] for control, value in independent.items()}
    )
    for control in independent:
        independent[control]["holm"] = holm[control]
    return {
        "status": "AGRIMOE_CANONICAL_CONTRACT_DEV_COMPLETE",
        "canonical_arm_count": 3,
        "canonical_generations_per_arm": 256,
        "generations_per_arm_are_one_fixed_plan": True,
        "vs_own_rawright": vs_rawright,
        "public_vs_canonical_controls": independent,
        "screening_rule": {
            "macro_gain_minimum": 0.02,
            "task_delta_minimum": -0.02,
            "promote": False,
            "paired_ci": "old raw-right unavailable; canonical controls only, conditional on frozen weights",
        },
        "optimizer_updates": 0,
        "train_updates": 0,
        "formal_test_used": False,
        "independent_confirmation": False,
        "oracle_train_probe_used_for_promotion": False,
        "promote": False,
    }


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _registration(
    config: dict[str, Any], output: Path, baseline: dict[str, Any], probe: dict[str, str]
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": "AGRIMOE_CANONICAL_CONTRACT_DEV_REGISTERED",
        "protocol": "fixed_canonical_public_semantics_formal_prompt_leftpad",
        "scientific_source": {"path": str(CONFIG_REL), "sha256": CONFIG_SHA256},
        "output_dir": str(output),
        "arms": list(ARMS),
        "calibration_count_per_arm": 256,
        "calibration_id_sha256": config["calibration_id_sha256"],
        "baseline_rawright": baseline,
        "train_contract_probe": probe,
        "implementation": implementation_pin(config),
        "canonical_factors": [
            "public_semantics",
            "schemaformat_build_formal_prompt",
            "leftpad_generation_repair",
            "eval_no_drop_capacity_factor_2_for_moe_only",
        ],
        "fixed_plan": {
            "sanitize_sample_format_question": True,
            "eval_capacity_factor": 2.0,
            "eval_capacity_factor_applies_to": ["token_moe", "public_semantic_moe"],
            "training_capacity_factor_changed": False,
            "build_formal_prompt": True,
            "install_generation_repair_leftpad": True,
            "noise": 0.0,
            "model_eval": True,
            "requires_grad": False,
            "one_arm_per_process": True,
            "canonical_paired_bootstrap_repeats": 2000,
            "canonical_paired_bootstrap_seed": 20261011,
            "canonical_holm_family_size": 2,
            "optimizer_updates": 0,
        },
        "resource": dict(RESOURCE_CONTRACT),
        "formal_test_used": False,
        "independent_confirmation": False,
        "promote": False,
    }


def run_arm(
    config: dict[str, Any], paths: dict[str, Path], selected: list[Any], arm: str, output: Path
) -> None:
    """Run one arm only.  The caller must launch this function in a fresh process."""

    import gc
    from argparse import Namespace

    import torch
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from scripts import run_agrimoe_track_b as model_api
    from scripts import tune_agrimoe_adaptation_warmup_dev as parent_api
    from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
    from scripts.evaluate_agrimoe_track_b_calibration import TaskBatchSampler
    from scripts.native_streaming_frozen_guard import FrozenStreamingGuard

    require(arm in ARMS, f"unknown arm: {arm}")
    resource = dict(RESOURCE_CONTRACT)
    resources.check_resources(resource)
    torch.cuda.set_per_process_memory_fraction(resource["memory_fraction"])
    model_api.seed_everything(profile.pilot.SEED)
    device = torch.device("cuda:0")
    model = model_api.build_model(
        Namespace(
            **{
                key: paths[key]
                for key in ("qwen_model", "query_config", "moe_config", "concept_vocabulary")
            }
        ),
        ConceptVocabulary.load(paths["concept_vocabulary"]),
        device,
    )
    names, common = profile.pilot._load_parent_and_restore(
        model, parent_api.load_epoch1(paths["checkpoint"])
    )
    if arm == "dense":
        profile.pilot.unwrap_dense(model, common)
    profile.pilot.configure_arm(model, arm, 32)
    eval_capacity_factor = set_eval_capacity_factor(model, arm)
    _, active = profile.pilot.parameter_groups(model, names, arm)
    pilot_path = Path(config["output_dir"]) / arm / "checkpoint_pilot.pt"
    pilot = torch.load(
        checked(pilot_path, BASELINE_CHECKPOINT_SHA256[arm]), map_location="cpu", weights_only=True
    )
    expected = {name for values in active.values() for name in values}
    require(
        pilot.get("arm") == arm and pilot.get("pilot_updates") == 32,
        "pilot checkpoint metadata drift",
    )
    tensors = pilot.get("trainable_model")
    require(
        isinstance(tensors, dict) and set(tensors) == expected, "pilot active tensor topology drift"
    )
    current = model.state_dict()
    for name, tensor in tensors.items():
        require(
            name in current
            and current[name].shape == tensor.shape
            and current[name].dtype == tensor.dtype,
            f"pilot tensor schema drift: {name}",
        )
        require(bool(torch.isfinite(tensor).all()), f"pilot tensor is non-finite: {name}")
    result = model.load_state_dict(tensors, strict=False)
    require(
        not result.unexpected_keys and not (set(result.missing_keys) & expected),
        "inexact pilot restore",
    )
    model.requires_grad_(False).eval()
    guard = FrozenStreamingGuard(model)
    before = guard.check(full=True)
    reference_fp = json.loads(checked(PROBE_REPORT_REL, PROBE_REPORT_SHA256).read_text())[
        "results"
    ][arm]["weight_fingerprint_sha256"]
    require(before == reference_fp, "canonical weights differ from completed Train probe")
    install_generation_repair(model)
    samples = [sanitize_sample(sample, format_question=True) for sample in selected]
    collator = VisionLanguageCollator(ConceptVocabulary.load(paths["concept_vocabulary"]))
    records: list[dict[str, Any] | None] = [None] * len(samples)
    with torch.no_grad():
        for indices in TaskBatchSampler(samples, 4):
            resources.check_resources(resource, resident=True)
            subset = [samples[index] for index in indices]
            predictions = model.generate(
                collator(subset).to(device), max_new_tokens=96, min_new_tokens=2
            )
            require(len(predictions) == len(indices), "canonical generation count drift")
            for index, prediction, sample in zip(indices, predictions, subset):
                records[index] = score_output(sample, prediction)
    after = guard.check(full=True)
    require(before == after, "frozen parameter byte fingerprint changed")
    final_records = [record for record in records if record is not None]
    require(len(final_records) == 256, "canonical record count drift")
    report = {
        "status": "AGRIMOE_CANONICAL_ARM_COMPLETE",
        "protocol_sha256": digest(output / "registration.json"),
        "scope": "fixed canonical Development only",
        "arm": arm,
        "records": final_records,
        "summary": summarize(final_records),
        "eval_capacity_factor": eval_capacity_factor,
        "weight_fingerprint_sha256": before,
        "weight_fingerprint_after_sha256": after,
        "optimizer_updates": 0,
        "train_updates": 0,
        "formal_test_used": False,
        "oracle_train_probe_used_for_promotion": False,
        "promote": False,
    }
    _atomic_json(output / arm / "canonical.json", report)
    del model, guard, current, tensors, result
    gc.collect()
    torch.cuda.empty_cache()


def assemble(output: Path, baseline: dict[str, Any], canonical_ids: list[str]) -> dict[str, Any]:
    reports = {}
    for arm in ARMS:
        path = output / arm / "canonical.json"
        require(path.is_file() and not path.is_symlink(), f"missing canonical arm report: {arm}")
        report = json.loads(path.read_text())
        require(report.get("status") == "AGRIMOE_CANONICAL_ARM_COMPLETE", f"bad arm report: {arm}")
        records = report.get("records")
        require(
            isinstance(records, list) and [row["id_sha256"] for row in records] == canonical_ids,
            f"arm identity/order mismatch: {arm}",
        )
        require(report.get("summary") == summarize(records), f"arm summary mismatch: {arm}")
        require(
            report.get("optimizer_updates") == 0 and report.get("promote") is False,
            f"arm promotion/update metadata drift: {arm}",
        )
        require(
            report.get("arm") == arm
            and report.get("protocol_sha256") == digest(output / "registration.json"),
            "canonical arm/protocol binding differs",
        )
        require(
            report.get("weight_fingerprint_sha256")
            == report.get("weight_fingerprint_after_sha256"),
            "canonical frozen fingerprint differs",
        )
        expected_fp = json.loads(checked(PROBE_REPORT_REL, PROBE_REPORT_SHA256).read_text())[
            "results"
        ][arm]["weight_fingerprint_sha256"]
        require(
            report.get("weight_fingerprint_sha256") == expected_fp,
            "canonical checkpoint fingerprint differs",
        )
        require(
            report.get("eval_capacity_factor") == (None if arm == "dense" else 2.0),
            "canonical eval capacity differs",
        )
        reports[arm] = report
    result = compare_canonical(reports, baseline)
    _atomic_json(output / "comparison.json", result)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate", "run", "assemble"), default="validate")
    parser.add_argument("--config", type=Path, default=ROOT / CONFIG_REL)
    parser.add_argument("--config-sha256", default=CONFIG_SHA256)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--verify-data", action="store_true")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--gpu-uuid", default=GPU2_UUID)
    parser.add_argument("--authorize-gpu-uuid")
    return parser.parse_args(argv)


def validate_protocol(path, sha, config, output, validation):
    protocol = json.loads(checked(path, sha).read_text())
    resource = protocol.get("resource", {})
    require(
        resource.get("gpu_uuid") == GPU2_UUID
        and resource.get("memory_fraction") == 0.25
        and resource.get("load_min_free_mib") == 14000
        and resource.get("resident_min_free_mib") == 6000
        and isinstance(resource.get("approved_owner_uids"), list)
        and bool(resource["approved_owner_uids"])
        and all(type(v) is int and v >= 0 for v in resource["approved_owner_uids"]),
        "registered canonical shared resource policy differs",
    )
    expected = _registration(
        config, output, validation["baseline"], validation["train_contract_probe"]
    )
    expected["resource"] = resource
    require(protocol == expected, "fixed canonical protocol/code/plan identity differs")
    return protocol


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    require(args.gpu_uuid == GPU2_UUID, "fixed shared GPU2 UUID required")
    require(
        args.output_dir.absolute().parent == ROOT / "outputs",
        "output must be a direct outputs child",
    )
    require(
        args.output_dir.name.startswith("agrimoe_canonical_contract_dev_"),
        "output name is not canonical-contract scoped",
    )
    validation = validate_contract(args.config, args.config_sha256, verify_data=args.verify_data)
    require(
        (args.protocol is None) == (args.protocol_sha256 is None),
        "protocol path and SHA supplied together",
    )
    protocol = None
    if args.protocol is not None:
        config, _, _ = load_fixed_registration(args.config, args.config_sha256, verify_data=False)
        protocol = validate_protocol(
            args.protocol, args.protocol_sha256, config, args.output_dir.absolute(), validation
        )
    if args.mode == "validate":
        print(json.dumps(validation, indent=2, ensure_ascii=False))
        return
    require(protocol is not None, "run/assemble requires a pre-registered canonical protocol")
    global RESOURCE_CONTRACT
    RESOURCE_CONTRACT = protocol["resource"]
    if args.mode == "run":
        require(args.arm is not None, "run requires exactly one --arm")
        require(
            args.authorize_gpu_uuid == args.gpu_uuid, "run requires explicit GPU UUID authorization"
        )
        require(
            os.environ.get("CUDA_VISIBLE_DEVICES") == args.gpu_uuid,
            "run requires CUDA_VISIBLE_DEVICES=GPU2 UUID",
        )
        config, paths, data = load_fixed_registration(
            args.config, args.config_sha256, verify_data=True
        )
        selected = data["calibration"]
        require(len(selected) == 256, "canonical calibration cohort is not 256")
        output = args.output_dir.absolute()
        if output.exists():
            registration_path = output / "registration.json"
            require(registration_path.is_file(), "existing output lacks registration")
            require(
                json.loads(registration_path.read_text()) == protocol,
                "output registration mismatch",
            )
        else:
            output.mkdir()
            _atomic_json(output / "registration.json", protocol)
        arm_dir = output / args.arm
        require(not arm_dir.exists(), "canonical arm already exists; no rerun is allowed")
        resources.check_resources(RESOURCE_CONTRACT)
        with (output / f".{args.arm}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            arm_dir.mkdir()
            # One model per child process; never reuse a completed condition.
            run_arm(config, paths, selected, args.arm, output)
        print(f"AGRIMOE_CANONICAL_ARM_COMPLETE {args.arm}", flush=True)
        return
    output = args.output_dir.absolute()
    require(output.is_dir(), "assemble requires an existing canonical output")
    config, _, _ = load_fixed_registration(args.config, args.config_sha256, verify_data=False)
    baseline = validate_baseline(config)
    # Attach the fixed ordered identities without storing sample text/reference data.
    result = assemble(output, baseline, config["calibration_id_sha256"])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
