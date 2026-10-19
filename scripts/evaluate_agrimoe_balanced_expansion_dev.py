"""Frozen 104-sample Development comparison; validate never builds a model."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

# Direct CLI execution must not resolve an unrelated site-packages/scripts package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if "scripts" not in sys.modules or str(ROOT / "scripts") not in getattr(
    sys.modules["scripts"], "__path__", []
):
    package = types.ModuleType("scripts")
    package.__path__ = [str(ROOT / "scripts")]
    sys.modules["scripts"] = package

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import diagnose_agrimoe_moe_residual_ablation as cohort
from scripts import evaluate_agrimoe_canonical_contract_dev as canonical
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import tune_agrimoe_public_routes_dev as routes
from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
from scripts.run_agrimoe_track_b import build_model
from scripts.tune_agrimoe_balanced_expansion_dev import ARMS, compatible_task_sample

DEFAULT_EVALUATION_CONFIG = (
    ROOT / "configs/development/agrimoe_balanced_expansion_evaluation_20261012_v1.json"
)
SCIENCE_SHA256 = "6aea322cebf9c8a2ed60b5753cf86f5415621c846894c12ee994abc8bf7470a3"
CHECKPOINT_SHA256 = {
    ARMS[0]: "8cae6e4478768f2467a840c5462fee78cc5b72d7c6859b1dbb5bb51dedbb8f26",
    ARMS[1]: "1fd459819d6ef8f4954a4f0406cadd913264695bc1f10eaf5f91b25d0611e68e",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def checked(spec: dict[str, Any]) -> Path:
    path = (ROOT / spec["path"]).resolve()
    require(sha256_file(path) == spec["sha256"], f"SHA-256 mismatch: {path}")
    return path


def freeze_json(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        require(json.loads(path.read_text()) == value, f"frozen artifact differs: {path}")
    else:
        atomic_write_json(path, value)


def load_registration(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    registration = json.loads(path.read_text())
    require(registration["status"] == "BALANCED_EXPANSION_DEVELOPMENT_EVALUATION_REGISTERED",
            "evaluation is not registered")
    require(registration["science_config"]["sha256"] == SCIENCE_SHA256, "science binding drift")
    science = json.loads(checked(registration["science_config"]).read_text())
    checked(registration["compatibility_amendment"])
    require(registration["cohort"]["partition"] == "development"
            and registration["cohort"]["expected_samples"] == 104
            and registration["cohort"]["seed"] == 20260920
            and registration["cohort"]["samples_per_stratum"] == 4, "cohort drift")
    inference = registration["inference"]
    require(inference["batch_size"] == 2 and inference["eval_capacity_factor"] == 2.0
            and inference["unsupported_task_id_policy_both_arms"] == "unsupported_as_missing_no_alias",
            "inference contract drift")
    scoring = registration["scoring"]
    require(scoring["primary"] == "macro_dataset_task_token_f1_all_answer_modes"
            and scoring["bootstrap_repeats"] == 2000
            and scoring["bootstrap_seed"] == 20261013
            and scoring["bootstrap_strata"] == ["dataset", "task_category"], "scoring drift")
    require(registration["optimizer_updates"] == registration["formal_test_forwards"]
            == registration["plantdoc_confirmation_forwards"] == 0
            and registration["automatic_extra_training"] is False, "boundary drift")
    require(set(registration["checkpoints"]) == set(ARMS), "checkpoint arms drift")
    for arm in ARMS:
        spec = registration["checkpoints"][arm]
        require(spec["sha256"] == CHECKPOINT_SHA256[arm], "registered checkpoint binding drift")
        payload = torch.load(checked(spec), map_location="cpu", weights_only=False)
        require(payload["arm"] == arm and payload["config_sha256"] == SCIENCE_SHA256
                and payload["pilot_updates"] == 32 and payload["seed"] == science["seed"],
                "checkpoint payload binding drift")
        require(bool(payload["trainable_model"]), "empty checkpoint")
    return registration, science


def prepare(path: Path, *, require_existing: bool = False) -> tuple[Any, ...]:
    registration, science = load_registration(path)
    output = ROOT / registration["output_dir"]
    require(output.resolve() == ROOT / "outputs/agrimoe_balanced_expansion_development_20261012_v1",
            "output binding drift")
    if (output / "result.json").exists():
        raise FileExistsError("result.json already exists; refusing to overwrite predictions")
    if require_existing:
        require((output / "selection.json").exists() and (output / "prepare.json").exists(),
                "run requires CPU validate first")
    config = json.loads(cohort.DEFAULT_CONFIG.read_text())
    protocol, training_audit = cohort._training_lineage(config)
    spectral = common.verify_spectral_sources(
        Path(training_audit["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, loader_audit = common.load_development_data(protocol, spectral)
    contracts, source_audit = common.resolve_contracts(
        samples, metadata,
        Path(training_audit["training_inputs"]["resolved_records_index"]["path"]),
    )
    indices, counts = cohort.select_stratified_indices(
        samples, metadata, contracts, samples_per_stratum=4, seed=20260920
    )
    samples, metadata, contracts = (
        [values[index] for index in indices] for values in (samples, metadata, contracts)
    )
    ids = [str(sample.stage2.sample_id) for sample in samples]
    require(len(ids) == len(set(ids)) == 104, "Development cohort is not 104 unique samples")
    selection = {
        "partition": "development", "seed": 20260920, "samples_per_stratum": 4,
        "ordered_sample_ids": ids, "indices": indices, "stratum_counts": counts,
        "ordered_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
    }
    train_path = ROOT / science["outputs"]["data_dir"] / "selection.json"
    train = json.loads(train_path.read_text())
    require(train["partition"] == "train" and set(train["arms"]) == set(ARMS),
            "Train selection schema differs")
    overlaps = {
        arm: sorted(set(ids) & {entry["sample_id"] for entry in train["arms"][arm]})
        for arm in ARMS
    }
    require(not any(overlaps.values()), "Train/Development selected IDs overlap")
    leakage_path = checked(science["sources"]["fullscale_overlap_audit"])
    audit = {
        "evaluation_config": {"path": str(path.resolve()), "sha256": sha256_file(path)},
        "science_config": registration["science_config"],
        "compatibility_amendment": registration["compatibility_amendment"],
        "checkpoints": registration["checkpoints"],
        "lineage_config": {"path": str(cohort.DEFAULT_CONFIG),
                           "sha256": sha256_file(cohort.DEFAULT_CONFIG)},
        "training_lineage": training_audit, "loader": loader_audit,
        "contracts": source_audit, "spectral": spectral,
        "selection": selection,
        "train_selection": {"path": str(train_path), "sha256": sha256_file(train_path),
                            "overlapping_sample_ids": overlaps},
        "existing_visual_leakage_audit": {"path": str(leakage_path),
                                          "sha256": sha256_file(leakage_path)},
        "boundary": {"optimizer_updates": 0, "formal_test_forwards": 0,
                     "plantdoc_confirmation_forwards": 0,
                     "loading_caveat": "Mixed spectral caches may deserialize other partitions; "
                     "only Development references are indexed and forwarded."},
    }
    output.mkdir(parents=True, exist_ok=True)
    freeze_json(output / "selection.json", selection)
    freeze_json(output / "prepare.json", audit)
    samples = [compatible_task_sample(sanitize_sample(s, format_question=False)) for s in samples]
    return registration, science, output, samples, metadata, contracts, audit


def token_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def grouped(keys: tuple[str, ...]) -> dict[str, float]:
        groups: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            groups["::".join(str(row[key]) for key in keys)].append(float(row["token_f1"]))
        return {key: sum(values) / len(values) for key, values in sorted(groups.items())}

    require(bool(rows), "empty scores")
    task = grouped(("dataset", "task_category"))
    return {"macro_dataset_task_token_f1": sum(task.values()) / len(task),
            "dataset_task": task, "dataset": grouped(("dataset",)),
            "answer_mode": grouped(("answer_mode",))}


def compare(metrics: dict[str, Any], acceptance: dict[str, Any]) -> dict[str, Any]:
    baseline, candidate = [metrics[arm]["overall"]["per_sample"] for arm in ARMS]
    require(len({r["sample_id"] for r in baseline}) == len(baseline)
            and len({r["sample_id"] for r in candidate}) == len(candidate), "duplicate score IDs")
    left, right = token_summary(baseline), token_summary(candidate)
    bootstrap = common.paired_stratified_bootstrap(
        candidate, baseline, metric="token_f1", repeats=2000, seed=20261013,
        stratum_keys=("dataset", "task_category"),
    )
    require(all(key in bootstrap for key in ("ci95_lower", "ci95_upper", "two_sided_p")),
            "bootstrap CI schema differs")
    gain = right["macro_dataset_task_token_f1"] - left["macro_dataset_task_token_f1"]
    deltas = {}
    for key in ("dataset", "answer_mode"):
        require(left[key].keys() == right[key].keys(), f"paired {key} groups differ")
        deltas[key] = {name: right[key][name] - value for name, value in left[key].items()}
    checks = {
        "minimum_gain": gain >= acceptance["minimum_gain_vs_control"] - 1e-12,
        "ci_lower_positive": bootstrap["ci95_lower"] > acceptance["paired_bootstrap_ci_lower_must_exceed"],
        "cddm_plant_no_large_drop": all(
            deltas["dataset"][name] >= -acceptance["maximum_cddm_or_plantexpert_drop"] - 1e-12
            for name in ("CDDM", "PlantExpertVQA")
        ),
        "each_mode_no_large_drop": all(
            value >= -acceptance["maximum_answer_mode_drop"] - 1e-12
            for value in deltas["answer_mode"].values()
        ),
    }
    return {"primary": "macro_dataset_task_token_f1_all_answer_modes", "gain": gain,
            "bootstrap": bootstrap, "deltas": deltas, "checks": checks,
            "passed": all(checks.values())}


def gpu_guard(inference: dict[str, Any], device: str) -> None:
    require(device == "cuda:0", "run requires UUID-mapped cuda:0")
    require(inference["shared_gpu_user_authorized"] is True
            and inference["foreign_processes_must_not_be_signaled"] is True,
            "shared GPU authorization missing")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == inference["gpu_uuid"],
            "CUDA_VISIBLE_DEVICES must equal registered GPU UUID")
    lines = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits",
    ], text=True).splitlines()
    matching = [line.split(",") for line in lines if line.split(",")[1].strip() == inference["gpu_uuid"]]
    require(len(matching) == 1, "registered GPU UUID not uniquely found")
    index, _, free = [value.strip() for value in matching[0]]
    require(int(index) == inference["physical_gpu"]
            and int(free) >= inference["minimum_free_memory_before_load_mib"],
            "GPU identity/free memory guard failed")
    require(0 < inference["memory_fraction"] <= 1, "invalid GPU memory fraction")
    torch.cuda.set_per_process_memory_fraction(inference["memory_fraction"], 0)


@torch.no_grad()
def run(path: Path, device: str) -> dict[str, Any]:
    registration, science, output, samples, metadata, contracts, audit = prepare(
        path, require_existing=True
    )
    vocabulary = ConceptVocabulary.load(ROOT / routes.FILES["concept_vocabulary"])
    run_config = json.loads(checked(science["parent"]["run_config"]).read_text())
    conditions, metrics = {}, {}
    for arm in ARMS:
        print(f"arm={arm} loading frozen checkpoint; Development samples=104 batch_size=2", flush=True)
        gpu_guard(registration["inference"], device)
        model = build_model(argparse.Namespace(
            qwen_model=Path(run_config["qwen_model"]),
            query_config=Path(run_config["query_config"]),
            moe_config=Path(run_config["moe_config"]),
        ), vocabulary, torch.device(device))
        payload = torch.load(checked(registration["checkpoints"][arm]),
                             map_location="cpu", weights_only=False)
        routes._load_parent_and_restore(model, payload)
        routes._replace_route_config(model, public=False)
        canonical.set_eval_capacity_factor(model, "token_moe")
        model.requires_grad_(False).eval()
        install_generation_repair(model)
        identity = tri.answer_evaluation_identity(
            protocol_sha256=audit["evaluation_config"]["sha256"], label=arm,
            model_sha256=registration["checkpoints"][arm]["sha256"],
            samples=samples, metadata=metadata, contracts=contracts, batch_size=2,
        )
        rows, routing, progress = tri.resumable_evaluate(
            model, samples, metadata, contracts, vocabulary, torch.device(device), 2,
            progress_path=output / f"{arm}.progress.pt", identity=identity,
            checkpoint_interval_batches=1, seed=20260920,
        )
        require([row["sample_id"] for row in rows] == audit["selection"]["ordered_sample_ids"],
                "prediction identities/order differ")
        metrics[arm] = common.grouped_metrics(rows)
        conditions[arm] = {
            "primary": token_summary(metrics[arm]["overall"]["per_sample"]),
            "secondary_mode_aware_primary": metrics[arm]["primary"],
            "predictions": rows, "routing": routing, "progress": progress,
        }
        del model, payload
        gc.collect()
        torch.cuda.empty_cache()
    result = {
        "status": "BALANCED_EXPANSION_DEVELOPMENT_COMPLETE", "sample_count": 104,
        "audit": audit, "conditions": conditions,
        "comparison": compare(metrics, science["acceptance"]),
        "caveat": "104-sample Development screening only; not independent Test evidence.",
    }
    if (output / "result.json").exists():
        raise FileExistsError("refusing to overwrite result.json")
    atomic_write_json(output / "result.json", result)
    comparison = result["comparison"]
    report = ["# Balanced expansion Development", "", result["caveat"], "",
              "| Arm | Macro dataset × task Token F1 (all modes) | Secondary mode-aware |",
              "|---|---:|---:|"]
    for arm in ARMS:
        item = conditions[arm]
        report.append(f"| {arm} | {item['primary']['macro_dataset_task_token_f1']:.6f} | "
                      f"{item['secondary_mode_aware_primary']['macro_dataset_task']:.6f} |")
    report.extend(["", f"Gain: {comparison['gain']:.6f}; "
                   f"95% CI: [{comparison['bootstrap']['ci95_lower']:.6f}, "
                   f"{comparison['bootstrap']['ci95_upper']:.6f}]; "
                   f"gate passed: {comparison['passed']}.", "",
                   "No optimizer updates; zero Test/PlantDoc forwards.",
                   audit["boundary"]["loading_caveat"]])
    (output / "report.md").write_text("\n".join(report) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate", "run"), required=True)
    parser.add_argument("--evaluation-config", type=Path, default=DEFAULT_EVALUATION_CONFIG)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.mode == "validate":
        require(args.device == "cpu", "validate is CPU only")
        prepared = prepare(args.evaluation_config.resolve())
        print(f"CPU validate PASS: 104 Development IDs frozen in {prepared[2]}")
    else:
        run(args.evaluation_config.resolve(), args.device)


if __name__ == "__main__":
    main()
