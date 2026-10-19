"""CPU-registered, replay-protected Development evaluation for AgriMoE.

This is intentionally a new entry point.  It reuses the sealed balanced evaluator's
pure scoring/gate functions, but never edits or imports its registration artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import gc
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Iterable

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if "scripts" not in sys.modules or str(ROOT / "scripts") not in getattr(sys.modules["scripts"], "__path__", []):
    package = types.ModuleType("scripts")
    package.__path__ = [str(ROOT / "scripts")]
    sys.modules["scripts"] = package

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def freeze_json(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        require(json.loads(path.read_text()) == value, f"frozen artifact differs: {path}")
    else:
        atomic_write_json(path, value)


ARMS = ("control_original_mix", "expanded_balanced_mix")

SCIENCE_CONFIG = ROOT / "configs/development/agrimoe_replay_protected_pilot_20261012_v1.json"
DEFAULT_EVALUATION_CONFIG = ROOT / "configs/development/agrimoe_replay_protected_development_20261012_v1.json"
AMENDMENT_CONFIG = ROOT / "configs/development/agrimoe_replay_protected_objective_amendment_20261012_v1.json"
SCIENCE_STATUS = "AGRIMOE_REPLAY_PROTECTED_PILOT_PREREGISTERED"
EVALUATION_STATUS = "REPLAY_PROTECTED_DEVELOPMENT_EVALUATION_REGISTERED"
SEED = 20261012
UPDATES = 64
COHORT_SHA256 = "c33eece9699da4f48432c26169d2b760970afd79534c55c7b7a472ad0f715921"
OUTPUT_DIR = "outputs/agrimoe_replay_protected_development_20261012_v1"
RUN_DIR = "outputs/agrimoe_replay_protected_pilot_20261012_v1"
DATA_DIR = "outputs/agrimoe_replay_protected_data_20261012_v1"
GPU_UUID = "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def normalize_stage4_id(sample_id: object, dataset: str | None = None) -> str:
    """Canonicalize formal IDs, including lowercase ``dataset::<suffix>`` IDs."""
    value = str(sample_id).strip()
    require(bool(value), "empty sample ID")
    raw_dataset = str(dataset or "").strip().lower().replace("-", "")
    if raw_dataset in {"plant", "plantexpertvqa"}:
        canonical, aliases = "PlantExpertVQA", ("plantexpertvqa", "plant")
    elif raw_dataset == "cddm":
        canonical, aliases = "CDDM", ("cddm",)
    else:
        canonical, aliases = None, ()
    lowered = value.lower()
    for alias in aliases:
        prefixes = (f"stage4-{alias}-", f"stage4-{alias}::", f"{alias}::", f"{alias}:")
        for prefix in prefixes:
            if lowered.startswith(prefix):
                return f"stage4-{canonical}-{value[len(prefix):]}"
    if value.startswith("stage4-"):
        return value
    if canonical is not None:
        return f"stage4-{canonical}-{value}"
    return value


def dataset_map(ids: Iterable[object], metadata: Iterable[dict[str, Any]]) -> dict[str, str]:
    """Build canonicalization context from the v1 dict metadata contract."""
    values = list(ids)
    records = list(metadata)
    require(len(values) == len(records), "metadata length mismatch")
    result = {}
    for sample_id, meta in zip(values, records):
        require(isinstance(meta, dict) and isinstance(meta.get("dataset"), str)
                and bool(meta["dataset"].strip()), "Development metadata missing dataset")
        result[str(sample_id)] = meta["dataset"].strip()
    return result


def id_leakage_audit(ids: Iterable[object], datasets: Iterable[str] | None = None) -> dict[str, Any]:
    raw = [str(value) for value in ids]
    dataset_values = None if datasets is None else list(datasets)
    if dataset_values is not None:
        require(len(dataset_values) == len(raw), "ID audit datasets length mismatch")
        normalized = [normalize_stage4_id(value, dataset) for value, dataset in zip(raw, dataset_values)]
    else:
        normalized = [normalize_stage4_id(value) for value in raw]
    return {
        "count": len(raw),
        "unique_raw": len(set(raw)),
        "unique_normalized": len(set(normalized)),
        "normalized_ids_sha256": hashlib.sha256("\n".join(normalized).encode()).hexdigest(),
        "duplicate_normalized_ids": sorted({value for value in normalized if normalized.count(value) > 1}),
        "formal_dataset_prefixes_audited": ["CDDM", "PlantExpertVQA"],
        "stage4_prefix_normalization": True,
        "content_near_duplicate_check": "not_performed",
        "note": "ID audit only; the 104-sample selector is reused, not independently confirmed.",
    }


def checked(spec: dict[str, Any]) -> Path:
    path = (ROOT / spec["path"]).resolve()
    require(path.is_file() and not path.is_symlink(), f"missing or symlinked artifact: {path}")
    require(sha256_file(path) == spec["sha256"], f"SHA-256 mismatch: {path}")
    return path


SCIENCE_DEVELOPMENT_CONTRACT = {
    "source_partition": "development", "samples_per_stratum": 4,
    "selection_seed": 20260920, "expected_sample_count": 104,
    "bootstrap_repeats": 2000, "bootstrap_seed": 20261013,
    "ordered_ids_sha256": COHORT_SHA256,
}
SCIENCE_ACCEPTANCE_CONTRACT = {
    "primary": "macro_dataset_task_token_f1", "minimum_gain_vs_control": 0.02,
    "paired_bootstrap_ci_lower_must_exceed": 0.0,
    "maximum_cddm_or_plantexpert_drop": 0.02, "maximum_answer_mode_drop": 0.03,
    "on_pass": "eligible_for_separately_preregistered_larger_development_confirmation_not_automatic_fullscale",
    "on_fail": "STOP_THIS_REPLAY_RECIPE_WITHOUT_TEST",
}
SCIENCE_BOUNDARY_CONTRACT = {
    "parameter_updates_from": ["train"], "model_selection_from": ["development"],
    "retained_or_test_forwards": 0, "formal_test_forwards": 0,
    "plantdoc_confirmation_forwards": 0, "plantdoc_references_read": False,
    "automatic_test_after_training": False,
}


def exact_fields(actual: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    require(actual == expected, f"{label} drift")


def load_science(path: Path = SCIENCE_CONFIG) -> tuple[dict[str, Any], str]:
    require(path.is_file(), f"science config is not pre-registered: {path}")
    science = json.loads(path.read_text())
    require(science.get("status") == SCIENCE_STATUS, "science registration status drift")
    require(science.get("seed") == SEED and tuple(science.get("arms", ())) == ARMS, "science seed/arms drift")
    training = science.get("training", {})
    require(training.get("updates_per_arm") == UPDATES, "science updates drift")
    require(science.get("outputs", {}).get("run_dir") == RUN_DIR and
            science.get("outputs", {}).get("data_dir") == DATA_DIR, "science output paths drift")
    exact_fields({key: science.get("development_evaluation", {}).get(key)
                  for key in SCIENCE_DEVELOPMENT_CONTRACT}, SCIENCE_DEVELOPMENT_CONTRACT,
                 "science Development/bootstrap contract")
    exact_fields(science.get("acceptance", {}), SCIENCE_ACCEPTANCE_CONTRACT, "science acceptance contract")
    exact_fields({key: science.get("data_boundary", {}).get(key)
                  for key in SCIENCE_BOUNDARY_CONTRACT}, SCIENCE_BOUNDARY_CONTRACT,
                 "science data boundary contract")
    require(training.get("task_id_policy") == "unsupported_as_missing_no_alias", "task_id_policy drift")
    return science, sha256_file(path)


def load_amendment(path: Path = AMENDMENT_CONFIG, science_sha: str | None = None) -> tuple[dict[str, Any], str]:
    require(path.is_file(), f"objective amendment is not registered: {path}")
    amendment = json.loads(path.read_text())
    require(amendment.get("status") == "REPLAY_PROTECTED_OBJECTIVE_AMENDMENT_PREREGISTERED",
            "objective amendment status drift")
    if science_sha is not None:
        require(amendment.get("config_sha256") == science_sha, "objective amendment science binding drift")
    exact_fields({key: amendment.get(key) for key in (
        "applies_to_both_arms", "task_id_policy", "auxiliary_weight", "training_objective",
        "formal_parent_and_pack_unchanged", "optimizer_updates_before_amendment",
        "additional_training_exposures_authorized", "budget_changes", "acceptance_changes",
        "development_cohort_changes")}, {
        "applies_to_both_arms": True,
        "task_id_policy": "formal_old_preserved_all_fullscale_new_missing_no_alias",
        "auxiliary_weight": 0.0, "training_objective": "sample_balanced_language_loss_only",
        "formal_parent_and_pack_unchanged": True, "optimizer_updates_before_amendment": 0,
        "additional_training_exposures_authorized": 0, "budget_changes": False,
        "acceptance_changes": False, "development_cohort_changes": False}, "objective amendment")
    return amendment, sha256_file(path)


def make_registration(science_path: Path, science_sha: str, checkpoints: dict[str, dict[str, Any]],
                      amendment_path: Path = AMENDMENT_CONFIG, amendment_sha: str | None = None) -> dict[str, Any]:
    require(set(checkpoints) == set(ARMS), "both registered arms are required")
    amendment, actual_amendment_sha = load_amendment(amendment_path, science_sha)
    require(amendment_sha is None or amendment_sha == actual_amendment_sha, "objective amendment SHA drift")
    return {
        "status": EVALUATION_STATUS,
        "science_config": {"path": str(science_path.relative_to(ROOT)), "sha256": science_sha},
        "objective_amendment": {"path": str(amendment_path.relative_to(ROOT)), "sha256": actual_amendment_sha},
        "checkpoints": checkpoints,
        "cohort": {"partition": "development", "expected_samples": 104, "seed": 20260920,
                    "samples_per_stratum": 4, "ordered_ids_sha256": COHORT_SHA256,
                    "selector": "diagnose_agrimoe_moe_residual_ablation.select_stratified_indices",
                    "independent_confirmation": False},
        "inference": {"physical_gpu": 5, "gpu_uuid": GPU_UUID, "memory_fraction": 0.45,
                      "minimum_free_memory_before_load_mib": 24000, "batch_size": 2,
                      "eval_capacity_factor": 2.0,
                      "unsupported_task_id_policy_both_arms": "unsupported_as_missing_no_alias",
                      "shared_gpu_user_authorized": True, "foreign_processes_must_not_be_signaled": True},
        "scoring": {"primary": "macro_dataset_task_token_f1_all_answer_modes", "bootstrap_repeats": 2000,
                    "bootstrap_seed": 20261013, "bootstrap_strata": ["dataset", "task_category"],
                    "gates": "balanced_evaluator_unchanged"},
        "optimizer_updates": 0, "formal_test_forwards": 0, "plantdoc_confirmation_forwards": 0,
        "automatic_extra_training": False, "output_dir": OUTPUT_DIR,
        "caveats": ["104 Development samples are reused and not independently confirmed.",
                     "AgriVision has no coverage in this Development cohort.",
                     "No content near-duplicate check is claimed."],
    }


def bind_checkpoints(evaluation_path: Path, checkpoint_args: dict[str, Path], science_path: Path = SCIENCE_CONFIG) -> dict[str, Any]:
    """CPU-only registration; science is read and never rewritten."""
    science, science_sha = load_science(science_path)
    amendment_path = AMENDMENT_CONFIG
    amendment, amendment_sha = load_amendment(amendment_path, science_sha)
    records: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        path = checkpoint_args.get(arm)
        require(path is not None, f"checkpoint missing for arm {arm}")
        path = path.resolve()
        require(path.is_file() and not path.is_symlink(), f"invalid checkpoint: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        require(payload.get("arm") == arm and payload.get("config_sha256") == science_sha,
                f"checkpoint {arm} science binding drift")
        require(payload.get("seed") == SEED and
                (payload.get("updates") == UPDATES or payload.get("pilot_updates") == UPDATES) and
                payload.get("training_amendment_sha256") == amendment_sha,
                f"checkpoint {arm} seed/updates/amendment binding drift")
        records[arm] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path),
                        "arm": arm, "science_sha256": science_sha, "training_amendment_sha256": amendment_sha,
                        "seed": SEED, "updates": UPDATES}
    registration = make_registration(science_path, science_sha, records, amendment_path, amendment_sha)
    evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    if evaluation_path.exists():
        require(json.loads(evaluation_path.read_text()) == registration, "evaluation registration drift")
    else:
        atomic_write_json(evaluation_path, registration)
    return registration


def load_registration(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    registration = json.loads(path.read_text())
    require(registration.get("status") == EVALUATION_STATUS, "evaluation registration status drift")
    science, science_sha = load_science(ROOT / registration["science_config"]["path"])
    require(registration["science_config"]["sha256"] == science_sha, "science binding drift")
    amendment_path = ROOT / registration["objective_amendment"]["path"]
    amendment, amendment_sha = load_amendment(amendment_path, science_sha)
    require(registration["objective_amendment"]["sha256"] == amendment_sha, "objective amendment SHA drift")
    expected_registration = make_registration(ROOT / registration["science_config"]["path"], science_sha,
                                              registration.get("checkpoints", {}), amendment_path, amendment_sha)
    exact_fields(registration, expected_registration, "evaluation registration")
    require(set(registration["checkpoints"]) == set(ARMS), "checkpoint arms drift")
    for arm in ARMS:
        spec = registration["checkpoints"][arm]
        path = checked(spec)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        require(spec["sha256"] == sha256_file(path) and spec.get("arm") == arm and
                spec.get("science_sha256") == science_sha and spec.get("training_amendment_sha256") == amendment_sha and
                spec.get("seed") == SEED and spec.get("updates") == UPDATES and payload.get("arm") == arm and
                payload.get("config_sha256") == science_sha and
                payload.get("training_amendment_sha256") == amendment_sha and payload.get("seed") == SEED and
                (payload.get("updates") == UPDATES or payload.get("pilot_updates") == UPDATES),
                f"checkpoint {arm} binding drift")
    return registration, science


def select_cohort() -> tuple[list[Any], list[Any], list[Any], dict[str, Any]]:
    """Use precisely the balanced evaluator's selector and its 104-sample contract."""
    from scripts import diagnose_agrimoe_moe_residual_ablation as cohort
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    config = json.loads(cohort.DEFAULT_CONFIG.read_text())
    protocol, training_audit = cohort._training_lineage(config)
    spectral = common.verify_spectral_sources(Path(training_audit["training_inputs"]["spectral_index"]["path"]))
    samples, metadata, loader_audit = common.load_development_data(protocol, spectral)
    contracts, source_audit = common.resolve_contracts(samples, metadata, Path(training_audit["training_inputs"]["resolved_records_index"]["path"]))
    indices, counts = cohort.select_stratified_indices(samples, metadata, contracts, samples_per_stratum=4, seed=20260920)
    selected = tuple([values[index] for index in indices] for values in (samples, metadata, contracts))
    ids = [str(sample.stage2.sample_id) for sample in selected[0]]
    require(len(ids) == 104 and hashlib.sha256("\n".join(ids).encode()).hexdigest() == COHORT_SHA256,
            "fixed 104 Development cohort drift")
    selection = {"partition": "development", "seed": 20260920, "samples_per_stratum": 4,
                 "ordered_sample_ids": ids, "indices": indices, "stratum_counts": counts,
                 "ordered_ids_sha256": COHORT_SHA256}
    science, _ = load_science()
    train_selection_path = ROOT / science["outputs"]["data_dir"] / "selection.json"
    require(train_selection_path.is_file(), f"missing replay Train selection: {train_selection_path}")
    train_selection = json.loads(train_selection_path.read_text())
    require(train_selection.get("partition") == "train" and set(train_selection.get("arms", {})) == set(ARMS),
            "Train selection schema drift")
    dataset_by_id = dataset_map(ids, selected[1])
    def dataset_for_train(row: dict[str, Any]) -> str:
        return str(row.get("dataset", ""))
    overlap_audit = {}
    for arm in ARMS:
        train_rows = train_selection["arms"][arm]
        train_raw = {str(row["sample_id"]) for row in train_rows}
        dev_raw = set(ids)
        train_normalized = {normalize_stage4_id(row["sample_id"], dataset_for_train(row)) for row in train_rows}
        dev_normalized = {normalize_stage4_id(value, dataset_by_id.get(value) or None) for value in ids}
        overlap_audit[arm] = {"raw": sorted(train_raw & dev_raw),
                              "normalized": sorted(train_normalized & dev_normalized)}
        require(not overlap_audit[arm]["raw"] and not overlap_audit[arm]["normalized"],
                f"Train/Development overlap for {arm}")
    fullscale_spec = science["sources"]["fullscale_overlap_audit"]
    fullscale_path = checked(fullscale_spec)
    audit = {"selection": selection, "id_leakage_audit": id_leakage_audit(ids),
             "loader": loader_audit, "contracts": source_audit,
             "train_selection": {"path": str(train_selection_path),
                                 "sha256": sha256_file(train_selection_path),
                                 "overlap_by_arm": overlap_audit},
             "fullscale_overlap_audit": {"path": str(fullscale_path), "sha256": sha256_file(fullscale_path)},
             "caveat": "Selector/cohort reused from balanced evaluator; no independent confirmation; AgriVision uncovered.",
             "mixed_cache_caveat": "Mixed spectral caches may deserialize other partitions; only Development references are forwarded."}
    return *selected, audit


def token_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from scripts import evaluate_agrimoe_balanced_expansion_dev as balanced
    return balanced.token_summary(rows)


def compare(metrics: dict[str, Any], acceptance: dict[str, Any]) -> dict[str, Any]:
    """Delegate all metric/bootstrap/acceptance gates to the sealed pure implementation."""
    from scripts import evaluate_agrimoe_balanced_expansion_dev as balanced
    return balanced.compare(metrics, acceptance)


def gpu_guard(inference: dict[str, Any], device: str) -> None:
    require(device == "cuda:0", "run requires UUID-mapped cuda:0")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == inference["gpu_uuid"], "CUDA_VISIBLE_DEVICES must equal registered UUID")
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"], text=True).splitlines()
    match = [row.split(",") for row in rows if row.split(",")[1].strip() == inference["gpu_uuid"]]
    require(len(match) == 1 and int(match[0][0]) == 5 and int(match[0][2]) >= 24000, "GPU identity/free memory guard failed")
    torch.cuda.set_per_process_memory_fraction(0.45, 0)


def validate(path: Path) -> dict[str, Any]:
    registration, science = load_registration(path)
    _, _, _, audit = select_cohort()
    output = ROOT / registration["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    selection_path = output / "selection.json"
    freeze_json(selection_path, audit["selection"])
    registration_sha = sha256_file(path)
    prepare = {"registration": registration, "registration_sha256": registration_sha,
               "science_status": science["status"], "objective_amendment": registration["objective_amendment"],
               "selection_sha256": sha256_file(selection_path), **audit}
    freeze_json(output / "prepare.json", prepare)
    return audit



@torch.no_grad()
def run(path: Path, device: str) -> dict[str, Any]:
    registration, science = load_registration(path)
    output = ROOT / registration["output_dir"]
    require((output / "prepare.json").is_file() and (output / "selection.json").is_file(),
            "CPU validate must complete before run")
    require(not (output / "result.json").exists(), "refusing to overwrite result.json")
    audit = json.loads((output / "prepare.json").read_text())
    registration_sha = sha256_file(path)
    require(audit.get("registration_sha256") == registration_sha and
            audit.get("selection_sha256") == sha256_file(output / "selection.json") and
            audit.get("selection") == json.loads((output / "selection.json").read_text()),
            "CPU prepare identity drift")
    samples, metadata, contracts, fresh_audit = select_cohort()
    require(fresh_audit["selection"] == audit["selection"], "fresh cohort differs from CPU prepare")
    from agrimoe.data import ConceptVocabulary
    from scripts import evaluate_agrimoe_canonical_contract_dev as canonical
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
    from scripts import tune_agrimoe_public_routes_dev as routes
    from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
    from scripts.run_agrimoe_track_b import build_model
    from scripts.tune_agrimoe_balanced_expansion_dev import compatible_task_sample
    run_config = json.loads(checked(science["parent"]["run_config"]).read_text())
    vocabulary = ConceptVocabulary.load(ROOT / routes.FILES["concept_vocabulary"])
    metrics, conditions = {}, {}
    for arm in ARMS:
        gpu_guard(registration["inference"], device)
        model = build_model(argparse.Namespace(qwen_model=Path(run_config["qwen_model"]),
                                                query_config=Path(run_config["query_config"]),
                                                moe_config=Path(run_config["moe_config"])),
                            vocabulary, torch.device(device))
        payload = torch.load(checked(registration["checkpoints"][arm]), map_location="cpu", weights_only=False)
        routes._load_parent_and_restore(model, payload)
        routes._replace_route_config(model, public=False)
        canonical.set_eval_capacity_factor(model, "token_moe")
        model.requires_grad_(False).eval()
        install_generation_repair(model)
        eval_samples = [compatible_task_sample(sanitize_sample(sample, format_question=False)) for sample in samples]
        identity = tri.answer_evaluation_identity(protocol_sha256=registration["science_config"]["sha256"],
            label=arm, model_sha256=registration["checkpoints"][arm]["sha256"], samples=eval_samples,
            metadata=metadata, contracts=contracts, batch_size=2)
        rows, routing, progress = tri.resumable_evaluate(model, eval_samples, metadata, contracts,
            vocabulary, torch.device(device), 2, progress_path=output / f"{arm}.progress.pt",
            identity=identity, checkpoint_interval_batches=1, seed=20260920)
        require([row["sample_id"] for row in rows] == audit["selection"]["ordered_sample_ids"],
                "prediction identities/order differ")
        metrics[arm] = common.grouped_metrics(rows)
        conditions[arm] = {"primary": balanced.token_summary(metrics[arm]["overall"]["per_sample"]),
                           "secondary_mode_aware_primary": metrics[arm]["primary"], "predictions": rows,
                           "routing": routing, "progress": progress}
        del model, payload, eval_samples, identity, rows, routing, progress
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    comparison = compare(metrics, science["acceptance"])
    acceptance_result = {"pass": comparison["passed"], "STOP_ON_FAIL": not comparison["passed"],
                         "checks": comparison["checks"], "automatic_extra_training": False}
    result = {"status": "REPLAY_PROTECTED_DEVELOPMENT_COMPLETE", "sample_count": 104,
              "pass": acceptance_result["pass"], "STOP_ON_FAIL": acceptance_result["STOP_ON_FAIL"],
              "conditions": conditions, "comparison": comparison, "acceptance_result": acceptance_result,
              "audit": audit, "registration_sha256": sha256_file(path),
              "objective_amendment": registration["objective_amendment"],
              "caveats": ["104 Development samples reused; not independent confirmation.",
                          "AgriVision has no coverage in this cohort.", "No content near-duplicate check claimed.",
                          "Mixed spectral caches may deserialize other partitions; only Development references are forwarded.",
                          "This round is LM-only (auxiliary weight 0.0); it is not a fully same-target comparison with the prior aux.2 round."]}
    atomic_write_json(output / "result.json", result)
    atomic_write_json(output / "acceptance_result.json", acceptance_result)
    lines = ["# Replay-protected Development evaluation", "", "PASS: " + str(acceptance_result["pass"]),
             "STOP_ON_FAIL: " + str(acceptance_result["STOP_ON_FAIL"]), "",
             "| Arm | Macro dataset-task Token F1 |", "|---|---:|"]
    for arm in ARMS:
        lines.append(f"| {arm} | {conditions[arm]['primary']['macro_dataset_task_token_f1']:.6f} |")
    lines.extend(["", f"Delta (candidate-control): {comparison['gain']:.6f}",
             f"Bootstrap 95% CI: [{comparison['bootstrap']['ci95_lower']:.6f}, {comparison['bootstrap']['ci95_upper']:.6f}]",
             f"Two-sided p-value: {comparison['bootstrap']['two_sided_p']:.6f}",
             f"Checks: {json.dumps(comparison['checks'], sort_keys=True)}", "",
             "The 104-sample selector is reused, not independently confirmed; AgriVision is uncovered.",
             "This is a new LM-only round (auxiliary weight 0.0); prior aux.2 results are not a fully same-target control.",
             "No content near-duplicate check is claimed; no optimizer updates or automatic retraining."])
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return result

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bind-checkpoints", "validate", "run"), required=True)
    parser.add_argument("--evaluation-config", type=Path, default=DEFAULT_EVALUATION_CONFIG)
    parser.add_argument("--science-config", type=Path, default=SCIENCE_CONFIG)
    parser.add_argument("--checkpoint", action="append", default=[], metavar="ARM=PATH")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.mode == "bind-checkpoints":
        pairs = dict(item.split("=", 1) for item in args.checkpoint)
        bind_checkpoints(args.evaluation_config.resolve(), {arm: Path(path) for arm, path in pairs.items()}, args.science_config.resolve())
    elif args.mode == "validate":
        require(args.device == "cpu", "validate is CPU only")
        validate(args.evaluation_config.resolve())
        print("CPU validate PASS")
    else:
        require(args.device != "cpu", "run requires an explicit CUDA device; no automatic training")
        run(args.evaluation_config.resolve(), args.device)


if __name__ == "__main__":
    main()
