#!/usr/bin/env python3
"""Run or validate frozen three-seed domain-model comparison training jobs.

This entry point intentionally has no Calibration, Test, or Holdout execution mode.
It reuses the Calibration-qualified domain-LLaVA recipe and changes only the random
seed in memory after validating the frozen tuning-seed selection.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = (
    ROOT
    / "configs/formal_comparisons/stage2/external_extended_formal_training_lock_v1.json"
)
LOCK_STATE = "EXTENDED_EXTERNAL_FORMAL_TRAINING_FROZEN_TEST_SEALED"
SUMMARY_STATUS = "EXTENDED_EXTERNAL_FORMAL_TRAINING_COMPLETED_TEST_SEALED"
REGISTERED_MODELS = ("rs_llava", "agrillava_reproduction_decontaminated")
REGISTERED_SEEDS = (20260911, 20260912, 20260913)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(path: str | Path, *, root: Path = ROOT) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()


def checked_json(
    entry: dict[str, Any], *, root: Path = ROOT, label: str
) -> tuple[Path, dict[str, Any]]:
    path = resolve(str(entry["path"]), root=root)
    if not path.is_file():
        raise FileNotFoundError(path)
    observed = file_sha256(path)
    if observed != str(entry["sha256"]):
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {entry['sha256']}")
    return path, json.loads(path.read_text())


def checked_file(entry: dict[str, Any], *, root: Path = ROOT, label: str) -> Path:
    path = resolve(str(entry["path"]), root=root)
    if not path.is_file():
        raise FileNotFoundError(path)
    observed = file_sha256(path)
    if observed != str(entry["sha256"]):
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {entry['sha256']}")
    return path


def _validate_budget(
    lock: dict[str, Any], config: dict[str, Any], contract: dict[str, Any]
) -> None:
    expected = lock["training_budget"]
    frozen = contract["training"]
    training = config["training"]
    observed = {
        "records_per_epoch": int(frozen["records_per_epoch"]),
        "epochs": int(frozen["epochs"]),
        "effective_batch_size": int(training["effective_batch_size"]),
        "updates_per_epoch": int(frozen["optimizer_budget"]["updates_per_epoch"]),
        "total_updates": int(frozen["optimizer_budget"]["total_updates"]),
        "maximum_total_tokens": int(training["max_length"]),
        "maximum_answer_tokens": int(training["max_answer_tokens"]),
    }
    if observed != expected:
        raise ValueError(f"formal training budget drifted: {observed} != {expected}")
    effective = int(training["per_device_batch_size"]) * int(
        training["gradient_accumulation_steps"]
    )
    if effective != expected["effective_batch_size"]:
        raise ValueError("formal training effective batch size is inconsistent")


def load_training_lock(
    lock_path: Path, expected_sha256: str, *, root: Path = ROOT
) -> tuple[dict[str, Any], str]:
    lock_path = lock_path.resolve()
    observed_sha = file_sha256(lock_path)
    if observed_sha != expected_sha256:
        raise ValueError(
            f"external formal training lock SHA-256 mismatch: {observed_sha} != {expected_sha256}"
        )
    lock = json.loads(lock_path.read_text())
    if lock.get("state") != LOCK_STATE:
        raise PermissionError("external formal training lock is not frozen")
    if lock.get("sealed_test_allowed") is not False:
        raise PermissionError("external formal training lock must keep Test sealed")
    authorization = lock.get("authorization", {})
    if authorization.get("formal_three_seed_training_allowed") is not True:
        raise PermissionError("formal three-seed training is not authorized")
    if authorization.get("sealed_test_forward_allowed") is not False:
        raise PermissionError("formal training lock must not authorize Test forwards")
    if authorization.get("independent_holdout_forward_allowed") is not False:
        raise PermissionError("formal training lock must not authorize Holdout forwards")
    if lock.get("candidate_sealed_test_forward_count_at_freeze") != 0:
        raise PermissionError("a registered candidate consumed Test before its recipe freeze")
    if tuple(lock.get("formal_seeds", ())) != REGISTERED_SEEDS:
        raise ValueError("formal seed set drifted")

    runner_path = checked_file(
        {
            "path": lock["implementation"]["formal_training_runner"]["path"],
            "sha256": lock["implementation"]["formal_training_runner"]["sha256"],
        },
        root=root,
        label="formal training runner",
    )
    if runner_path != Path(__file__).resolve():
        raise ValueError("formal training lock points to another runner")

    _, contract = checked_json(lock["data_contract"], root=root, label="data contract")
    if contract.get("state") != "FROZEN_TEST_SEALED":
        raise PermissionError("shared agricultural data contract is not frozen")
    if contract.get("sealed_test_allowed") is not False:
        raise PermissionError("shared agricultural data contract no longer seals Test")
    contract_seeds = tuple(contract["training"]["selection"]["formal_seeds_after_recipe_freeze"])
    if contract_seeds != REGISTERED_SEEDS:
        raise ValueError("data-contract formal seeds drifted")

    recipes = lock.get("recipes", {})
    if tuple(sorted(recipes)) != tuple(sorted(REGISTERED_MODELS)):
        raise ValueError("formal external model set drifted")
    for model_id in REGISTERED_MODELS:
        recipe = recipes[model_id]
        if recipe.get("model_id") != model_id:
            raise ValueError(f"recipe identity drifted for {model_id}")
        _, config = checked_json(recipe["base_config"], root=root, label=f"{model_id} base config")
        if config.get("sealed_test_allowed") is not False:
            raise PermissionError(f"{model_id} base config no longer seals Test")
        if config.get("experiment_role") != "track_c_target_adaptation_upper_bound":
            raise ValueError(f"{model_id} experiment role drifted")
        if int(config.get("seed")) != int(lock["tuning_seed"]):
            raise ValueError(f"{model_id} tuning seed drifted")
        if config["model"]["model_id"] != model_id:
            raise ValueError(f"{model_id} base model identity drifted")
        if config["model"].get("family") != "domain_llava":
            raise ValueError(f"{model_id} is not a registered domain-LLaVA family")
        if config["model"].get("loader_kind") != recipe["loader_kind"]:
            raise ValueError(f"{model_id} domain loader identity drifted")
        if config["data_contract"] != lock["data_contract"]:
            raise ValueError(f"{model_id} data contract reference drifted")
        if config["implementation"]["cli"] != recipe["base_runner"]:
            raise ValueError(f"{model_id} qualified base runner drifted")

        _, selection = checked_json(
            recipe["calibration_selection"],
            root=root,
            label=f"{model_id} Calibration selection",
        )
        if int(selection.get("seed")) != int(lock["tuning_seed"]):
            raise ValueError(f"{model_id} Calibration seed drifted")
        if selection.get("sealed_test_forward_count") != 0:
            raise PermissionError(f"{model_id} selection consumed sealed Test")
        if selection.get("formal_three_seed_authorized") is not False:
            raise ValueError(
                f"{model_id} selection artifact must remain non-authorizing; "
                "this lock is the sole formal-training authorization"
            )
        winner = selection.get("winner", {})
        selected_epoch = int(recipe["selected_epoch"])
        if int(winner.get("epoch", -1)) != selected_epoch:
            raise ValueError(f"{model_id} selected epoch drifted")
        if selected_epoch != int(lock["training_budget"]["epochs"]):
            raise ValueError(f"{model_id} formal epoch count differs from the winner")
        expected_winner = recipe["selected_winner_identity"]
        observed_winner = {
            "checkpoint_adapter_sha256": winner.get("checkpoint_adapter_sha256"),
            "calibration_report_sha256": winner.get("calibration_report_sha256"),
        }
        if observed_winner != expected_winner:
            raise ValueError(f"{model_id} Calibration winner identity drifted")

        outputs = recipe.get("outputs", {})
        if tuple(sorted(int(seed) for seed in outputs)) != REGISTERED_SEEDS:
            raise ValueError(f"{model_id} output seed set drifted")
        output_parent = resolve("outputs/formal_comparisons_v1/track_c_formal", root=root)
        for seed in REGISTERED_SEEDS:
            output = resolve(outputs[str(seed)], root=root)
            if not output.is_relative_to(output_parent):
                raise ValueError(f"{model_id} formal output escapes Track C formal root")
            if any("test" in part.casefold() for part in output.parts):
                raise PermissionError(f"{model_id} formal Train output references Test")
        _validate_budget(lock, config, contract)
    return lock, observed_sha


def validate_run_request(
    lock: dict[str, Any], model_id: str, seed: int, output_dir: Path, *, root: Path = ROOT
) -> dict[str, Any]:
    if model_id not in REGISTERED_MODELS:
        raise ValueError(f"unregistered formal model: {model_id}")
    if seed not in REGISTERED_SEEDS:
        raise ValueError(f"unregistered formal seed: {seed}")
    recipe = lock["recipes"][model_id]
    expected_output = resolve(recipe["outputs"][str(seed)], root=root)
    if output_dir.resolve() != expected_output:
        raise ValueError(f"formal output directory drifted: {output_dir} != {expected_output}")
    return recipe


def _checkpoint_identity(files: dict[str, dict[str, Any]]) -> str:
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _validate_state(
    state: dict[str, Any],
    *,
    seed: int,
    output_dir: Path,
    selected_epoch: int,
    training_budget: dict[str, Any],
    root: Path,
) -> Path:
    expected_checkpoint = output_dir / f"checkpoint_epoch_{selected_epoch:02d}"
    observed_checkpoint = resolve(state.get("last_checkpoint", ""), root=root)
    expected = {
        "seed": seed,
        "current_epoch": selected_epoch,
        "optimizer_updates": int(training_budget["total_updates"]),
        "total_updates": int(training_budget["total_updates"]),
        "sealed_test_forward_count": 0,
    }
    for key, value in expected.items():
        if state.get(key) != value:
            raise ValueError(f"completed trainer state drifted for {key}")
    if observed_checkpoint != expected_checkpoint.resolve():
        raise ValueError("completed trainer state points to another checkpoint")
    history = state.get("history", [])
    if len(history) != selected_epoch:
        raise ValueError("completed trainer history has the wrong epoch count")
    return expected_checkpoint


def build_completion_summary(
    *,
    lock: dict[str, Any],
    lock_sha: str,
    lock_path: Path,
    recipe: dict[str, Any],
    model_id: str,
    seed: int,
    output_dir: Path,
    root: Path = ROOT,
) -> dict[str, Any]:
    state_path = output_dir / "trainer_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    state = json.loads(state_path.read_text())
    selected_epoch = int(recipe["selected_epoch"])
    checkpoint = _validate_state(
        state,
        seed=seed,
        output_dir=output_dir,
        selected_epoch=selected_epoch,
        training_budget=lock["training_budget"],
        root=root,
    )
    files: dict[str, dict[str, Any]] = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        path = checkpoint / name
        if not path.is_file():
            raise FileNotFoundError(path)
        files[name] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    return {
        "format_version": 1,
        "status": SUMMARY_STATUS,
        "scope": "external Track C frozen formal-seed training completion",
        "model_id": model_id,
        "seed": seed,
        "training_lock": {
            "path": str(lock_path.resolve()),
            "sha256": lock_sha,
        },
        "base_config": recipe["base_config"],
        "calibration_selection": recipe["calibration_selection"],
        "selected_epoch": selected_epoch,
        "trainer_state": {
            "path": str(state_path.resolve()),
            "sha256": file_sha256(state_path),
        },
        "checkpoint": {
            "path": str(checkpoint.resolve()),
            "files": files,
            "identity_sha256": _checkpoint_identity(files),
        },
        "training_budget": lock["training_budget"],
        "policy_audit": {
            "sealed_test_used": False,
            "sealed_test_forward_count": 0,
            "independent_holdout_used": False,
            "per_seed_checkpoint_selection": False,
            "recipe_changed_after_calibration": False,
        },
    }


def validate_completion_summary(
    *,
    lock: dict[str, Any],
    lock_sha: str,
    lock_path: Path,
    recipe: dict[str, Any],
    model_id: str,
    seed: int,
    output_dir: Path,
    root: Path = ROOT,
) -> dict[str, Any]:
    summary_path = output_dir / "formal_training_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    observed = json.loads(summary_path.read_text())
    expected = build_completion_summary(
        lock=lock,
        lock_sha=lock_sha,
        lock_path=lock_path,
        recipe=recipe,
        model_id=model_id,
        seed=seed,
        output_dir=output_dir,
        root=root,
    )
    if observed != expected:
        raise ValueError("formal training completion summary drifted")
    return observed


def execute_training(
    *,
    lock: dict[str, Any],
    lock_sha: str,
    lock_path: Path,
    recipe: dict[str, Any],
    model_id: str,
    seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    summary_path = output_dir / "formal_training_summary.json"
    if summary_path.is_file():
        return validate_completion_summary(
            lock=lock,
            lock_sha=lock_sha,
            lock_path=lock_path,
            recipe=recipe,
            model_id=model_id,
            seed=seed,
            output_dir=output_dir,
        )

    _, base_config = checked_json(recipe["base_config"], label=f"{model_id} base config")
    config = copy.deepcopy(base_config)
    config["seed"] = seed
    config["scope"] = f"{model_id} frozen Track C formal training seed {seed}; Test sealed"
    train_args = argparse.Namespace(output_dir=output_dir, adapter=None)

    from scripts import run_external_vlm_unified as implementation

    implementation.verify_prompt_contract(base_config)
    implementation.verify_implementation(base_config)
    contract = implementation.load_contract(base_config)
    parent_config = implementation.verify_family_identity(base_config)
    if parent_config is not None:
        raise ValueError(f"{model_id} unexpectedly resolved a parent Track B config")
    implementation.run_train(train_args, config, contract, parent_config)

    summary = build_completion_summary(
        lock=lock,
        lock_sha=lock_sha,
        lock_path=lock_path,
        recipe=recipe,
        model_id=model_id,
        seed=seed,
        output_dir=output_dir,
    )
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument(
        "--mode", choices=("validate-lock", "train", "validate-completed"), required=True
    )
    parser.add_argument("--model-id", choices=REGISTERED_MODELS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lock_path = args.lock.resolve()
    lock, lock_sha = load_training_lock(lock_path, args.lock_sha256)
    if args.mode == "validate-lock":
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "state": lock["state"],
                    "lock_sha256": lock_sha,
                    "models": list(REGISTERED_MODELS),
                    "formal_seeds": list(REGISTERED_SEEDS),
                    "sealed_test_forward_allowed": False,
                },
                indent=2,
            )
        )
        return
    if args.model_id is None or args.seed is None or args.output_dir is None:
        raise ValueError("train/validate-completed requires model, seed, and output")
    output_dir = resolve(args.output_dir)
    recipe = validate_run_request(lock, args.model_id, args.seed, output_dir)
    if args.mode == "train":
        result = execute_training(
            lock=lock,
            lock_sha=lock_sha,
            lock_path=lock_path,
            recipe=recipe,
            model_id=args.model_id,
            seed=args.seed,
            output_dir=output_dir,
        )
    else:
        result = validate_completion_summary(
            lock=lock,
            lock_sha=lock_sha,
            lock_path=lock_path,
            recipe=recipe,
            model_id=args.model_id,
            seed=args.seed,
            output_dir=output_dir,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
