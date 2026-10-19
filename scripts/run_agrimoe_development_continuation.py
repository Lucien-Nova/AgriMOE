"""One fixed Train-only continuation of repair v1, gated by a Development replay."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss
from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
from scripts.evaluate_agrimoe_track_b_calibration import _load_frozen_model
from scripts.run_agrimoe_development_repair import ROOT, checked, evaluate
from scripts.run_agrimoe_track_b import _parameter_groups, _set_phase, seed_everything

FIXED_BUDGET = {
    "epochs": 1,
    "train_records": 23999,
    "micro_batch": 4,
    "accumulation": 32,
    "effective_batch": 128,
    "updates": 188,
    "development_records": 2283,
    "replay_records": 32,
}


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def validate_policy(config: dict[str, Any], source: dict[str, Any]) -> None:
    for policy in (config, source):
        if policy.get("test_allowed") is not False or policy.get("holdout_allowed") is not False:
            raise PermissionError("Continuation is restricted to Train/Development")
    if config.get("budget") != FIXED_BUDGET:
        raise ValueError("Continuation must keep the fixed one-epoch budget")
    if config.get("learning_rates") != source["learning_rates"]:
        raise ValueError("Continuation must keep the v1 learning rates")
    if config.get("seed") != source["seed"]:
        raise ValueError("Continuation is not a new independent seed")
    if config.get("optimizer_policy") != "restart_adamw_no_v1_optimizer_state":
        raise ValueError("Repair v1 did not save an optimizer state")
    if config.get("generation") != {"batch_size": 4, "max_new_tokens": 96, "min_new_tokens": 2}:
        raise ValueError("Continuation must keep the v1 generation settings")


def restore_repair_state(
    model: torch.nn.Module,
    payload: dict[str, Any],
    expected_names: set[str],
    source_config_sha256: str,
) -> None:
    expected_metadata = {
        "config_sha256": source_config_sha256,
        "optimizer_updates": 188,
        "semantic_progress": 1.0,
        "generation_padding": "left",
        "input_concepts": "unavailable",
    }
    for name, expected in expected_metadata.items():
        if payload.get(name) != expected:
            raise ValueError(f"Repair checkpoint metadata mismatch: {name}")
    state = payload.get("trainable_model")
    if not isinstance(state, dict) or set(state) != expected_names:
        raise ValueError("Repair checkpoint tensor names do not match model topology")
    current = model.state_dict()
    for name, value in state.items():
        if not isinstance(value, torch.Tensor) or name not in current:
            raise ValueError(f"Invalid repair tensor: {name}")
        if value.shape != current[name].shape or value.dtype != current[name].dtype:
            raise ValueError(f"Repair tensor shape/dtype mismatch: {name}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite repair tensor: {name}")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys or expected_names.intersection(incompatible.missing_keys):
        raise ValueError("Repair tensors were not restored exactly")
    install_generation_repair(model)
    model.moe_controller.set_training_progress(1.0)
    model.eval()


def compare_replay(
    expected: list[dict[str, Any]], observed: list[dict[str, Any]]
) -> dict[str, Any]:
    if not expected or len(expected) != len(observed):
        raise ValueError("Reload replay count mismatch")
    mismatches = []
    for before, after in zip(expected, observed):
        if {k: v for k, v in before.items() if k != "prediction"} != {
            k: v for k, v in after.items() if k != "prediction"
        }:
            raise ValueError("Reload replay sample/reference/ordering mismatch")
        if before["prediction"] != after["prediction"]:
            mismatches.append(before["question_id"])
    return {
        "status": "PASS" if not mismatches else "FAIL",
        "sample_count": len(expected),
        "exact_prediction_matches": len(expected) - len(mismatches),
        "mismatched_question_ids": mismatches,
        "parameter_updates": 0,
        "test_forwards": 0,
    }


def accumulation_denominator(micro_step: int, total_micro_steps: int) -> int:
    if not 1 <= micro_step <= total_micro_steps:
        raise ValueError("Micro step is outside the epoch")
    group_start = ((micro_step - 1) // 32) * 32
    return min(32, total_micro_steps - group_start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if sha256_file(args.config) != args.sha256:
        raise ValueError("Continuation configuration hash mismatch")
    config = json.loads(args.config.read_text())
    source = json.loads(checked(config["source_config"]).read_text())
    validate_policy(config, source)
    for entry in source["implementation"] + config["implementation"]:
        checked(entry)
    runtime = {name: checked(entry) for name, entry in source["runtime"].items()}
    for name, expected in source["language_files"].items():
        if sha256_file(ROOT / source["qwen_model"] / name) != expected:
            raise ValueError(f"Language model drift: {name}")
    initial_checkpoint = checked(source["parent_checkpoint"])
    checkpoint = checked(config["parent_checkpoint"])
    baseline = json.loads(checked(config["baseline_development"]).read_text())
    completion = json.loads(checked(config["parent_completion"]).read_text())
    if completion != {
        "status": "DEVELOPMENT_REPAIR_COMPLETED",
        "optimizer_updates": 188,
        "test_forwards": 0,
        "formal_model_replacement": False,
    }:
        raise ValueError("Repair v1 must be complete without formal model replacement")
    cache_path = checked(source["cache"])
    audit = json.loads(checked(source["cache_audit"]).read_text())
    if (
        audit.get("status") != "PASS"
        or audit.get("sealed_test_used") is not False
        or audit.get("cache_sha256") != source["cache"]["sha256"]
    ):
        raise PermissionError("Requires audited Train/Calibration cache")
    cache = load_private_mmap_cache(cache_path)
    if cache.get("provenance", {}).get("selection", {}).get("sealed_test_used") is not False:
        raise PermissionError("Cache provenance violates Development boundary")
    if len(cache["train"]) != 23999 or len(cache["calibration"]) != 2283:
        raise ValueError("Train/Development count drift")
    development = [sanitize_sample(sample) for sample in cache["calibration"]]
    if baseline.get("scope") != "Development only" or len(baseline["predictions"]) != 2283:
        raise PermissionError("Replay reference must be full Development, not Test")
    for sample, row in zip(development, baseline["predictions"]):
        if sample.stage2.sample_id != row["sample_id"] or sample.answer != row["reference"]:
            raise ValueError("Baseline Development sample identity drift")
    audit_result = {
        "status": "PASS",
        "train_records": 23999,
        "development_records": 2283,
        "config_sha256": args.sha256,
        "parent_checkpoint_sha256": config["parent_checkpoint"]["sha256"],
        "test_forwards": 0,
        "formal_model_replacement": False,
        "optimizer_policy": config["optimizer_policy"],
    }
    print(json.dumps(audit_result), flush=True)
    if args.audit_only:
        return

    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "audit.json", audit_result)

    def status(phase: str, **values: Any) -> None:
        report = {
            "phase": phase,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "test_forwards": 0,
            **values,
        }
        write_json(output / "state.json", report)
        print(json.dumps(report), flush=True)

    try:
        status("LOADING_REPAIR_V1")
        seed_everything(config["seed"])
        vocabulary = ConceptVocabulary.load(runtime["concept_vocabulary"])
        model = _load_frozen_model(
            argparse.Namespace(
                **runtime,
                checkpoint=initial_checkpoint,
                qwen_model=ROOT / source["qwen_model"],
            ),
            vocabulary,
        )
        _, names, checkpoint_names = _parameter_groups(model)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        restore_repair_state(
            model, payload, checkpoint_names, config["source_config"]["sha256"]
        )
        del payload
        collator = VisionLanguageCollator(vocabulary)
        status("RELOAD_REPLAY", parameter_updates=0)
        replay_path = output / "reload_predictions.json"
        evaluate(model, development[:32], collator, replay_path)
        replay = compare_replay(
            baseline["predictions"][:32], json.loads(replay_path.read_text())["predictions"]
        )
        write_json(output / "reload_check.json", replay)
        if replay["status"] != "PASS":
            raise RuntimeError("Reload predictions differ; refusing any training updates")

        training = [sanitize_sample(sample) for sample in cache["train"]]
        loader = DataLoader(
            training,
            batch_size=4,
            shuffle=True,
            generator=torch.Generator().manual_seed(config["seed"]),
            collate_fn=collator,
            num_workers=0,
        )
        _set_phase(model, names, train_adaptation=True)
        parameters = dict(model.named_parameters())
        optimizer = torch.optim.AdamW(
            [
                {"params": [parameters[name] for name in names[group]], "lr": rate}
                for group, rate in config["learning_rates"].items()
            ],
            weight_decay=0.01,
        )
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        updates = 0
        update_loss = 0.0
        status("TRAINING", optimizer_updates=0, target_updates=188)
        for micro_step, batch in enumerate(loader, start=1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(batch.to("cuda"))
                loss, _ = objective_aligned_loss(
                    result,
                    objective="sample-balanced",
                    auxiliary_weight=float(model.auxiliary_weight),
                )
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite continuation loss")
            denominator = accumulation_denominator(micro_step, len(loader))
            (loss / denominator).backward()
            update_loss += float(loss.detach()) / denominator
            if micro_step % 32 == 0 or micro_step == len(loader):
                norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if not torch.isfinite(norm):
                    raise RuntimeError("Non-finite continuation gradient")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                status(
                    "TRAINING",
                    optimizer_updates=updates,
                    target_updates=188,
                    update_mean_loss=update_loss,
                )
                update_loss = 0.0
        if updates != 188:
            raise ValueError("Continuation deviated from its fixed budget")
        repair_state = {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
            if name in checkpoint_names
        }
        if any(not torch.isfinite(value).all() for value in repair_state.values()):
            raise RuntimeError("Refusing to save non-finite parameters")
        torch.save(
            {
                "trainable_model": repair_state,
                "optimizer_state": optimizer.state_dict(),
                "semantic_progress": 1.0,
                "generation_padding": "left",
                "input_concepts": "unavailable",
                "optimizer_updates": updates,
                "cumulative_repair_updates": 376,
                "cumulative_updates_including_formal_parent": 1128,
                "optimizer_policy": config["optimizer_policy"],
                "scope": config["scope"],
                "config_sha256": args.sha256,
                "parent_checkpoint_sha256": config["parent_checkpoint"]["sha256"],
            },
            output / "checkpoint_repair.pt",
        )
        status("DEVELOPMENT_AFTER", optimizer_updates=updates)
        evaluate(model, development, collator, output / "development_after.json")
        after = json.loads((output / "development_after.json").read_text())
        comparison = compare_replay(baseline["predictions"], after["predictions"])
        write_json(
            output / "comparison.json",
            {
                "scope": "Exploratory Development only; not equal-budget formal Track B",
                "baseline": config["baseline_development"],
                "before": baseline["metrics"],
                "after": after["metrics"],
                "prediction_changes": 2283 - comparison["exact_prediction_matches"],
                "cohort_identity_match": True,
                "test_forwards": 0,
                "formal_model_replacement": False,
            },
        )
        write_json(
            output / "completion.json",
            {
                "status": "DEVELOPMENT_CONTINUATION_COMPLETED",
                "optimizer_updates": updates,
                "cumulative_repair_updates": 376,
                "test_forwards": 0,
                "formal_model_replacement": False,
                "checkpoint_sha256": sha256_file(output / "checkpoint_repair.pt"),
            },
        )
        status("COMPLETED", optimizer_updates=updates)
    except Exception as error:
        status("FAILED", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
