#!/usr/bin/env python3
"""Run the registered Train-only label-free Query pilot and one validation gate."""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import replace
from pathlib import Path

from agrimoe.data.stage4_cache import sha256_file
from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
from scripts.audit_track_b_train_only_factors import (
    GPU5_UUID,
    ROOT,
    build_visual_samples,
    checked,
    write_json,
)
from scripts.smoke_track_b_label_free_multistep_gpu5 import fork_query, trainable_parameters

STATUS = "TRACK_B_LABEL_FREE_PILOT_REGISTERED"


def load_records(split_dir: Path, name: str, manifest: dict, *, public: bool) -> list[dict]:
    path = split_dir / f"{name}_{'public' if public else 'references'}.json"
    key = f"{name}_{'public' if public else 'references'}_sha256"
    if sha256_file(path) != manifest[key]:
        raise ValueError(f"Frozen split file changed: {path}")
    payload = json.loads(path.read_text())
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Invalid records in {path}")
    return records


def make_samples(config: dict, parent: dict, rows: list[dict], answers: dict[str, str]):
    """Build label-free samples; answers are used only as teacher-forcing targets."""
    visual_rows = [dict(row, oracle_crop=[], oracle_disease=[]) for row in rows]
    samples = build_visual_samples(parent, visual_rows)
    output = []
    from agrimoe.evaluation.formal_vlm import build_formal_prompt

    for row, sample in zip(rows, samples):
        answer = answers.get(row["sample_id"], "[Train-only reference withheld]")
        blind = sanitize_sample(replace(sample, answer=answer), format_question=False)
        prompt = build_formal_prompt(
            blind.question,
            answer_mode=blind.answer_mode,
            options=blind.options,
            valid_letters=blind.valid_letters,
        ).user
        output.append(replace(blind, question=prompt))
    return output


def attach_text_embeddings(model, samples):
    embeddings = model.encode_questions(
        tuple(
            "Task: " + sample.stage2.semantics.task_description + "\nQuestion: " + sample.question
            for sample in samples
        )
    )
    return [
        replace(sample, stage2=replace(sample.stage2, text_embedding=embeddings[index]))
        for index, sample in enumerate(samples)
    ]


def prediction_rows(model, samples, rows, vocabulary, *, batch_size: int, label: str) -> list[dict]:
    import torch

    from agrimoe.data import VisionLanguageCollator

    collator = VisionLanguageCollator(vocabulary)
    predictions: list[dict] = []
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(samples), batch_size):
            batch_samples = samples[offset : offset + batch_size]
            batch = collator(batch_samples).to("cuda:0")
            if batch.stage2.concept_mask.any() or not batch.stage2.text_mask.all():
                raise RuntimeError("Validation/pilot input violates label-free Query contract")
            generated = model.generate(batch, max_new_tokens=96)
            if len(generated) != len(batch_samples):
                raise RuntimeError(f"Incomplete {label} generation batch")
            for row, prediction in zip(rows[offset : offset + batch_size], generated):
                predictions.append(
                    {
                        "sample_id": row["sample_id"],
                        "answer_mode": row["answer_mode"],
                        "dataset": "PlantExpertVQA",
                        "task_category": row["source_category"],
                        "prediction": str(prediction).strip(),
                        "options": [],
                        "valid_letters": [],
                    }
                )
    if [row["sample_id"] for row in predictions] != [row["sample_id"] for row in rows]:
        raise RuntimeError(f"{label} predictions are not source ordered")
    return predictions


def train_candidate(model, samples, vocabulary, config: dict) -> dict:
    import torch

    from agrimoe.data import VisionLanguageCollator
    from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss

    collator = VisionLanguageCollator(vocabulary)
    gate, projection, names = trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": [gate], "lr": config["gate_lr"], "weight_decay": 0.0},
            {
                "params": list(projection.parameters()),
                "lr": config["projection_lr"],
                "weight_decay": 0.0,
            },
        ]
    )
    micro = config["micro_batch"]
    accumulation = config["accumulation_steps"]
    steps = config["optimizer_steps"]
    expected = micro * accumulation * steps
    if len(samples) != expected:
        raise ValueError(f"fit count {len(samples)} does not equal fixed budget {expected}")
    losses = []
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        for part in range(accumulation):
            offset = (step * accumulation + part) * micro
            batch = collator(samples[offset : offset + micro]).to("cuda:0")
            if batch.stage2.concept_mask.any() or not batch.stage2.text_mask.all():
                raise RuntimeError("Fit input violates label-free Query contract")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(batch)
                loss, _ = objective_aligned_loss(
                    result,
                    objective=config["objective"],
                    auxiliary_weight=float(model.auxiliary_weight),
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at optimizer step {step}")
            (loss / accumulation).backward()
            losses.append(float(loss.detach()))
        trainable = [gate, *projection.parameters()]
        if any(parameter.grad is None for parameter in trainable):
            raise RuntimeError(f"Missing gradient at optimizer step {step}")
        if not all(torch.isfinite(parameter.grad).all() for parameter in trainable):
            raise RuntimeError(f"Nonfinite gradient at optimizer step {step}")
        torch.nn.utils.clip_grad_norm_(trainable, config["max_grad_norm"])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return {
        "optimizer_steps": steps,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_mean": sum(losses) / len(losses),
        "trainable_parameter_names": names,
        "final_gate": float(gate.detach()),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


def score_with_references(predictions: list[dict], references: list[dict]) -> dict:
    from agrimoe.evaluation.formal_vlm import score_prediction_rows

    reference_map = {row["sample_id"]: row["answer"] for row in references}
    if len(reference_map) != len(references):
        raise ValueError("Duplicate validation reference sample_id")
    rows = []
    for prediction in predictions:
        if prediction["sample_id"] not in reference_map:
            raise ValueError("Prediction/reference identity mismatch")
        rows.append({**prediction, "reference": reference_map[prediction["sample_id"]]})
    return score_prediction_rows(rows)


def paired_delta(candidate: dict, parent: dict, metric: str) -> float:
    left = {row["sample_id"]: row for row in candidate["per_sample"]}
    right = {row["sample_id"]: row for row in parent["per_sample"]}
    if left.keys() != right.keys():
        raise ValueError("Parent and candidate validation IDs differ")
    return sum(float(left[key][metric]) - float(right[key][metric]) for key in left) / len(left)


def run(config: dict) -> None:
    from argparse import Namespace

    import torch

    from agrimoe.data import ConceptVocabulary
    from scripts.evaluate_agrimoe_track_b_calibration import _load_frozen_model

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU5_UUID:
        raise PermissionError("Only registered physical GPU5 may run this pilot")
    output = ROOT / config["output"]
    if output.exists():
        raise FileExistsError(output)
    free_mib = torch.cuda.mem_get_info(device="cuda:0")[0] / 2**20
    if free_mib < config["minimum_free_mib"]:
        raise RuntimeError(f"GPU5 has only {free_mib:.0f} MiB free; pilot not started")
    torch.cuda.set_per_process_memory_fraction(config["max_gpu_memory_fraction"], device="cuda:0")
    parent = json.loads(checked(config["parent_protocol"]).read_text())
    split_dir = ROOT / config["split_dir"]
    manifest = json.loads(checked(config["split_manifest"]).read_text())
    if (
        manifest.get("status") != "TRAIN_ONLY_FIT_VALIDATION_FROZEN"
        or manifest.get("selected_prior_image_overlap") != 0
        or manifest.get("test_forwards") != 0
        or manifest.get("optimizer_updates") != 0
    ):
        raise PermissionError("Frozen Train-only split is not authorized")
    fit_rows = load_records(split_dir, "fit", manifest, public=True)
    validation_rows = load_records(split_dir, "validation", manifest, public=True)
    fit_references = load_records(split_dir, "fit", manifest, public=False)
    if len(fit_rows) != config["fit_count"] or len(validation_rows) != config["validation_count"]:
        raise ValueError("Frozen pilot count changed")
    if len({row["image_sha256"] for row in fit_rows + validation_rows}) != len(fit_rows) + len(
        validation_rows
    ):
        raise ValueError("Fit and validation image identities overlap")
    fit_answers = {row["sample_id"]: row["answer"] for row in fit_references}
    if set(fit_answers) != {row["sample_id"] for row in fit_rows}:
        raise ValueError("Fit references do not align with fit public records")
    seed = config["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    vocabulary = ConceptVocabulary.load(checked(parent["concept_vocabulary"]))
    runtime = Namespace(
        qwen_model=Path(parent["qwen_model"]),
        concept_vocabulary=checked(parent["concept_vocabulary"]),
        query_config=checked(parent["query_config"]),
        moe_config=checked(parent["moe_config"]),
        checkpoint=checked(parent["checkpoints"][str(seed)]),
    )
    # Visual tokenization is frozen and is run once for fit and validation identities.
    fit_samples = make_samples(config, parent, fit_rows, fit_answers)
    validation_samples = make_samples(config, parent, validation_rows, {})
    model = _load_frozen_model(runtime, vocabulary).eval()
    install_generation_repair(model)
    fork_query(model)
    model.moe_controller.set_training_progress(1.0)
    fit_samples = attach_text_embeddings(model, fit_samples)
    validation_samples = attach_text_embeddings(model, validation_samples)
    training_report = train_candidate(model, fit_samples, vocabulary, config)
    output.mkdir(parents=True, exist_ok=False)
    # Save only the registered trainable fork tensors; the parent remains immutable.
    candidate_state = {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    torch.save(
        {
            "status": "TRAIN_ONLY_LABEL_FREE_QUERY_PILOT_CHECKPOINT",
            "seed": seed,
            "state": candidate_state,
            "parent_checkpoint_sha256": parent["checkpoints"][str(seed)]["sha256"],
            "config_sha256": config["config_sha256"],
        },
        output / "candidate_trainable.pt",
    )
    # Candidate predictions are sealed before validation references are read.
    candidate_predictions = prediction_rows(
        model,
        validation_samples,
        validation_rows,
        vocabulary,
        batch_size=config["eval_batch_size"],
        label="candidate validation",
    )
    candidate_path = output / "candidate_validation_predictions.json"
    write_json(candidate_path, {"status": "PREDICTIONS_SEALED", "records": candidate_predictions})
    del model
    torch.cuda.empty_cache()
    parent_model = _load_frozen_model(runtime, vocabulary).eval()
    install_generation_repair(parent_model)
    parent_model.moe_controller.set_training_progress(1.0)
    parent_validation_samples = make_samples(config, parent, validation_rows, {})
    parent_validation_samples = attach_text_embeddings(parent_model, parent_validation_samples)
    parent_predictions = prediction_rows(
        parent_model,
        parent_validation_samples,
        validation_rows,
        vocabulary,
        batch_size=config["eval_batch_size"],
        label="parent validation",
    )
    parent_path = output / "parent_validation_predictions.json"
    write_json(parent_path, {"status": "PREDICTIONS_SEALED", "records": parent_predictions})
    write_json(
        output / "prediction_completion.json",
        {
            "status": "BOTH_VALIDATION_PREDICTIONS_SEALED",
            "candidate_sha256": sha256_file(candidate_path),
            "parent_sha256": sha256_file(parent_path),
            "development_forwards": 0,
            "test_forwards": 0,
        },
    )
    # Only after both prediction files are sealed are validation references accessed.
    validation_references = load_records(split_dir, "validation", manifest, public=False)
    candidate_metrics = score_with_references(candidate_predictions, validation_references)
    parent_metrics = score_with_references(parent_predictions, validation_references)
    del parent_model
    torch.cuda.empty_cache()
    deltas = {
        metric: paired_delta(candidate_metrics, parent_metrics, metric)
        for metric in ("task_correct", "exact_match", "token_f1", "rouge_l")
    }
    gates = {}
    # Use the explicit answer-mode subsets rather than inferring by category names.
    short_delta = paired_delta_for_mode(candidate_metrics, parent_metrics, "short", "task_correct")
    generation_delta = paired_delta_for_mode(
        candidate_metrics, parent_metrics, "generation", "token_f1"
    )
    gates["generation_token_f1_delta_at_least_0.01"] = (
        generation_delta >= config["minimum_generation_token_f1_delta"]
    )
    gates["short_task_correct_delta_at_least_minus_1_over_48"] = short_delta >= -1.0 / 48.0
    gates["macro_task_delta_at_least_minus_0.03"] = (
        candidate_metrics["macro_task"]["task_correct"]
        - parent_metrics["macro_task"]["task_correct"]
        >= -config["maximum_macro_task_drop"]
    )
    report = {
        "status": "TRAIN_ONLY_LABEL_FREE_QUERY_PILOT_COMPLETE",
        "seed": seed,
        "fit_count": len(fit_rows),
        "validation_count": len(validation_rows),
        "training": training_report,
        "candidate_metrics": candidate_metrics,
        "parent_metrics": parent_metrics,
        "paired_deltas": deltas,
        "mode_deltas": {"generation_token_f1": generation_delta, "short_task_correct": short_delta},
        "gates": gates,
        "promote": all(gates.values()),
        "validation_references_read_after_predictions": True,
        "development_forwards": 0,
        "test_forwards": 0,
        "config_sha256": config["config_sha256"],
    }
    write_json(output / "pilot_report.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def paired_delta_for_mode(candidate: dict, parent: dict, mode: str, metric: str) -> float:
    left = {row["sample_id"]: row for row in candidate["per_sample"] if row["answer_mode"] == mode}
    right = {row["sample_id"]: row for row in parent["per_sample"] if row["answer_mode"] == mode}
    if not left or left.keys() != right.keys():
        raise ValueError(f"Mode rows do not align for {mode}")
    return sum(float(left[key][metric]) - float(right[key][metric]) for key in left) / len(left)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if sha256_file(args.config) != args.sha256:
        raise ValueError("Pilot config SHA-256 mismatch")
    config = json.loads(args.config.read_text())
    config["config_sha256"] = args.sha256
    if (
        config.get("status") != STATUS
        or config.get("test_allowed") is not False
        or config.get("holdout_allowed") is not False
        or config.get("seed") != 20260911
        or config.get("fit_count") != 1152
        or config.get("validation_count") != 144
        or config.get("micro_batch") != 2
        or config.get("accumulation_steps") != 8
        or config.get("optimizer_steps") != 72
        or config.get("gate_lr") != 1e-4
        or config.get("projection_lr") != 1e-5
        or config.get("gpu_uuid") != GPU5_UUID
        or not 0 < config.get("max_gpu_memory_fraction", 0) <= 0.35
        or config.get("minimum_free_mib", 0) < 18000
    ):
        raise PermissionError("Pilot configuration differs from the registered Train-only contract")
    for entry in config["implementation"]:
        checked(entry)
    run(config)


if __name__ == "__main__":
    main()
