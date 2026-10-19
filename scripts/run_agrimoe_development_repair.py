"""Fixed-budget exploratory Train/Development repair; no Retained Test mode."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.evaluation.formal_vlm import score_prediction_rows
from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss
from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
from scripts.evaluate_agrimoe_track_b_calibration import _load_frozen_model
from scripts.run_agrimoe_track_b import _parameter_groups, _set_phase, seed_everything

ROOT = Path(__file__).resolve().parents[1]


def checked(entry):
    path = ROOT / entry["path"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Repair artifact drift: {path}")
    return path


def diagnostic_subset(samples):
    buckets = defaultdict(list)
    for sample in samples:
        key = (sample.stage2.sample_id.split("::")[0], sample.stage2.semantics.task_id)
        buckets[key].append(sample)
    if len(buckets) != 12:
        raise ValueError("Expected twelve Development dataset-task buckets")
    return [
        sample
        for key in sorted(buckets)
        for sample in sorted(buckets[key], key=lambda item: item.stage2.sample_id)[:16]
    ]


@torch.no_grad()
def evaluate(model, samples, collator, output):
    model.eval()
    rows = []
    offset = 0
    for batch in DataLoader(samples, batch_size=4, shuffle=False, collate_fn=collator):
        predictions = model.generate(batch.to("cuda"), max_new_tokens=96)
        for sample, prediction in zip(samples[offset : offset + len(predictions)], predictions):
            rows.append(
                {
                    "sample_id": sample.stage2.sample_id,
                    "question_id": sample.stage2.sample_id,
                    "dataset": sample.stage2.sample_id.split("::")[0],
                    "task_category": str(sample.stage2.semantics.task_id),
                    "reference": sample.answer,
                    "prediction": prediction,
                    "answer_mode": sample.answer_mode,
                    "options": list(sample.options),
                    "valid_letters": list(sample.valid_letters),
                }
            )
        offset += len(predictions)
        if offset % 64 == 0:
            print(f"{output.stem}: {offset}/{len(samples)}", flush=True)
    if len(rows) != len(samples):
        raise ValueError("Development prediction count mismatch")
    metrics = {
        key: value for key, value in score_prediction_rows(rows).items() if key != "per_sample"
    }
    output.write_text(
        json.dumps({"scope": "Development only", "metrics": metrics, "predictions": rows}, indent=2)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if sha256_file(args.config) != args.sha256:
        raise ValueError("Configuration hash mismatch")
    config = json.loads(args.config.read_text())
    if config["test_allowed"] is not False or config["holdout_allowed"] is not False:
        raise PermissionError("Repair cannot authorize Test or Holdout")
    for entry in config["implementation"]:
        checked(entry)
    cache_path = checked(config["cache"])
    audit = json.loads(checked(config["cache_audit"]).read_text())
    if audit["status"] != "PASS" or audit["sealed_test_used"] is not False:
        raise PermissionError("Requires Train/Calibration-only cache audit")
    if audit["cache_sha256"] != config["cache"]["sha256"]:
        raise ValueError("Cache audit hash mismatch")
    cache = load_private_mmap_cache(cache_path)
    if cache["provenance"]["selection"]["sealed_test_used"] is not False:
        raise PermissionError("Cache provenance violates Development boundary")
    if len(cache["train"]) != 23999 or len(cache["calibration"]) != 2283:
        raise ValueError("Train/Development count drift")
    checkpoint = checked(config["parent_checkpoint"])
    runtime = {name: checked(entry) for name, entry in config["runtime"].items()}
    for name, expected in config["language_files"].items():
        if sha256_file(ROOT / config["qwen_model"] / name) != expected:
            raise ValueError(f"Language model drift: {name}")
    subset = diagnostic_subset(cache["calibration"])
    audit_result = {
        "train_records": len(cache["train"]),
        "development_records": len(cache["calibration"]),
        "diagnostic_records": len(subset),
        "test_forwards": 0,
        "train_with_crop_or_disease": sum(
            bool(sample.stage2.semantics.crop or sample.stage2.semantics.disease)
            for sample in cache["train"]
        ),
        "development_with_crop_or_disease": sum(
            bool(sample.stage2.semantics.crop or sample.stage2.semantics.disease)
            for sample in cache["calibration"]
        ),
    }
    print(json.dumps(audit_result), flush=True)
    if args.audit_only:
        return
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(audit_result, indent=2))
    seed_everything(config["seed"])
    vocabulary = ConceptVocabulary.load(runtime["concept_vocabulary"])
    model = _load_frozen_model(
        argparse.Namespace(
            **runtime,
            checkpoint=checkpoint,
            qwen_model=ROOT / config["qwen_model"],
        ),
        vocabulary,
    )
    _, names, checkpoint_names = _parameter_groups(model)
    collator = VisionLanguageCollator(vocabulary)
    cases = [
        ("01_oracle_raw_right", subset, False, 0.0),
        (
            "02_blind_raw_right",
            [sanitize_sample(sample, format_question=False) for sample in subset],
            False,
            0.0,
        ),
        ("03_blind_formatted_right", [sanitize_sample(sample) for sample in subset], False, 0.0),
        ("04_blind_formatted_left", [sanitize_sample(sample) for sample in subset], True, 0.0),
        (
            "05_blind_formatted_left_semantic",
            [sanitize_sample(sample) for sample in subset],
            True,
            1.0,
        ),
    ]
    from types import MethodType

    for label, samples, repair, progress in cases:
        model._language_inputs = MethodType(QwenVisionLanguageBridge._language_inputs, model)
        if repair:
            install_generation_repair(model)
        model.moe_controller.set_training_progress(progress)
        evaluate(model, samples, collator, output / f"{label}.json")
    cleaned_development = [sanitize_sample(sample) for sample in cache["calibration"]]
    evaluate(model, cleaned_development, collator, output / "development_before.json")
    training = [sanitize_sample(sample) for sample in cache["train"]]
    generator = torch.Generator().manual_seed(config["seed"])
    loader = DataLoader(
        training,
        batch_size=4,
        shuffle=True,
        generator=generator,
        collate_fn=collator,
        num_workers=0,
    )
    _set_phase(model, names, train_adaptation=True)
    parameters = dict(model.named_parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": [parameters[name] for name in names[group]], "lr": learning_rate}
            for group, learning_rate in config["learning_rates"].items()
        ],
        weight_decay=0.01,
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    updates = 0
    for micro_step, batch in enumerate(loader, start=1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(batch.to("cuda"))
            loss, _ = objective_aligned_loss(
                result, objective="sample-balanced", auxiliary_weight=float(model.auxiliary_weight)
            )
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite repair training loss")
        group_start = ((micro_step - 1) // 32) * 32
        (loss / min(32, len(loader) - group_start)).backward()
        if micro_step % 32 == 0 or micro_step == len(loader):
            norm = torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                1.0,
            )
            if not torch.isfinite(norm):
                raise RuntimeError("Non-finite repair gradient")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            if updates % 10 == 0:
                print(f"repair update={updates}/188 loss={float(loss):.6f}", flush=True)
    if updates != 188:
        raise ValueError("Repair exceeded fixed one-epoch budget")
    torch.save(
        {
            "trainable_model": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
                if name in checkpoint_names
            },
            "semantic_progress": 1.0,
            "generation_padding": "left",
            "input_concepts": "unavailable",
            "optimizer_updates": updates,
            "scope": "Exploratory Train-only continuation; not formal Track B",
            "config_sha256": args.sha256,
        },
        output / "checkpoint_repair.pt",
    )
    evaluate(model, cleaned_development, collator, output / "development_after.json")
    (output / "completion.json").write_text(
        json.dumps(
            {
                "status": "DEVELOPMENT_REPAIR_COMPLETED",
                "optimizer_updates": updates,
                "test_forwards": 0,
                "formal_model_replacement": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
