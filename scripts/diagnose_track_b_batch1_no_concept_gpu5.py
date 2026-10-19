#!/usr/bin/env python3
"""Frozen Train-only no-concept A/B/A repeat at batch=1; no scoring references."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
from pathlib import Path

from agrimoe.data.stage4_cache import sha256_file
from scripts.audit_track_b_train_only_factors import (
    GPU5_UUID,
    ROOT,
    SEEDS,
    build_visual_samples,
    checked,
    public_job,
    read_jsonl,
    write_json,
)


def select_no_concept(public: list[dict]) -> list[dict]:
    rows = [r for r in public if not r["oracle_crop"] and not r["oracle_disease"]]
    if len(public) != 72 or len(rows) != 18 or len({r["image_sha256"] for r in rows}) != 18:
        raise ValueError("Expected exactly 18 unique unseen Train images with no oracle concept")
    return rows


def run(parent: dict, output: Path, seed: int) -> None:
    from argparse import Namespace

    import torch

    from agrimoe.data import ConceptVocabulary, VisionLanguageBatch, VisionLanguageCollator
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.evaluate_agrimoe_track_b_calibration import _load_frozen_model

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU5_UUID or seed not in SEEDS:
        raise PermissionError("Batch-one diagnostic is registered on GPU5/Track B seeds only")
    records = select_no_concept(public_job(output, 72))
    root = output / f"batch1_no_concept_seed_{seed}"
    if root.exists():
        raise FileExistsError(root)
    samples = build_visual_samples(parent, records)
    torch.manual_seed(seed)
    random.seed(seed)
    vocabulary = ConceptVocabulary.load(checked(parent["concept_vocabulary"]))
    model = _load_frozen_model(
        Namespace(
            qwen_model=Path(parent["qwen_model"]),
            concept_vocabulary=checked(parent["concept_vocabulary"]),
            query_config=checked(parent["query_config"]),
            moe_config=checked(parent["moe_config"]),
            checkpoint=checked(parent["checkpoints"][str(seed)]),
        ),
        vocabulary,
    ).eval()
    collator = VisionLanguageCollator(vocabulary)
    root.mkdir(parents=True, exist_ok=False)
    path = root / "predictions_reference_free.jsonl"
    with torch.inference_mode(), path.open("x") as stream:
        for record, sample in zip(records, samples):
            clean = sanitize_sample(sample, format_question=False)
            if (
                sample.question != clean.question
                or sample.stage2.visual_tokens is not clean.stage2.visual_tokens
                or sample.stage2.semantics.crop
                or sample.stage2.semantics.disease
                or clean.stage2.semantics.crop
                or clean.stage2.semantics.disease
            ):
                raise ValueError("No-concept A/B samples do not have the same public inputs")
            model.moe_controller.set_training_progress(0.0)
            model.requires_grad_(False)
            for arm, incoming in (
                ("A1_original", sample),
                ("B_sanitized", clean),
                ("A2_repeat", sample),
            ):
                batch = collator([incoming])
                blind = VisionLanguageBatch(
                    batch.stage2,
                    batch.questions,
                    ("",),
                    batch.answer_modes,
                    batch.options,
                    batch.valid_letters,
                )
                prediction = model.generate(blind.to("cuda:0"), max_new_tokens=96)[0]
                stream.write(
                    json.dumps(
                        {
                            "sample_id": record["sample_id"],
                            "arm": arm,
                            "prediction": str(prediction).strip(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                stream.flush()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    rows = read_jsonl(path)
    if len(rows) != 54:
        raise ValueError("Batch1 no-concept A/B/A output incomplete")
    by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        by_id.setdefault(row["sample_id"], {})[row["arm"]] = row["prediction"]
    if len(by_id) != 18 or any(
        set(v) != {"A1_original", "B_sanitized", "A2_repeat"} for v in by_id.values()
    ):
        raise ValueError("No-concept A/B/A outputs do not cover registered pairs")
    report = {
        "status": "TRAIN_ONLY_BATCH1_NO_CONCEPT_COMPLETE",
        "seed": seed,
        "samples": 18,
        "model_forwards": 54,
        "parameter_updates": 0,
        "test_forwards": 0,
        "A1_vs_B_changed": sum(v["A1_original"] != v["B_sanitized"] for v in by_id.values()),
        "A1_vs_A2_changed": sum(v["A1_original"] != v["A2_repeat"] for v in by_id.values()),
        "prediction_sha256": sha256_file(path),
    }
    write_json(root / "completion.json", report)
    print(json.dumps(report), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if sha256_file(args.protocol) != args.sha256:
        raise ValueError("Batch-one diagnostic protocol changed")
    config = json.loads(args.protocol.read_text())
    if (
        config.get("status") != "TRACK_B_BATCH1_NO_CONCEPT_TRAIN_ONLY_REGISTERED"
        or config.get("test_allowed") is not False
    ):
        raise PermissionError("Batch-one diagnostic requires Train-only lock")
    for entry in config["implementation"]:
        checked(entry)
    parent_path = checked(config["parent_protocol"])
    parent = json.loads(parent_path.read_text())
    if (
        parent["status"] != "TRACK_B_TRAIN_ONLY_UNSEEN_CONTRACT_FACTOR_REGISTERED"
        or parent["test_allowed"] is not False
        or parent["output"] != config["parent_output"]
    ):
        raise PermissionError("Batch-one diagnostic parent identity differs")
    run(parent, ROOT / parent["output"], args.seed)


if __name__ == "__main__":
    main()
