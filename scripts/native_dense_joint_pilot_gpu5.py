#!/usr/bin/env python3
"""Source-answer-preserving native Dense joint pilot; no agricultural modules or Test reads."""

from __future__ import annotations

import argparse
import gc
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts import run_w35_native_dense_fallback_gpu5 as native
from scripts.prepare_w35_candidate_head_pilot import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_FIELDS = (
    "sample_id",
    "image_path",
    "image_sha256",
    "pair_id",
    "question",
    "source_category",
    "task_id",
    "dataset",
    "split",
    "answer_mode",
)
OUTPUT_INSTRUCTION = (
    "Answer the question directly using the image. Include the requested details, "
    "but do not add unrelated explanations or additional conversation turns."
)


def checked(spec):
    p = Path(spec["path"])
    p = p if p.is_absolute() else ROOT / p
    if digest(p) != spec["sha256"]:
        raise ValueError(f"Joint pilot input changed: {p}")
    return p


def prompt_for(row):
    from agrimoe.evaluation.formal_vlm import COMMON_SYSTEM_PROMPT, FormalPrompt

    return FormalPrompt(
        system=COMMON_SYSTEM_PROMPT,
        user=row["question"].strip() + "\n" + OUTPUT_INSTRUCTION,
        answer_mode=row["answer_mode"],
        max_new_tokens=96,
    )


def prepare(config):
    import torch

    # Legal previously audited Train fits can be reused; consumed evaluation
    # images never become validation, and the new fit and validation are disjoint.
    source = torch.load(checked(config["source_manifest"]), map_location="cpu", weights_only=False)
    if source.get("status") != "QWEN25_VL7B_RGB_PLANTEXPERT80K_TRAIN_MANIFEST_FROZEN":
        raise PermissionError("Wrong Train source")
    old = json.loads(checked(config["historical_registry"]).read_text())["records"]
    forbidden = {r["image_sha256"] for r in old}
    feedback = {
        r["image_sha256"]
        for r in old
        if any(
            word in m.casefold()
            for m in r["memberships"]
            for word in ("formal_registry", "development", "calibration", "holdout", "confirmation")
        )
    }
    additional = config["additional_public_exclusions"]
    for spec in additional:
        payload = json.loads(checked(spec).read_text())
        for r in payload.get("records", []):
            if r.get("image_sha256"):
                forbidden.add(r["image_sha256"])
                # Prior legitimate training support may be reused by a new
                # native model. It is never eligible for novel validation.
                is_fit = Path(spec["path"]).name == "fit_public.json" or r.get("partition") == "fit"
                if not is_fit:
                    feedback.add(r["image_sha256"])
    # New validation comes from source Train and excludes all historical support.
    # Source parquet labels are accessed only as Train-source annotations, not to
    # choose prediction-dependent examples or rewrite answer strings.
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq

    parquet = checked(config["source_parquet"])
    image_root = parquet.parents[1]
    candidates = []
    used_paths = {str(Path(p).resolve()) for r in old for p in r["all_registry_paths"]}
    wanted = set(config["validation_quotas"])
    for batch in pq.ParquetFile(parquet).iter_batches(
        batch_size=25000, columns=["qa_id", "image_path", "question_text", "question_category"]
    ):
        for r in batch.to_pylist():
            if r["question_category"] not in wanted:
                continue
            path = (image_root / str(r["image_path"])).resolve()
            if str(path) in used_paths or not path.is_file():
                continue
            candidates.append(
                {
                    "sample_id": str(r["qa_id"]),
                    "image_path": str(path),
                    "question": str(r["question_text"]),
                    "source_category": r["question_category"],
                }
            )
    paths = sorted({r["image_path"] for r in candidates})
    with ThreadPoolExecutor(max_workers=8) as pool:
        content = dict(zip(paths, pool.map(lambda p: digest(Path(p)), paths)))
    by_category = defaultdict(list)
    seen = set()
    category_task = {
        "General Health Assessment": 2,
        "Plant Species Identification": 1,
        "Comprehensive Description": 0,
        "Specific Disease Identification": 3,
        "Visual Attribute Grounding": 4,
    }
    for r in sorted(candidates, key=lambda row: row["sample_id"]):
        h = content[r["image_path"]]
        key = (r["source_category"], h)
        if h in forbidden or key in seen:
            continue
        seen.add(key)
        r.update(
            image_sha256=h,
            pair_id="native-joint:" + h,
            task_id=category_task[r["source_category"]],
            dataset="PlantExpertVQA",
            split="train",
            answer_mode="short"
            if r["source_category"] in ("General Health Assessment", "Plant Species Identification")
            else "generation",
        )
        by_category[r["source_category"]].append(r)
    import hashlib

    def rank(r):
        return hashlib.sha256(("native-joint-v1|" + r["image_sha256"]).encode()).hexdigest()

    validation = []
    used = set()
    for cat, count in sorted(config["validation_quotas"].items()):
        rows = [r for r in sorted(by_category[cat], key=rank) if r["image_sha256"] not in used]
        if len(rows) < count:
            raise ValueError(f"Novel validation capacity insufficient: {cat}: {len(rows)}")
        validation.extend(rows[:count])
        used.update(r["image_sha256"] for r in rows[:count])
    fit = []
    for cat, count in sorted(config["fit_quotas"].items()):
        rows = [
            r
            for r in source["records"]
            if r["source_category"] == cat
            and r["split"] == "train"
            and r["image_sha256"] not in feedback
            and r["image_sha256"] not in used
        ]
        rows = sorted(rows, key=rank)
        if len(rows) < count:
            raise ValueError(f"Train fit capacity insufficient: {cat}: {len(rows)}")
        fit.extend(rows[:count])
        used.update(r["image_sha256"] for r in rows[:count])
    # Fit targets unchanged; only the instruction contract changes.
    fit_refs = [{"sample_id": r["sample_id"], "answer": r["answer"]} for r in fit]
    val_ids = {r["sample_id"] for r in validation}
    val_refs = []
    for batch in pq.ParquetFile(parquet).iter_batches(
        batch_size=25000, columns=["qa_id", "answer"]
    ):
        for r in batch.to_pylist():
            if str(r["qa_id"]) in val_ids:
                val_refs.append({"sample_id": str(r["qa_id"]), "answer": str(r["answer"])})
    if len(val_refs) != len(val_ids):
        raise ValueError("Train validation reference identity mismatch")
    out = ROOT / config["data_output"]
    out.mkdir(parents=True, exist_ok=False)
    for name, rows, refs in [("fit", fit, fit_refs), ("validation", validation, val_refs)]:
        write_json(
            out / f"{name}_public.json",
            {
                "status": "TRAIN_ONLY_PUBLIC",
                "records": [{k: r[k] for k in PUBLIC_FIELDS} for r in rows],
            },
        )
        write_json(
            out / f"{name}_references.json", {"status": "TRAIN_ONLY_REFERENCES", "records": refs}
        )
    files = {p.name: digest(p) for p in out.iterdir()}
    write_json(
        out / "manifest.json",
        {
            "status": "NATIVE_DENSE_JOINT_TRAIN_FOLD_FROZEN",
            "file_sha256": files,
            "fit_count": len(fit),
            "validation_count": len(validation),
            "fit_categories": dict(Counter(r["source_category"] for r in fit)),
            "validation_categories": dict(Counter(r["source_category"] for r in validation)),
            "exact_image_overlap": 0,
            "validation_historical_support_overlap": 0,
            "perceptual_independence_certified": False,
            "physical_specimen_independence_certified": False,
            "source_answers_unchanged": True,
            "legal_historical_train_support_reused_for_fit_only": True,
            "model_forwards": 0,
            "test_forwards": 0,
        },
    )
    print("NATIVE_JOINT_DATA_FROZEN", len(fit), len(validation), flush=True)


def train(config):
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    from agrimoe.evaluation.formal_runner import FormalInferenceSample
    from agrimoe.evaluation.formal_vlm import score_prediction_rows
    from agrimoe.models.formal_vlm.qwen import Qwen25VLFormalAdapter
    from scripts import smoke_qwen25_vl7b_agrimoe_train as inputs_helper
    from scripts.train_qwen25_vl7b_rgb_pilot import build_lora_qwen

    source = ROOT / config["data_output"]
    manifest = json.loads((source / "manifest.json").read_text())
    for name, sha in manifest["file_sha256"].items():
        if digest(source / name) != sha:
            raise ValueError("Joint source manifest member changed")
    parts = {
        name: json.loads((source / f"{name}_public.json").read_text())["records"]
        for name in ("fit", "validation")
    }
    answers = {
        r["sample_id"]: r["answer"]
        for r in json.loads((source / "fit_references.json").read_text())["records"]
    }
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=False)
    native.require_gpu5(config)
    native.verify_official_model_files(config)
    torch.cuda.set_per_process_memory_fraction(config["memory_fraction"])
    native._set_seed(config["seed"])
    model_root = Path(config["model_root"])
    processor = AutoProcessor.from_pretrained(
        model_root,
        local_files_only=True,
        min_pixels=224 * 224,
        max_pixels=224 * 224,
        use_fast=False,
    )
    model = build_lora_qwen(model_root, {"lora": config["lora"]}).cuda().train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen = native._frozen_versions(model)
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"], weight_decay=0.0)
    if len(parts["fit"]) % config["gradient_accumulation"]:
        raise ValueError("Joint update budget has a partial accumulation group")
    if len({r["image_sha256"] for rows in parts.values() for r in rows}) != sum(
        map(len, parts.values())
    ):
        raise ValueError("Joint fit/validation image identities overlap")
    order = list(range(len(parts["fit"])))
    import random

    random.Random(config["seed"]).shuffle(order)
    optimizer.zero_grad(set_to_none=True)
    losses = []
    updates = 0
    for offset, index in enumerate(order):
        row = parts["fit"][index]
        prompt = prompt_for(row)
        if digest(Path(row["image_path"])) != row["image_sha256"]:
            raise ValueError("Train image content changed")
        with Image.open(row["image_path"]) as im:
            image = im.convert("RGB").copy()
        inputs_helper.SYSTEM_PROMPT = prompt.system
        inputs, labels, _, _ = inputs_helper.qwen_training_inputs(
            processor, image, prompt.user, answers[row["sample_id"]]
        )
        inputs = {k: v.cuda() for k, v in inputs.items()}
        labels = labels.cuda()
        output = model(**inputs, labels=labels, use_cache=False)
        loss = output.loss
        if not torch.isfinite(loss):
            raise RuntimeError("Joint language loss nonfinite")
        (loss / config["gradient_accumulation"]).backward()
        losses.append(float(loss.detach()))
        if (offset + 1) % config["gradient_accumulation"] == 0:
            finite, gn = native._finite_gradients(trainable)
            if not finite:
                raise RuntimeError("Joint gradient nonfinite/zero")
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            if updates == 2 or updates % 25 == 0:
                native._assert_frozen_versions(model, frozen)
                write_json(
                    out / "progress.json",
                    {
                        "phase": "JOINT_NATIVE_TRAIN",
                        "exposures": offset + 1,
                        "updates": updates,
                        "total_updates": len(order) // config["gradient_accumulation"],
                        "last_loss": losses[-1],
                        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                        "validation_refs_read": False,
                    },
                )
                print("JOINT_NATIVE_TRAIN", offset + 1, len(order), updates, flush=True)
    native._assert_frozen_versions(model, frozen)
    adapter_dir = out / "native_lora_adapter"
    model.save_pretrained(adapter_dir)
    del model, optimizer, processor, trainable, output, loss, inputs, labels
    gc.collect()
    torch.cuda.empty_cache()
    pred = {}
    for name, path in [("native", None), ("native_lora", adapter_dir)]:
        adapter = Qwen25VLFormalAdapter(
            model_root,
            adapter_path=path,
            device="cuda:0",
            min_pixels=224 * 224,
            max_pixels=224 * 224,
        )
        rows = []
        for row in parts["validation"]:
            if digest(Path(row["image_path"])) != row["image_sha256"]:
                raise ValueError("Validation image content changed")
            sample = FormalInferenceSample(
                sample_id=row["sample_id"],
                question_id=row["sample_id"],
                dataset=row["dataset"],
                split="train",
                task_category=row["source_category"],
                question=row["question"],
                image_paths=(Path(row["image_path"]),),
                answer_mode=row["answer_mode"],
            )
            prediction = adapter.generate(sample, prompt_for(row))
            rows.append(
                {
                    "sample_id": row["sample_id"],
                    "dataset": row["dataset"],
                    "task_category": row["source_category"],
                    "answer_mode": row["answer_mode"],
                    "prediction": prediction,
                    "options": [],
                    "valid_letters": [],
                }
            )
            if len(rows) % 25 == 0:
                write_json(
                    out / "progress.json",
                    {
                        "phase": "JOINT_NATIVE_PREDICT",
                        "arm": name,
                        "completed": len(rows),
                        "total": len(parts["validation"]),
                        "validation_refs_read": False,
                    },
                )
        pred[name] = rows
        write_json(
            out / f"{name}_predictions.json", {"records": rows, "status": "SEALED_REFERENCE_FREE"}
        )
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
    write_json(
        out / "prediction_seal.json",
        {
            "status": "BOTH_JOINT_NATIVE_ARMS_SEALED",
            "file_sha256": {
                f"{name}_predictions.json": digest(out / f"{name}_predictions.json")
                for name in pred
            },
        },
    )
    with (out / "scoring_started.json").open("x") as f:
        json.dump({"status": "SEALED_ARMS_SINGLE_SCORE"}, f)
    refs = {
        r["sample_id"]: r["answer"]
        for r in json.loads((source / "validation_references.json").read_text())["records"]
    }
    metrics = {}
    for name, rows in pred.items():
        scored = score_prediction_rows(
            [{**row, "reference": refs[row["sample_id"]]} for row in rows]
        )
        scored.pop("per_sample")
        metrics[name] = scored
    report = {
        "status": "NATIVE_DENSE_JOINT_PILOT_COMPLETE",
        "config_sha256": config["config_sha256"],
        "fit_count": len(order),
        "validation_count": len(refs),
        "optimizer_updates": updates,
        "loss_mean": sum(losses) / len(losses),
        "metrics": metrics,
        "promote": False,
        "next_action": "REVIEW_TASKWISE_OUTPUTS_AND_REGISTER_INDEPENDENT_CONFIRMATION",
        "test_forwards": 0,
        "development_forwards": 0,
        "native_dense_ffn_replacements": 0,
        "validation_refs_read_after_seal": True,
        "source_answers_unchanged": True,
        "not_comparable_to_old_short_prompt_scores": True,
    }
    write_json(out / "pilot_report.json", report)
    write_json(out / "progress.json", {"phase": "FINISHED", "promote": False})
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--mode", choices=("prepare", "train"), required=True)
    args = p.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("Joint pilot registration changed")
    c = json.loads(args.config.read_text())
    c["config_sha256"] = args.sha256
    if (
        c.get("status") != "NATIVE_DENSE_JOINT_PILOT_REGISTERED"
        or c.get("test_allowed") is not False
    ):
        raise PermissionError("Train-only native joint protocol required")
    for spec in c["implementation"]:
        checked(spec)
    if args.mode == "prepare":
        prepare(c)
    else:
        train(c)


if __name__ == "__main__":
    main()
