#!/usr/bin/env python3
"""Frozen Track B Train-only unseen-image five-condition input-contract audit."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from types import MethodType

from agrimoe.data.stage4_cache import sha256_file

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_STATE = "TRACK_B_TRAIN_ONLY_UNSEEN_CONTRACT_FACTOR_REGISTERED"
GPU5_UUID = "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82"
SEEDS = (20260911, 20260912, 20260913)
CONDITIONS = (
    ("A_oracle_raw_right_progress0", True, False, False, 0.0),
    ("B_blind_raw_right_progress0", False, False, False, 0.0),
    ("C_blind_formatted_right_progress0", False, True, False, 0.0),
    ("D_blind_formatted_left_progress0", False, True, True, 0.0),
    ("E_blind_formatted_left_progress1", False, True, True, 1.0),
)


def checked(entry: dict) -> Path:
    p = Path(entry["path"])
    p = p if p.is_absolute() else ROOT / p
    if not p.is_file() or sha256_file(p) != entry["sha256"]:
        raise ValueError(f"Registered Train-only artifact changed: {p}")
    return p


def write_json(p: Path, value: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(p)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def select_fixed_cohort(
    records: list[dict], excluded_hashes: set[str], *, per_category: int
) -> list[dict]:
    if per_category <= 0:
        raise ValueError("per_category must be positive")
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        if row["image_sha256"] not in excluded_hashes and row["split"] == "train":
            groups[str(row["source_category"])].append(row)
    if len(groups) != 9:
        raise ValueError("Expected nine frozen PlantExpert categories")
    selected = []
    for category, values in sorted(groups.items()):
        values.sort(
            key=lambda row: (
                hashlib.sha256(
                    ("track-b-factor-unseen-v1|" + category + "|" + row["image_sha256"]).encode()
                ).hexdigest(),
                row["sample_id"],
            )
        )
        if len(values) < per_category:
            raise ValueError("Insufficient unseen Train-only image identities")
        selected.extend(values[:per_category])
    if len({r["image_sha256"] for r in selected}) != len(selected):
        raise ValueError("Selected Train-only images are not independent")
    return selected


def prepare(config: dict, output: Path) -> None:
    import torch

    if output.exists():
        raise FileExistsError(output)
    source = torch.load(checked(config["source_manifest"]), map_location="cpu", weights_only=False)
    if (
        source.get("status") != "QWEN25_VL7B_RGB_PLANTEXPERT80K_TRAIN_MANIFEST_FROZEN"
        or source.get("development_records_selected") != 0
        or source.get("test_records_selected") != 0
        or len(source.get("records", [])) != 80000
    ):
        raise PermissionError("Source is not the audited Train-only 80k manifest")
    overlap = json.loads(checked(config["content_overlap_audit"]).read_text())
    if (
        overlap.get("passed") is not True
        or overlap["overlap_audit"].get("evaluation_answers_read") is not False
        or overlap["overlap_audit"].get("passed") is not True
    ):
        raise PermissionError("Content/image exclusion audit failed")
    train_manifest = json.loads(checked(config["old_train_manifest"]).read_text())
    paths = sorted({Path(r["image_reference"]) for r in train_manifest["records"]})
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=12) as pool:
        old_sha = set(pool.map(sha256_file, paths))
    selected = select_fixed_cohort(source["records"], old_sha, per_category=config["per_category"])
    if len(selected) != int(config["sample_count"]):
        raise ValueError("Train-only selected cohort size changed")
    public, private = [], []
    for row in selected:
        s = row["semantics"]
        public.append(
            {
                "sample_id": row["sample_id"],
                "image_path": row["image_path"],
                "image_sha256": row["image_sha256"],
                "pair_id": row["pair_id"],
                "question": row["question"],
                "answer_mode": row["answer_mode"],
                "task_id": int(row["task_id"]),
                "source_category": row["source_category"],
                # Oracle uses Train metadata; never a Test label.
                "oracle_crop": list(s.crop or ()),
                "oracle_disease": list(s.disease or ()),
            }
        )
        private.append({"sample_id": row["sample_id"], "reference": row["answer"]})
    output.mkdir(parents=True, exist_ok=False)
    public_path, private_path = (
        output / "cohort_public.json",
        output / "cohort_train_references.json",
    )
    write_json(public_path, {"status": "TRAIN_ONLY_PUBLIC", "records": public})
    write_json(private_path, {"status": "TRAIN_ONLY_PRIVATE", "records": private})
    write_json(
        output / "identity.json",
        {
            "status": "TRAIN_ONLY_UNSEEN_IDENTITY_FROZEN",
            "sample_count": len(public),
            "source_manifest_sha256": config["source_manifest"]["sha256"],
            "excluded_old_train_images": len(old_sha),
            "candidate_old_train_image_overlap": len(
                old_sha & {r["image_sha256"] for r in source["records"]}
            ),
            "selected_old_train_image_overlap": len(
                old_sha & {r["image_sha256"] for r in selected}
            ),
            "category_counts": dict(Counter(r["source_category"] for r in selected)),
            "answer_mode_counts": dict(Counter(r["answer_mode"] for r in selected)),
            "public_sha256": sha256_file(public_path),
            "private_sha256": sha256_file(private_path),
            "parameter_updates": 0,
            "test_forwards": 0,
        },
    )
    print(f"PREPARED {len(public)} unseen Train-only images", flush=True)


def public_job(output: Path, count: int) -> list[dict]:
    identity = json.loads((output / "identity.json").read_text())
    public_path = output / "cohort_public.json"
    if identity.get("selected_old_train_image_overlap") != 0 or identity[
        "public_sha256"
    ] != sha256_file(public_path):
        raise ValueError("Train-only cohort identity drift")
    rows = json.loads(public_path.read_text())["records"]
    if not 0 < count <= len(rows) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Invalid frozen Train cohort limit or IDs")
    return rows[:count]


def build_visual_samples(config: dict, records: list[dict]) -> list:
    from argparse import Namespace

    import torch

    from agrimoe.data import (
        AgriculturalSemantics,
        MultimodalCollator,
        Stage2Sample,
        UnifiedAgriSample,
        VisionLanguageSample,
    )
    from scripts.build_agrimoe_track_b_cache import TASKS, _build_visual_tokenizer, _load_rgb

    tokenizer = _build_visual_tokenizer(
        Namespace(
            dofa_checkpoint=checked(config["dofa_checkpoint"]),
            dofa_source_root=Path(config["dofa_source_root"]),
            stage1_checkpoint=checked(config["stage1_checkpoint"]),
        ),
        torch.device("cuda:0"),
    )
    collator = MultimodalCollator(variable_bands="pad")
    samples = []
    with torch.inference_mode():
        for offset in range(0, len(records), 4):
            chunk = records[offset : offset + 4]
            images = []
            for record in chunk:
                path = Path(record["image_path"])
                if sha256_file(path) != record["image_sha256"]:
                    raise ValueError("Train-only image content changed")
                images.append(
                    UnifiedAgriSample(
                        sample_id=record["sample_id"],
                        rgb=_load_rgb(path),
                        sensor_id="TrackB-RGB",
                        scale_id="plant-closeup",
                        pair_id=record["pair_id"],
                    )
                )
            visual = tokenizer(collator(images).to("cuda:0"))
            for index, record in enumerate(chunk):
                task_id = record["task_id"]
                if task_id not in range(len(TASKS)):
                    raise ValueError("Track B task ID invalid")
                valid = visual.mask[index]
                stage = Stage2Sample(
                    sample_id=record["sample_id"],
                    visual_tokens=visual.tokens[index][valid].float().cpu(),
                    modality_ids=visual.modality_ids[index][valid].cpu(),
                    semantics=AgriculturalSemantics(
                        task_id=task_id,
                        task_description=TASKS[task_id].replace("_", " "),
                        crop=tuple(record["oracle_crop"]) or None,
                        disease=tuple(record["oracle_disease"]) or None,
                    ),
                    pair_id=record["pair_id"],
                    token_type_ids=visual.token_type_ids[index][valid].cpu(),
                    token_wavelengths=visual.wavelengths[index][valid].float().cpu(),
                )
                samples.append(
                    VisionLanguageSample(
                        stage2=stage,
                        question=record["question"],
                        answer="[Train-only reference withheld]",
                        answer_mode=record["answer_mode"],
                    )
                )
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return samples


def gpu_run(config: dict, output: Path, count: int, seed: int) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU5_UUID:
        raise PermissionError("Only registered physical GPU5 UUID is allowed")
    if seed not in SEEDS:
        raise ValueError("Unregistered Track B seed")
    from argparse import Namespace

    import torch
    from torch.utils.data import DataLoader

    from agrimoe.data import ConceptVocabulary, VisionLanguageBatch, VisionLanguageCollator
    from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
    from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
    from scripts.evaluate_agrimoe_track_b_calibration import _load_frozen_model

    records = public_job(output, count)
    run_dir = output / f"seed_{seed}_n{count}"
    if run_dir.exists():
        raise FileExistsError(run_dir)
    checkpoint = checked(config["checkpoints"][str(seed)])
    selected = build_visual_samples(config, records)
    torch.manual_seed(seed)
    random.seed(seed)
    vocabulary = ConceptVocabulary.load(checked(config["concept_vocabulary"]))
    runtime = Namespace(
        qwen_model=Path(config["qwen_model"]),
        concept_vocabulary=checked(config["concept_vocabulary"]),
        query_config=checked(config["query_config"]),
        moe_config=checked(config["moe_config"]),
        checkpoint=checkpoint,
    )
    model = _load_frozen_model(runtime, vocabulary)
    model.eval()
    collate = VisionLanguageCollator(vocabulary)
    run_dir.mkdir(parents=True, exist_ok=False)
    raw = run_dir / "predictions_reference_free.jsonl"
    original_inputs = QwenVisionLanguageBridge._language_inputs
    for label, oracle, formatted, left, progress in CONDITIONS:
        model._language_inputs = MethodType(original_inputs, model)
        if left:
            install_generation_repair(model)
        model.moe_controller.set_training_progress(progress)
        model.requires_grad_(False)
        condition_samples = [
            sample if oracle else sanitize_sample(sample, format_question=formatted)
            for sample in selected
        ]
        loader = DataLoader(condition_samples, batch_size=4, shuffle=False, collate_fn=collate)
        emitted = 0
        with torch.inference_mode():
            for batch in loader:
                if any(
                    batch.answers[i] != "[Train-only reference withheld]"
                    for i in range(len(batch.answers))
                ):
                    raise ValueError("Unexpected training reference input")
                # The frozen sample requires a nonempty answer, but the decoder never sees it.
                blind = VisionLanguageBatch(
                    batch.stage2,
                    batch.questions,
                    tuple("" for _ in batch.answers),
                    batch.answer_modes,
                    batch.options,
                    batch.valid_letters,
                )
                predictions = model.generate(blind.to("cuda:0"), max_new_tokens=96)
                with raw.open("a") as f:
                    for record, prediction in zip(
                        records[emitted : emitted + len(predictions)], predictions
                    ):
                        f.write(
                            json.dumps(
                                {
                                    "sample_id": record["sample_id"],
                                    "condition": label,
                                    "answer_mode": record["answer_mode"],
                                    "prediction": str(prediction).strip(),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                emitted += len(predictions)
        if emitted != count:
            raise RuntimeError("Incomplete frozen condition output")
        print(f"TRACK_B_FACTOR seed={seed} {label} {emitted}/{count}", flush=True)
    if len(read_jsonl(raw)) != count * len(CONDITIONS):
        raise RuntimeError("Incomplete Train-only factor rows")
    write_json(
        run_dir / "completion.json",
        {
            "status": "TRAIN_ONLY_FACTOR_PREDICTIONS_COMPLETE",
            "seed": seed,
            "sample_count": count,
            "arm_count": len(CONDITIONS),
            "predictions_sha256": sha256_file(raw),
            "checkpoint_sha256": config["checkpoints"][str(seed)]["sha256"],
            "parameter_updates": 0,
            "test_forwards": 0,
        },
    )
    print(f"PREDICTIONS_COMPLETE seed={seed} rows={count * len(CONDITIONS)}", flush=True)


def finalize(config: dict, output: Path, count: int, seed: int) -> None:
    from agrimoe.evaluation.formal_vlm import score_prediction_rows

    records = public_job(output, count)
    identity = json.loads((output / "identity.json").read_text())
    private = output / "cohort_train_references.json"
    if identity["private_sha256"] != sha256_file(private):
        raise ValueError("Train-only references drifted")
    answers = {r["sample_id"]: r["reference"] for r in json.loads(private.read_text())["records"]}
    directory = output / f"seed_{seed}_n{count}"
    completion = json.loads((directory / "completion.json").read_text())
    raw = directory / "predictions_reference_free.jsonl"
    if (
        completion["status"] != "TRAIN_ONLY_FACTOR_PREDICTIONS_COMPLETE"
        or completion["sample_count"] != count
        or completion["seed"] != seed
        or completion["predictions_sha256"] != sha256_file(raw)
    ):
        raise ValueError("Train-only factor completion/identity mismatch")
    report = directory / "metrics.json"
    if report.exists():
        raise FileExistsError(report)
    rows = read_jsonl(raw)
    scores = {}
    byarm = {}
    for label, *_ in CONDITIONS:
        subset = [r for r in rows if r["condition"] == label]
        if [r["sample_id"] for r in subset] != [r["sample_id"] for r in records]:
            raise ValueError("Factor arms are not order-aligned")
        scoring = [
            {
                "sample_id": r["sample_id"],
                "question_id": r["sample_id"],
                "dataset": "PlantExpertVQA",
                "split": "train_holdout_audit",
                "task_category": next(
                    z["source_category"] for z in records if z["sample_id"] == r["sample_id"]
                ),
                "answer_mode": r["answer_mode"],
                "reference": answers[r["sample_id"]],
                "prediction": r["prediction"],
                "options": [],
                "valid_letters": [],
            }
            for r in subset
        ]
        metric = score_prediction_rows(scoring)
        scores[label] = {"n": count, "micro": metric["micro"], "macro_task": metric["macro_task"]}
        byarm[label] = {r["sample_id"]: r["prediction"] for r in subset}
    report_content = {
        "status": "EXPLORATORY_TRAIN_ONLY_FACTOR_COMPLETED",
        "seed": seed,
        "sample_count": count,
        "metrics": scores,
        "output_changed_vs_A": {
            label: sum(byarm[label][sid] != byarm[CONDITIONS[0][0]][sid] for sid in byarm[label])
            for label in byarm
        },
        "policy": {
            "parameter_updates": 0,
            "test_forwards": 0,
            "references_used_only_after_all_predictions_complete": True,
            "oracle_concept_not_deployable": True,
            "train_only_new_to_track_b_weights_not_independent_of_other_project_experiments": True,
        },
    }
    write_json(report, report_content)
    print(f"FINALIZED seed={seed} {json.dumps(scores, ensure_ascii=False)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "gpu", "finalize"), required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--limit", type=int, default=72)
    args = parser.parse_args()
    if sha256_file(args.protocol) != args.sha256:
        raise ValueError("Track B factor protocol SHA mismatch")
    config = json.loads(args.protocol.read_text())
    if (
        config.get("status") != EXPECTED_STATE
        or config.get("test_allowed") is not False
        or config.get("holdout_allowed") is not False
        or config.get("updates") != 0
        or config.get("sample_count") != 72
        or config.get("per_category") != 8
        or tuple(config.get("seeds", ())) != SEEDS
    ):
        raise PermissionError("Incorrect frozen Train-only factor boundary")
    for entry in config["implementation"]:
        checked(entry)
    output = ROOT / config["output"]
    if ROOT not in output.resolve().parents:
        raise ValueError("Factor output outside the project")
    if args.mode == "prepare":
        prepare(config, output)
    elif args.mode == "gpu":
        gpu_run(config, output, args.limit, args.seed)
    else:
        finalize(config, output, args.limit, args.seed)


if __name__ == "__main__":
    main()
