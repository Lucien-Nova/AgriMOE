"""Aggregate-only CPU diagnosis of frozen Plant Train/Development content contracts."""

from __future__ import annotations

import argparse
import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from agrimoe.evaluation.formal_vlm import normalize_vqa_answer, score_prediction_rows
from scripts import diagnose_agrimoe_sft_regression_v1 as shared
from scripts import train_agrimoe_lora_retention_sft_v1 as retention

ROOT = Path(__file__).resolve().parents[1]
TRIAL = "agrimoe_plant_content_diagnosis_20261103_v1"
ARMS = ("baseline", "control", "candidate")
SCOPE = {
    "train": 23999,
    "development": 2283,
    "model_forwards": 0,
    "optimizer_updates": 0,
    "test_native_access": False,
    "automatic_next_stage": False,
}


def validate(c):
    shared.require(c["experiment_id"] == TRIAL and c["scope"] == SCOPE, "CPU content scope")
    shared.require(c["output_dir"] == "outputs/" + TRIAL, "New fixed diagnostic output")
    shared.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU-only diagnosis")


def task_key(sample):
    source = str(sample.stage2.sample_id).split("::", 1)[0]
    task = sample.stage2.semantics.task_id
    shared.require(
        source in ("cddm", "plantexpertvqa") and type(task) is int and task in range(6),
        "Known Train/Development source/task",
    )
    return f"{source}::{task}"


def question_key(sample):
    # Preserve the full contract: differences in options/mode are not contradictions.
    return (
        task_key(sample),
        normalize_vqa_answer(sample.question),
        sample.answer_mode,
        tuple(sample.options),
        tuple(sample.valid_letters),
    )


def mean(values):
    return statistics.mean(values) if values else None


def lengths(values):
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean": mean(values),
        "median": statistics.median(values) if values else None,
        "p90": ordered[math.ceil(0.9 * len(values)) - 1] if values else None,
        "max": max(values) if values else None,
    }


def overlap(prediction, reference):
    p = Counter(normalize_vqa_answer(prediction).split())
    r = Counter(normalize_vqa_answer(reference).split())
    matches = sum((p & r).values())
    return {
        "precision": matches / sum(p.values()) if p else 0.0,
        "recall": matches / sum(r.values()) if r else 0.0,
        "f1": 2 * matches / (sum(p.values()) + sum(r.values())) if p or r else 0.0,
        "zero_overlap": matches == 0,
        "prediction_words": sum(p.values()),
        "reference_words": sum(r.values()),
    }


def contract_summary(train, dev, tokenizer, visual_hash):
    ids = [[str(s.stage2.sample_id) for s in rows] for rows in (train, dev)]
    shared.require(
        all(len(v) == len(set(v)) for v in ids) and not set(ids[0]) & set(ids[1]),
        "Disjoint unique Train/Development IDs",
    )
    train_questions, train_answers, train_qa = set(), set(), set()
    visual_contract = defaultdict(set)
    per_task = defaultdict(list)
    dev_flags = {}
    train_visuals = set()
    train_visual_contracts = set()
    for split, samples in (("train", train), ("development", dev)):
        for sample in samples:
            key = task_key(sample)
            if not key.startswith("plantexpertvqa::"):
                continue
            q = question_key(sample)
            a = normalize_vqa_answer(sample.answer)
            image = visual_hash(sample)
            vq = (image, q)
            visual_contract[(split, vq)].add(a)
            token_count = len(tokenizer.encode(sample.answer, add_special_tokens=False))
            record = {
                "words": len(a.split()),
                "tokens": token_count,
                "question_words": len(normalize_vqa_answer(sample.question).split()),
            }
            if split == "train":
                train_questions.add(q)
                train_answers.add((key, a))
                train_qa.add((q, a))
                train_visuals.add(image)
                train_visual_contracts.add(vq)
            else:
                record.update(
                    question_contract_seen=q in train_questions,
                    answer_seen=(key, a) in train_answers,
                    question_answer_seen=(q, a) in train_qa,
                    exact_visual_seen=image in train_visuals,
                    visual_question_seen=vq in train_visual_contracts,
                )
                dev_flags[str(sample.stage2.sample_id)] = {
                    **record,
                    "normalized_reference": a,
                    "question_contract": q,
                    "visual_key": image,
                }
            per_task[(split, key)].append((record, a, q))
    summary = {}
    for (split, task), rows in sorted(per_task.items()):
        texts = Counter(a for _, a, _ in rows)
        qcounts = Counter(q for _, _, q in rows)
        groups = [
            answers
            for (s, (_, q)), answers in visual_contract.items()
            if s == split and q[0] == task
        ]
        summary[f"{split}/{task}"] = {
            "sample_count": len(rows),
            "answer_words": lengths([r["words"] for r, _, _ in rows]),
            "answer_tokens_without_eos": lengths([r["tokens"] for r, _, _ in rows]),
            "reference_tokens_over_generation_96": sum(r["tokens"] > 96 for r, _, _ in rows),
            "reference_tokens_over_training_256": sum(r["tokens"] > 256 for r, _, _ in rows),
            "distinct_normalized_answers": len(texts),
            "largest_answer_share": max(texts.values()) / len(rows),
            "distinct_question_contracts": len(qcounts),
            "visual_question_groups": len(groups),
            "visual_question_groups_with_different_answers": sum(len(v) > 1 for v in groups),
        }
        if split == "development":
            summary[f"{split}/{task}"].update(
                {
                    name + "_count": sum(r[name] for r, _, _ in rows)
                    for name in (
                        "question_contract_seen",
                        "answer_seen",
                        "question_answer_seen",
                        "exact_visual_seen",
                        "visual_question_seen",
                    )
                }
            )
    return summary, dev_flags


def predictions_summary(dev, refs, raw, trace, flags):
    expected_ids = [s.stage2.sample_id for s in dev]
    shared.require([r["sample_id"] for r in refs] == expected_ids, "Ordered whole Development")
    shared.require(
        all(
            r["reference"] == s.answer
            and r["answer_mode"] == s.answer_mode
            and f"{r['dataset']}::{r['task_category']}" == task_key(s)
            for s, r in zip(dev, refs)
        ),
        "Original reference/mode/task identity",
    )
    shared.require(set(raw) == set(ARMS), "All three frozen model states")
    result = {}
    scored = {}
    for arm in ARMS:
        predictions = raw[arm]
        shared.require(
            [p["sample_id"] for p in predictions] == expected_ids, "Ordered prediction identity"
        )
        calls = [r for r in trace if r["kind"] == "gen" and r["arm"] == arm]
        shared.require(
            [r["position"] for r in calls] == list(range(len(dev)))
            and all(1 <= r["lm"] <= 96 for r in calls),
            "Whole generation trace",
        )
        scored[arm] = score_prediction_rows(
            [{**r, "prediction": p["prediction"]} for r, p in zip(refs, predictions)]
        )["per_sample"]
        groups = defaultdict(list)
        for i, (sample, p, score) in enumerate(zip(dev, predictions, scored[arm])):
            task = task_key(sample)
            if not task.startswith("plantexpertvqa::"):
                continue
            f = flags[str(sample.stage2.sample_id)]
            o = overlap(p["prediction"], sample.answer)
            shared.require(abs(o["f1"] - score["token_f1"]) < 1e-12, "Original token F1")
            record = {
                **o,
                "primary": score["task_correct"]
                if sample.answer_mode == "short"
                else score["token_f1"],
                "at_cap": calls[i]["lm"] == 96,
                "repeat": shared.repeated_trigram(p["prediction"]),
                "empty": not normalize_vqa_answer(p["prediction"]),
            }
            groups[(task, "all")].append(record)
            groups[(task, "reference_gt96" if f["tokens"] > 96 else "reference_le96")].append(
                record
            )
            groups[(task, "answer_seen" if f["answer_seen"] else "answer_unseen")].append(record)
        result[arm] = {}
        for (task, stratum), rows in sorted(groups.items()):
            result[arm][f"{task}/{stratum}"] = {
                "count": len(rows),
                "primary": mean([r["primary"] for r in rows]),
                "token_f1": mean([r["f1"] for r in rows]),
                "token_precision": mean([r["precision"] for r in rows]),
                "token_recall": mean([r["recall"] for r in rows]),
                "prediction_words": lengths([r["prediction_words"] for r in rows]),
                "reference_words": lengths([r["reference_words"] for r in rows]),
                **{
                    name + "_count": sum(r[name] for r in rows)
                    for name in ("zero_overlap", "at_cap", "repeat", "empty")
                },
            }
    for task in sorted({task_key(s) for s in dev if task_key(s).startswith("plantexpertvqa::")}):
        indices = [i for i, s in enumerate(dev) if task_key(s) == task]

        def primary(arm, i):
            r = scored[arm][i]
            return r["task_correct"] if dev[i].answer_mode == "short" else r["token_f1"]

        result.setdefault("paired_candidate_minus_baseline", {})[task] = {
            "count": len(indices),
            "improved": sum(
                primary("candidate", i) > primary("baseline", i) + 1e-12 for i in indices
            ),
            "worsened": sum(
                primary("candidate", i) < primary("baseline", i) - 1e-12 for i in indices
            ),
            "unchanged": sum(
                abs(primary("candidate", i) - primary("baseline", i)) <= 1e-12 for i in indices
            ),
        }
    return result


def run(c, path):
    validate(c)
    out = ROOT / c["output_dir"]
    shared.require(not out.exists(), "No diagnostic overwrite")
    for spec in c["implementation"].values():
        shared.checked(spec)
    cfg_path = shared.checked(c["retention_registration"])
    cfg = shared.read(cfg_path)
    source_out = Path(c["retention_output_dir"])
    retention.verify_measurement(cfg, cfg_path, source_out)
    audit = shared.read(shared.checked(c["retention_audit"]))
    shared.require(
        audit["status"] == "CPU_AUDIT_PASS"
        and audit["measurement_seal_sha256"] == shared.digest(source_out / "measurement_seal.json"),
        "Audited sealed source",
    )
    cache_path = shared.checked(c["cache"])
    cache_audit = shared.read(shared.checked(c["cache_audit"]))
    shared.require(
        cache_audit["status"] == "PASS"
        and cache_audit["sealed_test_used"] is False
        and cache_audit["cache_sha256"] == c["cache"]["sha256"],
        "Train/Dev cache audit",
    )
    from transformers import AutoTokenizer

    from agrimoe.data.mmap_cache import load_private_mmap_cache
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha

    cache = load_private_mmap_cache(cache_path)
    shared.require(
        set(cache) == {"format_version", "provenance", "train", "calibration"}
        and cache["provenance"]["selection"]["sealed_test_used"] is False,
        "Cache partition boundary",
    )
    train, dev = list(cache["train"]), list(cache["calibration"])
    shared.require(len(train) == 23999 and len(dev) == 2283, "Whole Train/Dev")
    for spec in c["tokenizer_files"].values():
        shared.checked(spec)
    tokenizer = AutoTokenizer.from_pretrained(c["tokenizer_dir"], local_files_only=True)
    contracts, flags = contract_summary(train, dev, tokenizer, visual_sha)
    raw = shared.read(source_out / "private_predictions.json")
    refs = shared.read(source_out / "private_references.json")
    trace = shared.read(source_out / "request_trace.json")
    prediction = predictions_summary(dev, refs, raw, trace, flags)
    for arm in ARMS:
        for key, values in prediction[arm].items():
            task, stratum = key.rsplit("/", 1)
            if stratum == "all":
                shared.require(
                    abs(values["primary"] - audit["metrics"][arm]["primary"]["dataset_task"][task])
                    < 1e-12,
                    "Frozen primary score reproduction",
                )
    training = shared.read(source_out / "private_training.json")
    exposure = {
        arm: dict(Counter(task_key(train[i]) for batch in training["plans"][arm] for i in batch))
        for arm in ("control", "candidate")
    }
    shared.require(exposure["control"] == exposure["candidate"], "Matched exposure counts")
    result = {
        "experiment_id": TRIAL,
        "status": "CPU_CONTENT_DIAGNOSIS_PASS",
        "scope": SCOPE,
        "config_sha256": shared.digest(path),
        "implementation_sha256": shared.digest(Path(__file__)),
        "contracts": contracts,
        "predictions": prediction,
        "training_exposures": exposure,
        "source_audit_sha256": shared.digest(source_out / "audit_summary.json"),
        "source_measurement_seal_sha256": shared.digest(source_out / "measurement_seal.json"),
        "limitations": [
            "Lexical precision/recall and answer overlap are not semantic or factual correctness.",
            "Standalone reference token length is a cap-pressure flag, "
            "not proof of actual truncation or a hard score ceiling.",
            "Same visual/question with different answers flags annotation variation, "
            "not proven contradiction.",
            "No new model execution, visual sufficiency judgment, "
            "Test/Native access or independent confirmation.",
            "Train-seen answer strata use existing Train text only for diagnosis; "
            "never as inference features.",
        ],
    }
    out.mkdir(parents=True)
    with (out / "summary.json").open("x") as stream:
        import json

        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("CPU_CONTENT_DIAGNOSIS_PASS; 18 frozen Plant task scores reproduced; zero forwards")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--config-sha256", required=True)
    args = p.parse_args()
    shared.require(shared.digest(args.config) == args.config_sha256, "Explicit config hash")
    run(shared.read(args.config), args.config)


if __name__ == "__main__":
    main()
