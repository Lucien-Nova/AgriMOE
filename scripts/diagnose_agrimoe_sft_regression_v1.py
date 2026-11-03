"""CPU-only, aggregate-only diagnosis of sealed Train/Development SFT evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from agrimoe.evaluation.formal_vlm import (
    build_formal_prompt,
    normalize_vqa_answer,
    score_prediction_rows,
)

TRIAL = "agrimoe_sft_regression_diagnosis_20261103_v1"
ROOT = Path(__file__).resolve().parents[1]
ARMS = ("baseline", "uniform")
SCOPE = {
    "train_rows": 23999,
    "development_rows": 2283,
    "model_forwards": 0,
    "optimizer_updates": 0,
    "test_native_access": False,
    "automatic_next_stage": False,
}
FILES = (
    "registration.json",
    "measurement_seal.json",
    "private_predictions.json",
    "private_references.json",
    "private_training.json",
    "request_trace.json",
    "generation_inputs.json",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(spec):
    path = Path(spec["path"])
    require(digest(path) == spec["sha256"], "Pinned input hash mismatch")
    return path


def validate(c):
    require(c["experiment_id"] == TRIAL and c["scope"] == SCOPE, "CPU diagnosis scope")
    require([r["seed"] for r in c["runs"]] == [20261052, 20261053, 20261054], "All seeds")
    require(c["output_dir"] == "outputs/" + TRIAL, "Fresh fixed diagnosis output")
    require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU-only environment")


def describe(values):
    require(bool(values) and all(math.isfinite(v) for v in values), "Finite nonempty values")
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "min": ordered[0],
        "max": ordered[-1],
    }


def lexical_error(prediction, reference):
    """Lexical flags are evidence for inspection, never semantic correctness claims."""
    p = normalize_vqa_answer(prediction).split()
    r = normalize_vqa_answer(reference).split()
    if p == r and r:
        return "exact"
    if not p:
        return "empty"
    if r and len(p) > len(r) and any(p[i : i + len(r)] == r for i in range(len(p) - len(r) + 1)):
        return "reference_span_with_extra_tokens"
    if r and len(p) < len(r) and p == r[: len(p)]:
        return "reference_prefix_only"
    return "other_mismatch"


def repeated_trigram(text):
    words = normalize_vqa_answer(text).split()
    grams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return len(grams) != len(set(grams))


def paired_diagnosis(references, predictions, trace):
    ids = [r["sample_id"] for r in references]
    require(len(ids) == len(set(ids)), "Duplicate reference identities")
    scored = {}
    calls = {}
    for arm in ARMS:
        rows = predictions[arm]
        require([r["sample_id"] for r in rows] == ids, "Ordered prediction identity mismatch")
        scored[arm] = score_prediction_rows(
            [{**r, "prediction": p["prediction"]} for r, p in zip(references, rows)]
        )["per_sample"]
        generation = [r for r in trace if r["kind"] == "gen" and r["arm"] == arm]
        require(
            [r["position"] for r in generation] == list(range(len(ids))),
            "Generation trace identity mismatch",
        )
        require(all(1 <= r["lm"] <= 96 for r in generation), "Generation trace cap")
        calls[arm] = generation
    buckets = defaultdict(list)
    for i, ref in enumerate(references):
        buckets[f"{ref['dataset']}::{ref['task_category']}"].append(i)
    result = {}
    for task, indices in sorted(buckets.items()):
        modes = {references[i]["answer_mode"] for i in indices}
        require(len(modes) == 1 and modes <= {"short", "generation"}, "Task answer mode")
        mode = next(iter(modes))
        q = {"count": len(indices), "answer_mode": mode}
        for arm in ARMS:
            words = [
                len(normalize_vqa_answer(predictions[arm][i]["prediction"]).split())
                for i in indices
            ]
            normalized = Counter(
                normalize_vqa_answer(predictions[arm][i]["prediction"]) for i in indices
            )
            q[arm] = {
                "primary": statistics.mean(
                    scored[arm][i]["task_correct" if mode == "short" else "token_f1"]
                    for i in indices
                ),
                "exact_match": statistics.mean(scored[arm][i]["exact_match"] for i in indices),
                "token_f1": statistics.mean(scored[arm][i]["token_f1"] for i in indices),
                "normalized_word_count": describe(words),
                "lexical_categories": dict(
                    Counter(
                        lexical_error(predictions[arm][i]["prediction"], references[i]["reference"])
                        for i in indices
                    )
                ),
                "at_generation_cap_count": sum(calls[arm][i]["lm"] == 96 for i in indices),
                "repeated_trigram_count": sum(
                    repeated_trigram(predictions[arm][i]["prediction"]) for i in indices
                ),
                "distinct_normalized_predictions": len(normalized),
                "largest_prediction_share": max(normalized.values()) / len(indices),
            }
        transitions = Counter()
        lost_categories = Counter()
        for i in indices:
            before = bool(scored["baseline"][i]["task_correct"])
            after = bool(scored["uniform"][i]["task_correct"])
            transitions[
                f"{'correct' if before else 'wrong'}_to_{'correct' if after else 'wrong'}"
            ] += 1
            if before and not after:
                lost_categories[
                    lexical_error(
                        predictions["uniform"][i]["prediction"], references[i]["reference"]
                    )
                ] += 1
        q["exact_transitions"] = dict(transitions)
        q["lost_exact_lexical_categories"] = dict(lost_categories)
        q["primary_delta"] = q["uniform"]["primary"] - q["baseline"]["primary"]
        result[task] = q
    return result


def training_diagnosis(train, plans, receipts, reports, tokenizer):
    order = [i for batch in plans for i in batch]
    require(
        len(order) == len(set(order)) == len(receipts) == 8192 and len(reports) == 256,
        "Unique fixed Train exposure budget",
    )
    pools = defaultdict(list)
    for i, sample in enumerate(train):
        task = (
            f"{str(sample.stage2.sample_id).split('::', 1)[0]}::{sample.stage2.semantics.task_id}"
        )
        pools[task].append(i)
    by_index = {i: task for task, values in pools.items() for i in values}
    selected = defaultdict(list)
    for pos, (index, receipt) in enumerate(zip(order, receipts)):
        require(type(index) is int and index in by_index, "Train index range")
        sample = train[index]
        expected = tokenizer.encode(
            sample.answer, add_special_tokens=False, truncation=True, max_length=256
        ) + [tokenizer.eos_token_id]
        require(
            receipt["position"] == pos and receipt["sample_id"] == sample.stage2.sample_id,
            "Train receipt identity mismatch",
        )
        require(receipt["answer_token_ids"] == expected, "Original answer/EOS target mismatch")
        require(
            all(math.isfinite(receipt[k]) for k in ("ce", "auxiliary", "total")),
            "Nonfinite Train loss",
        )
        require(
            abs(receipt["total"] - receipt["ce"] - 0.1 * receipt["auxiliary"]) < 1e-5,
            "Recorded loss components",
        )
        selected[by_index[index]].append(receipt)
    result = {}
    for task, indices in sorted(pools.items()):
        rows = selected[task]
        answers = [normalize_vqa_answer(train[i].answer) for i in indices]
        counts = Counter(answers)
        chosen_answers = Counter(
            normalize_vqa_answer(train[i].answer) for i in order if by_index[i] == task
        )
        ref_lengths = [len(a.split()) for a in answers]
        token_lengths = [
            len(tokenizer.encode(train[i].answer, add_special_tokens=False)) for i in indices
        ]
        quarter = defaultdict(list)
        for row in rows:
            quarter[str(row["position"] // 2048)].append(row["ce"])
        result[task] = {
            "pool_count": len(indices),
            "exposure_count": len(rows),
            "exposure_share": len(rows) / len(order),
            "pool_distinct_answers": len(counts),
            "pool_largest_answer_share": max(counts.values()) / len(indices),
            "stream_largest_answer_share": max(chosen_answers.values()) / len(rows),
            "answer_word_count": describe(ref_lengths),
            "answer_token_count": describe(token_lengths),
            "answers_over_training_token_limit": sum(v > 256 for v in token_lengths),
            "ce": describe([r["ce"] for r in rows]),
            "auxiliary": describe([r["auxiliary"] for r in rows]),
            "ce_by_stream_quarter": {k: describe(v) for k, v in sorted(quarter.items())},
            "original_target_and_eos_verified": len(rows),
        }
    return {
        "by_task": result,
        "grad_norm_before_clip": describe([r["grad_norm_before_clip"] for r in reports]),
        "grad_norm_after_clip": describe([r["grad_norm_after_clip"] for r in reports]),
        "steps_clipped": sum(r["grad_norm_before_clip"] > 1 for r in reports),
    }


def run(c, config_path):
    validate(c)
    for spec in c["implementation"].values():
        checked(spec)
    out = ROOT / c["output_dir"]
    require(not out.exists(), "No overwrite of diagnostic output")
    audit = read(checked(c["cohort_audit"]))
    require(audit["status"] == "CPU_AUDIT_PASS", "Audited cohort required")
    cache_path = checked(c["cache"])
    require(read(checked(c["cache_audit"]))["sealed_test_used"] is False, "Train/Dev cache audit")
    from transformers import AutoTokenizer

    from agrimoe.data.mmap_cache import load_private_mmap_cache

    cache = load_private_mmap_cache(cache_path)
    require(
        set(cache) == {"format_version", "provenance", "train", "calibration"}
        and cache["provenance"]["selection"]["sealed_test_used"] is False,
        "Train/Development cache boundary",
    )
    train, dev = list(cache["train"]), list(cache["calibration"])
    require(len(train) == 23999 and len(dev) == 2283, "Whole frozen Train/Dev counts")
    for spec in c["tokenizer_files"].values():
        checked(spec)
    tokenizer = AutoTokenizer.from_pretrained(c["tokenizer_dir"], local_files_only=True)
    summaries = {}
    common_refs = None
    for record in c["runs"]:
        seed = str(record["seed"])
        paths = {k: checked(v) for k, v in record["files"].items()}
        require(set(paths) == set(FILES), "Fixed evidence file set")
        seal = read(paths["measurement_seal.json"])
        require(
            all(seal.get(n) == digest(p) for n, p in paths.items() if n != "measurement_seal.json"),
            "Sealed evidence inputs",
        )
        refs = read(paths["private_references.json"])
        require(
            [r["sample_id"] for r in refs] == [s.stage2.sample_id for s in dev],
            "Development/cache identity",
        )
        require(
            all(
                r["reference"] == s.answer and r["answer_mode"] == s.answer_mode
                for r, s in zip(refs, dev)
            ),
            "Original Development answers/modes",
        )
        require(common_refs is None or common_refs == refs, "Cross-seed reference identity")
        common_refs = refs
        inputs = read(paths["generation_inputs.json"])
        for arm in ARMS:
            require(len(inputs[arm]) == len(dev), "Whole generation input evidence")
            for sample, evidence in zip(dev, inputs[arm]):
                prompt = build_formal_prompt(
                    sample.question,
                    answer_mode=sample.answer_mode,
                    options=sample.options,
                    valid_letters=sample.valid_letters,
                ).user
                require(
                    hashlib.sha256(prompt.encode()).hexdigest() == evidence["prompt_sha256"],
                    "Prompt template identity",
                )
        require(inputs["baseline"] == inputs["uniform"], "Paired inference inputs")
        predictions = read(paths["private_predictions.json"])
        pairs = paired_diagnosis(refs, predictions, read(paths["request_trace.json"]))
        for task, values in pairs.items():
            for arm in ARMS:
                expected = audit["metrics"][seed][arm]["primary"]["dataset_task"][task]
                require(
                    abs(values[arm]["primary"] - expected) < 1e-12,
                    "Frozen task scores must reproduce",
                )
        training = read(paths["private_training.json"])
        training_summary = training_diagnosis(
            train,
            training["plans"]["uniform"],
            training["receipts"]["uniform"],
            training["reports"]["uniform"],
            tokenizer,
        )
        summaries[seed] = {"paired_by_task": pairs, "training": training_summary}
    result = {
        "experiment_id": TRIAL,
        "status": "OFFLINE_DIAGNOSIS_PASS",
        "config_sha256": digest(config_path),
        "scope": SCOPE,
        "source_code_sha256": digest(Path(__file__)),
        "seeds": summaries,
        "limitations": [
            "Consumed Development; descriptive diagnosis, no new official score or promotion.",
            "Reference containment, prefix, repetition and generation cap are lexical flags, "
            "not semantic judgments or proof of truncation.",
            "CE quarters compare different examples, not paired learning curves.",
            "No generated token trace exists to identify exact EOS stop reasons.",
        ],
    }
    out.mkdir(parents=True)
    with (out / "summary.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("OFFLINE_DIAGNOSIS_PASS: three seeds, aggregate-only, zero model forwards")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    args = parser.parse_args()
    require(digest(args.config) == args.config_sha256, "Explicit config hash")
    run(read(args.config), args.config)


if __name__ == "__main__":
    main()
