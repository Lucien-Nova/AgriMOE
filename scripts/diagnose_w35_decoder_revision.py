"""Offline full-Development error attribution and two registered label-blind decoders."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from agrimoe.evaluation.formal_vlm import normalize_vqa_answer, parse_prediction
from scripts.audit_w35_frozen_development import assert_same
from scripts.evaluate_uft_r2s_w24_development_answer_modes import grouped_metrics
from scripts.evaluate_uft_r2s_w29_development_raw import RAW_LABEL, W28_LABEL, raw_gate_checks
from scripts.run_w35_external_development import checked, digest, resolve
from scripts.w35_development_decoder_revision import (
    STRATEGIES,
    TARGET_MODES,
    revise_prediction,
    trim_dialogue_tail,
)


def attribute_errors(baseline, generated, candidates):
    groups = defaultdict(list)
    for row in baseline:
        if row["answer_mode"] in TARGET_MODES:
            groups[(row["dataset"], row["task_category"], row["answer_mode"])].append(row)
    reports = []
    for key, values in sorted(groups.items()):
        counts = Counter()
        guesses = Counter()
        ranks = Counter()
        examples = []
        for row in values:
            mode = row["answer_mode"]
            def parse(value):
                return parse_prediction(value, answer_mode=mode)
            pred, ref = parse(row["prediction"]), parse(row["reference"])
            gen = generated[row["sample_id"]]["prediction"]
            counts["samples"] += 1
            counts["correct"] += bool(pred and pred == ref)
            counts["parse_failure"] += not bool(pred)
            counts["generation_correct"] += bool(parse(gen) and parse(gen) == ref)
            counts["dialogue_tail_detected"] += trim_dialogue_tail(gen) != gen.strip()
            reference_words = normalize_vqa_answer(row["reference"]).split()
            counts["reference_over_12_words"] += len(reference_words) > 12
            counts["binary_reference"] += ref in {"yes", "no"}
            guesses[pred] += 1
            candidate = candidates.get(row["sample_id"])
            if candidate:
                counts["candidate_samples"] += 1
                parsed = [parse(v) for v in candidate["train_candidates"]]
                covered = ref in parsed
                counts["reference_covered"] += covered
                counts["covered_but_wrong"] += covered and pred != ref
                if covered:
                    order = sorted(range(len(parsed)),
                                   key=lambda i: -candidate["candidate_scores"][i])
                    rank = next(i + 1 for i, index in enumerate(order) if parsed[index] == ref)
                    ranks[str(rank)] += 1
            if pred != ref and len(examples) < 3:
                examples.append({"sample_id": row["sample_id"], "prediction": row["prediction"],
                                 "reference": row["reference"], "generated": gen})
        reports.append({"dataset": key[0], "task": key[1], "mode": key[2],
                        "counts": dict(counts), "top_predictions": guesses.most_common(5),
                        "reference_rank_diagnostic_only": dict(ranks), "examples": examples})
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("Revision registration hash mismatch")
    config = json.loads(args.config.read_text())
    if (config["strategies"] != list(STRATEGIES) or config["test_allowed"] is not False
            or config["parameter_updates"] != 0 or config["model_forwards"] != 0):
        raise ValueError("Revision must remain registered, offline and Development-only")
    for artifact in config["implementation"]:
        checked(artifact)
    out = resolve(config["output"])
    if out.exists():
        raise FileExistsError("Never overwrite a revision experiment")
    baseline = json.loads(checked(config["baseline"]).read_text())
    if (baseline["sample_count"] != 4867 or baseline["policy_audit"]["w36_used"] is not False
            or baseline["policy_audit"]["test_forwards"] != 0):
        raise ValueError("Wrong frozen Development baseline")
    generated = [json.loads(s) for s in checked(config["generation"]).read_text().splitlines()]
    cand = [json.loads(s) for s in checked(config["candidates"]).read_text().splitlines()]
    by_gen = {v["sample_id"]: v for v in generated}
    by_cand = {v["sample_id"]: v for v in cand}
    rows = baseline["composite_predictions"]
    assert len(rows) == len(by_gen) == 4867 and len(by_cand) == 1018
    assert {v["sample_id"] for v in rows} == set(by_gen)
    old_metrics = grouped_metrics(rows)
    assert_same(baseline["metrics"], old_metrics, "baseline_rescored")
    original = json.loads(checked(config["original_gate_protocol"]).read_text())
    historical = json.loads(checked(config["historical_result"]).read_text())
    reports = {}
    revised_rows = {}
    for strategy in STRATEGIES:
        proposed = []
        for row in rows:
            sid = row["sample_id"]
            prediction = revise_prediction(
                generated=by_gen[sid]["prediction"], fallback=row["prediction"],
                answer_mode=row["answer_mode"],
                candidates=by_cand[sid]["train_candidates"] if sid in by_cand else (),
                strategy=strategy,
            )
            proposed.append({**row, "prediction": prediction})
        metrics = grouped_metrics(proposed)
        before = old_metrics["overall"]["per_sample"]
        after = metrics["overall"]["per_sample"]
        transitions = {}
        for mode in TARGET_MODES:
            selected = [(a, b) for a, b in zip(before, after) if a["answer_mode"] == mode]
            transitions[mode] = {
                "wrong_to_correct": sum(a["task_correct"] == 0 and b["task_correct"] == 1
                                        for a, b in selected),
                "correct_to_wrong": sum(a["task_correct"] == 1 and b["task_correct"] == 0
                                        for a, b in selected),
            }
        assert all(a["prediction"] == b["prediction"] for a, b in zip(rows, proposed)
                   if a["answer_mode"] not in TARGET_MODES)
        reports[strategy] = {
            "metrics": metrics, "transitions": transitions,
            "changed_predictions": sum(a["prediction"] != b["prediction"]
                                       for a, b in zip(rows, proposed)),
            "original_performance_gate_diagnostic": raw_gate_checks(
                original, {RAW_LABEL: metrics, W28_LABEL: historical["metrics"][W28_LABEL]},
                cand, parameters_unchanged=True,
            ),
        }
        revised_rows[strategy] = proposed
    report = {"status": "EXPLORATORY_DEVELOPMENT_DECODER_DIAGNOSIS_COMPLETED",
              "config_sha256": args.sha256, "sample_count": 4867,
              "baseline_primary": old_metrics["primary"], "variants": reports,
              "error_attribution": attribute_errors(rows, by_gen, by_cand),
              "model_forwards": 0, "parameter_updates": 0, "test_forwards": 0,
              "reference_used_only_for_scoring_and_diagnostics": True,
              "formal_test_authorized": False,
              "limitation": ("Development-informed exploration, not independent confirmation; "
                             "no checkpoint change")}
    out.mkdir(parents=True, exist_ok=False)
    for strategy, proposed in revised_rows.items():
        with (out / f"{strategy}.jsonl").open("x") as stream:
            for row in proposed:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    brief = {s: {"primary": r["metrics"]["primary"], "transitions": r["transitions"],
                 "gates": r["original_performance_gate_diagnostic"]} for s, r in reports.items()}
    print(json.dumps(brief), flush=True)


if __name__ == "__main__":
    main()
