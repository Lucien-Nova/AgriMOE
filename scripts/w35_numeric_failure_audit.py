"""Post-hoc Train diagnostics; never changes predictions or the formal scorer."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from decimal import Decimal

from agrimoe.evaluation.formal_vlm import parse_numeric_answer, parse_numeric_range_answer
from scripts.w35_candidate_visual_debias import validate_public

MODES = ("numeric", "numeric_range")
CE_FIELDS = ("gold_ce", "content_ce", "eos_ce", "first_token_ce")
IDENTITY = ("sample_id", "dataset", "task_category", "answer_mode")


def group_key(row: dict) -> str:
    return "::".join(row[k] for k in ("dataset", "task_category", "answer_mode"))


def parsed_value(text: str, mode: str) -> tuple[str, str | None, tuple[Decimal, ...]]:
    if not isinstance(text, str) or mode not in MODES:
        raise ValueError("Numeric/range text required")
    parsed = (parse_numeric_answer if mode == "numeric" else parse_numeric_range_answer)(text)
    if not parsed:
        return parsed, None, ()
    if mode == "numeric_range":
        lower, upper = parsed.removesuffix("%").split("%-")
        return parsed, "percentage_points", (Decimal(lower), Decimal(upper))
    percent = parsed.endswith("%")
    return parsed, "percent" if percent else "number", (Decimal(parsed.removesuffix("%")),)


def numeric_comparison(prediction: str, reference: str, mode: str) -> dict:
    pred, pred_unit, pred_values = parsed_value(prediction, mode)
    gold, gold_unit, gold_values = parsed_value(reference, mode)
    comparable = bool(pred and gold) and pred_unit == gold_unit
    exact = bool(gold) and pred == gold
    equivalent = comparable and pred_values == gold_values
    result = {
        "parsed_prediction": pred,
        "parsed_reference": gold,
        "prediction_parse_ok": bool(pred),
        "reference_parse_ok": bool(gold),
        "formal_exact": exact,
        "units_match": comparable,
        "distance_unit": gold_unit if comparable else None,
        "numeric_equivalent": equivalent,
        "equivalent_but_formally_wrong": equivalent and not exact,
        "signed_error": None,
        "absolute_error": None,
        "absolute_lower_error": None,
        "absolute_upper_error": None,
    }
    if comparable:
        errors = [p - g for p, g in zip(pred_values, gold_values)]
        # Range midpoint error and endpoint errors are descriptive, not accuracy tolerances.
        signed = sum(errors) / len(errors)
        result.update(signed_error=str(signed), absolute_error=str(abs(signed)))
        if mode == "numeric_range":
            result.update(
                absolute_lower_error=str(abs(errors[0])),
                absolute_upper_error=str(abs(errors[1])),
            )
    return result


def candidate_diagnostic(row: dict) -> dict:
    validate_public({k: v for k, v in row.items() if k != "reference"})
    result = {
        **{k: row[k] for k in (*IDENTITY, "task_id", "prediction", "reference")},
        **numeric_comparison(row["prediction"], row["reference"], row["answer_mode"]),
        "candidates": row["candidates"],
        "candidate_scores": row["candidate_scores"],
        "has_candidates": bool(row["candidates"]),
        "gold_candidate_indices": [],
        "gold_covered": None,
        "best_gold_rank": None,
        "best_gold_tie_rank_min": None,
        "best_gold_tie_rank_max": None,
        "gold_minus_best_wrong_margin": None,
    }
    if not row["candidates"]:
        return result
    gold = result["parsed_reference"]
    correct = [
        i
        for i, text in enumerate(row["candidates"])
        if gold and parsed_value(text, row["answer_mode"])[0] == gold
    ]
    result.update(gold_candidate_indices=correct, gold_covered=bool(correct))
    if not correct:
        return result
    scores = row["candidate_scores"]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    best_gold = next(i for i in order if i in correct)
    wrong = [scores[i] for i in order if i not in correct]
    result.update(
        best_gold_rank=order.index(best_gold) + 1,
        best_gold_tie_rank_min=1 + sum(v > scores[best_gold] for v in scores),
        best_gold_tie_rank_max=sum(v >= scores[best_gold] for v in scores),
        gold_minus_best_wrong_margin=scores[best_gold] - max(wrong) if wrong else None,
    )
    return result


def mean(values: list) -> float | None:
    return math.fsum(float(v) for v in values) / len(values) if values else None


def summarize_diagnostics(rows: list[dict]) -> dict:
    candidates = [r for r in rows if r["has_candidates"]]
    covered = [r for r in candidates if r["gold_covered"]]
    distances = [r for r in rows if r["absolute_error"] is not None]
    margins = [r["gold_minus_best_wrong_margin"] for r in covered]
    homogeneous = len({(group_key(r), r["distance_unit"]) for r in distances}) == 1
    return {
        "count": len(rows),
        "formal_correct": sum(r["formal_exact"] for r in rows),
        "formal_task_correct": mean([r["formal_exact"] for r in rows]),
        "prediction_parse_failures": sum(not r["prediction_parse_ok"] for r in rows),
        "reference_parse_failures": sum(not r["reference_parse_ok"] for r in rows),
        "equivalent_but_formally_wrong": sum(r["equivalent_but_formally_wrong"] for r in rows),
        "candidate_requests": len(candidates),
        "unconstrained_requests": len(rows) - len(candidates),
        "gold_covered": len(covered),
        "gold_missing_from_candidates": len(candidates) - len(covered),
        "gold_rank_denominator": len(covered),
        "gold_rank_histogram": dict(sorted(Counter(r["best_gold_rank"] for r in covered).items())),
        "mean_gold_rank": mean([r["best_gold_rank"] for r in covered]),
        "mean_gold_minus_best_wrong_margin": mean([v for v in margins if v is not None]),
        "distance_denominator": len(distances),
        "distance_units": dict(Counter(r["distance_unit"] for r in distances)),
        "distance_aggregation_allowed": homogeneous,
        "mean_absolute_error": mean([r["absolute_error"] for r in distances])
        if homogeneous
        else None,
        "mean_signed_error": mean([r["signed_error"] for r in distances]) if homogeneous else None,
        "mean_absolute_lower_error": mean(
            [r["absolute_lower_error"] for r in distances if r["absolute_lower_error"] is not None]
        )
        if homogeneous
        else None,
        "mean_absolute_upper_error": mean(
            [r["absolute_upper_error"] for r in distances if r["absolute_upper_error"] is not None]
        )
        if homogeneous
        else None,
        "prediction_histogram": dict(sorted(Counter(r["parsed_prediction"] for r in rows).items())),
        "reference_histogram": dict(sorted(Counter(r["parsed_reference"] for r in rows).items())),
        "distance_note": "Numeric raw-unit error; range midpoint in percentage points; not scoring",
    }


def support_summary(records: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in records:
        if row["answer_mode"] in MODES:
            grouped[group_key(row)].append(row)
    groups = {}
    for key, rows in sorted(grouped.items()):
        mode = rows[0]["answer_mode"]
        parsed = [parsed_value(r["answer"], mode)[0] for r in rows]
        public = [r["public_candidates"] for r in rows]
        if any(values != public[0] for values in public):
            raise ValueError("Public candidate dictionary changed within a group")
        parsed_public = [parsed_value(v, mode)[0] for v in public[0]]
        groups[key] = {
            "count": len(rows),
            "raw_answer_counts": dict(sorted(Counter(r["answer"] for r in rows).items())),
            "parsed_answer_counts": dict(sorted(Counter(parsed).items())),
            "reference_parse_failures": sum(not value for value in parsed),
            "public_candidates": public[0],
            "public_candidate_label_support": {
                c: sum(bool(g) and g == p for g in parsed) for c, p in zip(public[0], parsed_public)
            },
            "gold_outside_public_candidates": (
                sum(not g or g not in parsed_public for g in parsed) if public[0] else None
            ),
            "record_candidate_requests": sum(bool(r["record_candidates"]) for r in rows),
            "record_vs_public_candidates_differ": sum(
                r["record_candidates"] != r["public_candidates"] for r in rows
            ),
        }
    return {
        "count": len(records),
        "mode_counts": dict(sorted(Counter(r["answer_mode"] for r in records).items())),
        "numeric_groups": groups,
    }


def audit_exposure(
    logs: list[dict],
    plan: dict,
    fit: list[dict],
    *,
    accumulation: int,
    common_step: int,
    expected_updates: int,
) -> dict:
    ids = [r["sample_id"] for r in fit]
    by_id = {r["sample_id"]: r for r in fit}
    planned = plan["ordered_sample_ids"]
    if (
        len(by_id) != len(ids)
        or plan["fit_count"] != len(fit)
        or plan["replacement"] is not False
        or len(planned) != len(set(planned))
        or not set(planned) <= set(ids)
        or len(planned) != plan["optimizer_update_budget"] * accumulation
        or len(logs) != expected_updates
        or not common_step <= len(logs) <= plan["optimizer_update_budget"]
    ):
        raise ValueError("Complete unique exposure plan/log budget mismatch")
    samples = []
    per_update = []
    for step, log in enumerate(logs, 1):
        if (
            type(log["step"]) is not int
            or log["step"] != step
            or len(log["samples"]) != accumulation
        ):
            raise ValueError("Non-contiguous updates or wrong accumulation")
        for sample in log["samples"]:
            if sample["sample_id"] not in by_id:
                raise ValueError("Unknown training sample")
            if any(sample[k] != by_id[sample["sample_id"]][k] for k in IDENTITY):
                raise ValueError("Training sample identity differs from fixed fit")
            samples.append(by_id[sample["sample_id"]])
        per_update.append(
            {
                "step": step,
                "mode_counts": dict(Counter(r["answer_mode"] for r in log["samples"])),
                "group_counts": dict(Counter(group_key(r) for r in log["samples"])),
            }
        )
    actual = [r["sample_id"] for r in samples]
    if actual != planned[: len(actual)] or len(set(actual)) != len(actual):
        raise ValueError("Actual exposure is not the unique planned prefix")
    first = samples[: common_step * accumulation]
    return {
        "optimizer_updates": len(logs),
        "exposures": len(samples),
        "common_step": common_step,
        "common_step_exposures": len(first),
        "actual_sample_ids": actual,
        "all_exposures": support_summary(samples),
        "common_step_exposure_support": support_summary(first),
        "per_update": per_update,
        "plan_prefix_exact": True,
        "no_replacement": True,
    }


def ce_index(report: dict, records: list[dict]) -> dict:
    rows = report["rows"]
    if (
        report["count"] != len(records)
        or len(rows) != len(records)
        or len({r["sample_id"] for r in rows}) != len(records)
    ):
        raise ValueError("Complete unique CE monitor required")
    for row, record in zip(rows, records):
        if any(row[k] != record[k] for k in IDENTITY):
            raise ValueError("CE identity/order differs")
        if any(
            type(row[k]) not in (int, float) or not math.isfinite(row[k]) or row[k] < 0
            for k in CE_FIELDS
        ):
            raise ValueError("Invalid finite nonnegative CE")
    return {r["sample_id"]: {k: r[k] for k in CE_FIELDS} for r in rows}


def paired_ce_summary(current: list[dict], parent: list[dict]) -> dict:
    if [r["sample_id"] for r in current] != [r["sample_id"] for r in parent]:
        raise ValueError("Paired complete numeric cohort required")
    result = {"count": len(current), "by_component": {}}
    for field in CE_FIELDS:
        improved = [(r, p) for r, p in zip(current, parent) if r["ce"][field] < p["ce"][field]]
        result["by_component"][field] = {
            "parent_mean": mean([r["ce"][field] for r in parent]),
            "current_mean": mean([r["ce"][field] for r in current]),
            "improved_count": len(improved),
            "improved_but_formally_wrong": sum(not r["formal_exact"] for r, _ in improved),
            "improved_but_gold_not_top1": sum(
                r["best_gold_rank"] is not None and r["best_gold_rank"] > 1 for r, _ in improved
            ),
        }
    return result
