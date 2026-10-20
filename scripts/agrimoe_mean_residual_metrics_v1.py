"""Post-joint-seal fixed-source pilot metrics, never independent confirmation."""

from __future__ import annotations

from scripts import agrimoe_mean_residual_protocol_v1 as p
from scripts.audit_agrimoe_connector_alignment_v1 import answer_token_f1, normalized_exact_match


def summarize(raw, references):
    expected = {
        "parent_correct",
        "control_correct",
        "control_zero_visual",
        "control_wrong_visual",
        "candidate_correct",
        "candidate_zero_visual",
        "candidate_wrong_visual",
    }
    p.require(set(raw) == expected and len(references) == 16, "Generation groups differ")
    metrics = {}
    for group, rows in raw.items():
        p.require(
            len(rows) == 16 and all(set(row) == {"sample_id", "prediction"} for row in rows),
            "Raw generation fields differ",
        )
        by_source = {source: [] for source in ("cddm", "plantexpertvqa")}
        em = []
        for row, ref in zip(rows, references):
            p.require(row["sample_id"] == ref["sample_id"], "Prediction identity/order differs")
            f1 = answer_token_f1(row["prediction"], ref["reference"])
            em.append(normalized_exact_match(row["prediction"], ref["reference"]))
            by_source[ref["source"]].append(f1)
        p.require(all(len(values) == 8 for values in by_source.values()), "Source counts differ")
        means = {source: sum(values) / 8 for source, values in by_source.items()}
        metrics[group] = {
            "micro_f1": sum(sum(x) for x in by_source.values()) / 16,
            "macro_source_f1": sum(means.values()) / 2,
            "em": sum(em) / 16,
            "source_f1": means,
        }
    candidate = metrics["candidate_correct"]
    control = metrics["control_correct"]
    parent = metrics["parent_correct"]
    checks = {
        "f1_gain_both_ge_02": all(
            candidate["macro_source_f1"] >= baseline["macro_source_f1"] + 0.02
            for baseline in (control, parent)
        ),
        "em_not_lower": candidate["em"] >= max(control["em"], parent["em"]),
        "no_source_drop_over_02": all(
            candidate["source_f1"][s] >= baseline["source_f1"][s] - 0.02
            for s in candidate["source_f1"]
            for baseline in (control, parent)
        ),
        "correct_beats_zero_and_wrong_ge_02": all(
            candidate["micro_f1"] >= metrics["candidate_" + name]["micro_f1"] + 0.02
            for name in ("zero_visual", "wrong_visual")
        ),
    }
    return {
        "metrics": metrics,
        "pilot_gate": {"passed": all(checks.values()), "checks": checks},
        "interpretation": "16 parent-seen Train-derived probe; fixed final checkpoint, exploratory pilot only",
        "independent_confirmation": False,
        "promote": False,
        "claim_sota": False,
    }
