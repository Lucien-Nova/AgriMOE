#!/usr/bin/env python3
"""Exploratory W35 answer-mode contract rescue; immutable Development inputs only."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agrimoe.evaluation.formal_vlm import parse_prediction
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w29_development_raw as raw
from scripts.evaluate_w35_label_blind_development import ROOT, checked, sha256
from scripts.w35_development_decoder_revision import trim_dialogue_tail

MODES = ("short", "numeric", "numeric_range")
FUSED_ROLE = re.compile(r"^(yes|no)(?:user|human|assistant)$", re.I)
EXPECTED_STATE = "W35_MODE_CONTRACT_RESCUE_EXPLORATORY_DEV_ONLY"
BASE = ROOT / "outputs/w35_label_blind_development_20260906_v1"
TOKENS = ROOT / "outputs/w35_candidate_tokens_development_20260907_v1"


def parse(value: str, row: dict[str, Any]) -> str:
    return parse_prediction(
        value,
        answer_mode=row["answer_mode"],
        options=row["options"],
        valid_letters=row["valid_letters"],
    )


def choose_prediction(
    *,
    answer_mode: str,
    generated: str,
    fallback: str,
    ranked: str,
    candidates: Sequence[str],
    options: Sequence[str] = (),
    valid_letters: Sequence[str] = (),
) -> tuple[str, str]:
    """No reference or correctness argument; prefer valid model generation over ranking."""
    if answer_mode not in MODES:
        if ranked != fallback:
            raise ValueError("non-targeted mode changed in candidate surface")
        return fallback, "unchanged"
    public = dict(answer_mode=answer_mode, options=options, valid_letters=valid_letters)
    cleaned = trim_dialogue_tail(generated)
    fused = FUSED_ROLE.fullmatch(cleaned)
    if fused:
        cleaned = fused.group(1)
    parsed = parse_prediction(cleaned, **public)
    if candidates:
        if not candidates or len(candidates) != len(set(candidates)) or ranked not in candidates:
            raise ValueError("ranked answer is not from a unique Train-only candidate list")
        matches = [
            candidate for candidate in candidates if parse_prediction(candidate, **public) == parsed
        ]
        if parsed and len(matches) == 1:
            return matches[0], "generated_valid_train_candidate"
        return ranked, "train_aligned_candidate_ranking"
    if cleaned and parsed:
        return cleaned, "trimmed_free_generation"
    return fallback, "unparsed_fallback"


def read_rows(path: Path, expected: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != expected or len({row["sample_id"] for row in rows}) != expected:
        raise ValueError(f"Incomplete or duplicated frozen rows: {path}")
    return rows


def strip_samples(metrics: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for key, val in metrics.items():
        if key == "per_sample":
            continue
        if isinstance(val, dict):
            result[key] = strip_samples(val)
        else:
            result[key] = val
    return result


def run(protocol: dict, output: Path, config_sha: str) -> None:
    if output.exists():
        raise FileExistsError(output)
    completion = json.loads(checked(protocol["baseline_completion"]).read_text())
    baseline_path = checked(protocol["baseline"])
    if (
        completion.get("status") != "W35_FROZEN_LABEL_BLIND_DEVELOPMENT_COMPLETED"
        or completion.get("sample_count") != 4867
        or completion.get("parameter_updates") != 0
        or completion.get("test_forwards") != 0
        or completion.get("result_sha256") != protocol["baseline"]["sha256"]
    ):
        raise ValueError("Frozen W35 full-Development completion barrier failed")
    token_completion = json.loads(checked(protocol["token_completion"]).read_text())
    token_result = checked(protocol["token_result"])
    if (
        token_completion.get("status") != "DEVELOPMENT_TOKEN_EOS_CASE_DIAGNOSIS_COMPLETED"
        or token_completion.get("sample_count") != 1018
        or token_completion.get("test_forwards") != 0
        or token_completion.get("parameter_updates") != 0
        or token_completion.get("result_sha256") != protocol["token_result"]["sha256"]
        or not token_result.is_file()
    ):
        raise ValueError("Frozen Train-fit candidate-format diagnosis is not complete")
    frozen = json.loads(baseline_path.read_text())
    if (
        frozen.get("sample_count") != 4867
        or frozen.get("policy_audit", {}).get("w36_used") is not False
    ):
        raise ValueError("Wrong baseline or W36 label-dependent selection")
    original = json.loads(checked(protocol["original_protocol"]).read_text())
    old = json.loads(checked(protocol["historical_comparison"]).read_text())
    rows = frozen["composite_predictions"]
    generated = read_rows(checked(protocol["generated"]), 4867)
    upper = read_rows(checked(protocol["train_aligned_candidates"]), 4867)
    candidates = read_rows(checked(protocol["candidate_rows"]), 1018)
    candidate_map = {row["sample_id"]: row for row in candidates}
    proposed: list[dict] = []
    public_rows: list[dict] = []
    routes: Counter[str] = Counter()
    changed = 0
    for baseline, gen, aligned in zip(rows, generated, upper):
        expected = {
            k: baseline[k]
            for k in (
                "sample_id",
                "dataset",
                "task_category",
                "task_id",
                "answer_mode",
                "prompt_sha256",
                "max_new_tokens",
                "options",
                "valid_letters",
            )
        }
        if any(any(row.get(key) != val for key, val in expected.items()) for row in (gen, aligned)):
            raise ValueError("W35 generated and Train-aligned inputs differ in identity/order")
        sid = baseline["sample_id"]
        candidate = candidate_map.get(sid)
        if candidate is not None:
            if any(candidate.get(key) != val for key, val in expected.items()):
                raise ValueError("Candidate input identity or prompt drifted")
            values = candidate["train_candidates"]
            if candidate["prediction"] not in values or aligned["prediction"] not in values:
                raise ValueError(
                    "Train-aligned selected answer escaped frozen candidate dictionary"
                )
        else:
            if aligned["prediction"] != gen["prediction"]:
                raise ValueError("Non-candidate prediction changed in the casing diagnosis")
            values = ()
        prediction, route = choose_prediction(
            answer_mode=baseline["answer_mode"],
            generated=gen["prediction"],
            fallback=baseline["prediction"],
            ranked=aligned["prediction"],
            candidates=values,
            options=baseline["options"],
            valid_letters=baseline["valid_letters"],
        )
        if candidate is not None and prediction not in values:
            raise ValueError("Output candidate not from Train-only dictionary")
        if (
            baseline["answer_mode"] in ("generation", "choice")
            and prediction != baseline["prediction"]
        ):
            raise ValueError("Generation or choice predictions changed")
        proposed.append({**baseline, "prediction": prediction})
        public_rows.append(
            {
                "sample_id": sid,
                "answer_mode": baseline["answer_mode"],
                "prediction": prediction,
                "route": route,
            }
        )
        routes[route] += 1
        changed += prediction != baseline["prediction"]
    if len(proposed) != 4867 or sum(routes.values()) != 4867:
        raise ValueError("Rescue cohort incomplete")
    scores = common.grouped_metrics(proposed)
    previous = common.grouped_metrics(rows)
    if previous["primary"] != frozen["metrics"]["primary"]:
        raise ValueError("Original frozen W35 rescoring differs")
    w28 = old["metrics"][raw.W28_LABEL]
    proposed_by_id = {row["sample_id"]: row for row in proposed}
    checked_candidates = [
        {**candidate, "prediction": proposed_by_id[candidate["sample_id"]]["prediction"]}
        for candidate in candidates
    ]
    checks = raw.raw_gate_checks(
        original,
        {raw.RAW_LABEL: scores, raw.W28_LABEL: w28},
        checked_candidates,
        parameters_unchanged=True,
    )
    transition: dict[str, dict[str, int]] = {}
    for old_sample, new_sample in zip(
        previous["overall"]["per_sample"], scores["overall"]["per_sample"]
    ):
        mode = old_sample["answer_mode"]
        bucket = transition.setdefault(mode, {"wrong_to_right": 0, "right_to_wrong": 0})
        bucket["wrong_to_right"] += (
            old_sample["task_correct"] == 0 and new_sample["task_correct"] == 1
        )
        bucket["right_to_wrong"] += (
            old_sample["task_correct"] == 1 and new_sample["task_correct"] == 0
        )
    output.mkdir(parents=True, exist_ok=False)
    predictions = output / "predictions_reference_free.jsonl"
    with predictions.open("x") as stream:
        for row in public_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "status": "W35_EXPLORATORY_MODE_CONTRACT_DEVELOPMENT_COMPLETED",
        "scope": "Development-informed combination, not independent candidate/Test result",
        "config_sha256": config_sha,
        "sample_count": len(proposed),
        "candidate_count": len(candidates),
        "changed_predictions": changed,
        "routes": dict(routes),
        "primary_before": previous["primary"],
        "primary_after": scores["primary"],
        "transition": transition,
        "original_gate_checks": checks,
        "original_gate_passed": all(checks.values()),
        "metrics_after": strip_samples(scores),
        "predictions_sha256": sha256(predictions),
        "policy_audit": {
            "model_forwards": 0,
            "parameter_updates": 0,
            "test_forwards": 0,
            "reference_passed_to_selector": False,
            "formal_test_authorized": False,
            "development_previously_used_for_strategy_design": True,
        },
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (output / "completion.json").write_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "sample_count": 4867,
                "report_sha256": sha256(report_path),
                "predictions_sha256": sha256(predictions),
                "parameter_updates": 0,
                "test_forwards": 0,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "primary_before": report["primary_before"],
                "primary_after": report["primary_after"],
                "gate": checks,
                "transitions": transition,
            },
            indent=2,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if sha256(args.protocol) != args.sha256:
        raise ValueError("Rescue protocol SHA differs")
    protocol = json.loads(args.protocol.read_text())
    if (
        protocol.get("status") != EXPECTED_STATE
        or protocol.get("test_allowed") is not False
        or protocol.get("holdout_allowed") is not False
        or protocol.get("parameter_updates") != 0
        or protocol.get("model_forwards") != 0
        or protocol.get("sample_count") != 4867
        or protocol.get("candidate_count") != 1018
    ):
        raise PermissionError("Incorrect exploratory Development boundary")
    for entry in protocol["implementation"]:
        checked(entry)
    output = ROOT / protocol["output"]
    if ROOT not in output.resolve().parents or output.exists():
        raise FileExistsError("Refusing to overwrite or leave project workspace")
    run(protocol, output, args.sha256)


if __name__ == "__main__":
    main()
