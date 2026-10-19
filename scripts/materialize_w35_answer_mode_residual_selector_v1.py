"""Materialize the fixed answer-mode residual selector on 332 Train-monitor rows."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from scripts import diagnose_w35_generation_choice_consistency_output_failure_v1 as base
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import (
    w35_accum32_horizon128_generation4_choice1_consistency_gpu5_outputs_v1 as contract,
)

EXPECTED_STATUS = "W35_ANSWER_MODE_RESIDUAL_SELECTOR_MONITOR_REGISTERED"
RESULT_STATUS = "W35_ANSWER_MODE_RESIDUAL_SELECTOR_MONITOR_COMPLETED"
DIAGNOSIS_STATUS = "W35_GENERATION4_CHOICE1_CONSISTENCY_FAILURE_DIAGNOSIS_COMPLETED"
SAMPLE_COUNT = 332
ANSWER_MODES = {"generation", "short", "choice", "numeric", "numeric_range"}
IDENTITY = (
    "sample_id",
    "dataset",
    "task_category",
    "task_id",
    "answer_mode",
    "options",
    "valid_letters",
    "max_new_tokens",
    "candidates",
    "decoder_variant",
)
ZERO = {
    "model_forwards": 0,
    "parameter_updates": 0,
    "development_forwards": 0,
    "test_forwards": 0,
}


def route_source(answer_mode: str) -> str:
    """Return the preregistered source without consulting labels or predictions."""

    base.require(answer_mode in ANSWER_MODES, f"Unsupported answer mode: {answer_mode}")
    return "parent" if answer_mode == "generation" else "residual"


def select_rows(
    parent: list[dict],
    residual: list[dict],
    *,
    scored: bool,
    expected_count: int = SAMPLE_COUNT,
) -> tuple[list[dict], dict[str, int]]:
    """Compose rows using only their predeclared public answer mode."""

    base.require(
        len(parent) == len(residual) == expected_count,
        f"Complete paired {expected_count}-row inputs required",
    )
    base.require(
        len({row.get("sample_id") for row in parent}) == expected_count,
        "Parent sample identities are not unique",
    )
    base.require(
        len({row.get("sample_id") for row in residual}) == expected_count,
        "Residual sample identities are not unique",
    )
    selected: list[dict] = []
    routes: Counter[str] = Counter()
    identity = IDENTITY + (("reference",) if scored else ())
    for control, treatment in zip(parent, residual):
        base.require(
            all(control.get(key) == treatment.get(key) for key in identity),
            "Selector pair identity/order drift",
        )
        if not scored:
            base.require(
                "reference" not in control
                and "answer" not in control
                and "reference" not in treatment
                and "answer" not in treatment,
                "Reference leaked into public selector inputs",
            )
        source = route_source(str(control.get("answer_mode")))
        selected.append(dict(control if source == "parent" else treatment))
        routes[source] += 1
    base.require(set(routes) == {"parent", "residual"}, "Both routes must be exercised")
    return selected, dict(sorted(routes.items()))


def primary(rows: list[dict]) -> dict:
    metrics = common.grouped_metrics(rows)
    validated = contract.original._validate_metrics("selector", metrics)
    return contract.validate_primary_summary(metrics, validated)


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def publish(
    output: Path,
    analysis: dict,
    raw: list[dict],
    scored: list[dict],
    inputs: base.Inputs,
    config_sha256: str,
) -> None:
    """Publish the four immutable selector artifacts without partial output."""

    base.require(not output.exists(), f"Refusing to overwrite selector output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.parent / f".{output.name}.tmp-{os.getpid()}"
    base.require(not temporary.exists(), f"Temporary selector path exists: {temporary}")
    temporary.mkdir()
    try:
        _write_jsonl(temporary / "selector_raw.jsonl", raw)
        _write_jsonl(temporary / "selector_scored.jsonl", scored)
        _write_json(temporary / "analysis.json", analysis)
        artifacts = {
            name: base.sha256(temporary / name)
            for name in ("selector_raw.jsonl", "selector_scored.jsonl", "analysis.json")
        }
        completion = {
            "status": RESULT_STATUS,
            "config_sha256": config_sha256,
            "artifacts_sha256": artifacts,
            "consumed_artifacts": list(inputs.artifacts.values()),
            **ZERO,
        }
        _write_json(temporary / "completion.json", completion)
        inputs.recheck()
        os.replace(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _validate_registration(config: dict) -> None:
    fixed = {
        "schema_version": 1,
        "status": EXPECTED_STATUS,
        "scope": "Train-only historical output selector",
        "sample_count": SAMPLE_COUNT,
        "routing_input": "predeclared_answer_mode_from_public_prompt_contract",
        "generation_delta_scale": 0.0,
        "non_generation_delta_scale": 1.0,
        "automatic_training": False,
        "automatic_promotion": False,
        **ZERO,
    }
    for key, value in fixed.items():
        base.require(config.get(key) == value, f"Selector registration: {key}")


def _validate_diagnosis(config: dict, analysis: dict, completion: dict) -> dict:
    base.require(analysis.get("status") == DIAGNOSIS_STATUS, "Diagnosis is incomplete")
    base.require(completion.get("status") == DIAGNOSIS_STATUS, "Diagnosis completion status")
    base.require(
        completion.get("analysis_sha256") == config["diagnosis_analysis"]["sha256"],
        "Diagnosis completion does not bind analysis",
    )
    for value, label in ((analysis, "diagnosis"), (completion, "diagnosis completion")):
        base.validate_zero_counters(value, ZERO, label)
    decision = analysis.get("decision", {})
    base.require(
        decision.get("next_single_variable")
        == "answer_mode_conditioned_residual_delta_scope"
        and decision.get("treatment_generation_delta_scale") == 0.0
        and decision.get("fixed_non_generation_delta_scale") == 1.0
        and decision.get("routing_input")
        == "predeclared_answer_mode_from_public_prompt_contract"
        and decision.get("reference_used_for_routing") is False
        and decision.get("development_or_test_selection") is False,
        "Diagnosis did not authorize the fixed selector hypothesis",
    )
    counterfactual = analysis.get(
        "answer_mode_conditioned_residual_counterfactual", {}
    )
    base.require(
        counterfactual.get("screen", {}).get("output_screen_pass") is True,
        "Registered selector counterfactual did not pass",
    )
    return counterfactual


def run(path: Path, digest: str) -> dict:
    base.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only selector")
    inputs = base.Inputs()
    config = inputs.json({"path": str(path), "sha256": digest})
    _validate_registration(config)
    for entry in config["implementation"]:
        inputs.bind(entry)

    diagnosis_config = inputs.json(config["diagnosis_config"])
    diagnosis_analysis = inputs.json(config["diagnosis_analysis"])
    diagnosis_completion = inputs.json(config["diagnosis_completion"])
    counterfactual = _validate_diagnosis(
        config, diagnosis_analysis, diagnosis_completion
    )
    base.require(
        diagnosis_config.get("status")
        == "W35_GENERATION4_CHOICE1_CONSISTENCY_FAILURE_DIAGNOSIS_REGISTERED",
        "Wrong diagnosis registration",
    )

    source_config = inputs.json(config["source_output_config"])
    source_completion = inputs.json(config["source_output_completion"])
    base.require(
        source_config.get("output_review_policy") == config.get("output_review_policy")
        and source_config.get("sample_count") == SAMPLE_COUNT,
        "Original output gate or sample contract changed",
    )
    base.require(source_completion.get("status") == "COMPLETED", "Source outputs incomplete")
    base.require(
        source_completion.get("config_sha256") == config["source_output_config"]["sha256"],
        "Source completion config mismatch",
    )
    base.validate_zero_counters(source_completion, base.REUSED_OUTPUT_ZERO, "Source completion")

    parent_checkpoint = inputs.bind(config["parent_checkpoint"])
    residual_delta = inputs.bind(config["residual_delta"])
    cases = source_config.get("cases", [])
    base.require(
        len(cases) == 2
        and cases[0].get("checkpoint") == {
            "path": str(parent_checkpoint),
            "sha256": config["parent_checkpoint"]["sha256"],
        }
        and cases[1].get("checkpoint") == {
            "path": str(residual_delta),
            "sha256": config["residual_delta"]["sha256"],
        },
        "Selector model package differs from the audited output cases",
    )

    parent_raw = inputs.jsonl(config["parent_raw"])
    residual_raw = inputs.jsonl(config["residual_raw"])
    parent_scored = inputs.jsonl(config["parent_scored"])
    residual_scored = inputs.jsonl(config["residual_scored"])
    base.validate_prediction_pair(parent_raw, parent_scored, "parent")
    base.validate_prediction_pair(residual_raw, residual_scored, "residual")
    selected_raw, raw_routes = select_rows(parent_raw, residual_raw, scored=False)
    selected_scored, scored_routes = select_rows(
        parent_scored, residual_scored, scored=True
    )
    base.require(raw_routes == scored_routes, "Raw/scored route counts differ")
    base.validate_prediction_pair(selected_raw, selected_scored, "selector")
    base.require(
        scored_routes == {"parent": 178, "residual": 154},
        "Registered selector route counts changed",
    )

    parent_primary = primary(parent_scored)
    selector_primary = primary(selected_scored)
    difference = contract.original.primary_difference(selector_primary, parent_primary)
    screen = contract.original.output_screen(difference)
    base.require(
        selector_primary == counterfactual.get("primary")
        and difference == counterfactual.get("vs_parent")
        and screen == counterfactual.get("screen"),
        "Materialized selector does not reproduce its registered counterfactual",
    )
    base.require(screen["output_screen_pass"] is True, "Materialized selector gate failed")

    analysis = {
        "schema_version": 1,
        "status": RESULT_STATUS,
        "scope": "Train-only historical output selector",
        "external_model_name": "AgriMoE",
        "selector": {
            "routing_input": "predeclared_answer_mode_from_public_prompt_contract",
            "rule": {
                "generation_delta_scale": 0.0,
                "non_generation_delta_scale": 1.0,
            },
            "route_counts": scored_routes,
            "reference_used_for_routing": False,
            "base_checkpoint": config["parent_checkpoint"],
            "residual_adapter": config["residual_delta"],
        },
        "sample_count": SAMPLE_COUNT,
        "primary": selector_primary,
        "vs_parent": difference,
        "screen": screen,
        "eligible_for_separate_development_registration": True,
        "development_accessed": False,
        "test_accessed": False,
        "automatic_promotion": False,
        **ZERO,
    }
    inputs.recheck()
    publish(
        base.Inputs.path(config["output"]),
        analysis,
        selected_raw,
        selected_scored,
        inputs,
        digest,
    )
    return analysis


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    result = run(args.config, args.sha256)
    print(
        json.dumps(
            {
                "status": result["status"],
                "primary": result["primary"],
                "route_counts": result["selector"]["route_counts"],
                "screen_pass": result["screen"]["output_screen_pass"],
                "eligible_for_separate_development_registration": result[
                    "eligible_for_separate_development_registration"
                ],
                **ZERO,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
