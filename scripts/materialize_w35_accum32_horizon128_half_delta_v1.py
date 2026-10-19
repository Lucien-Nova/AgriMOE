"""Materialize one Train-monitor-selected half-delta follow-up candidate.

This is a CPU-only transformation of the audited step-0 and step-4 trainable
role tensors.  It performs no model forward or parameter update and refuses to
run unless the complete 332-row full-delta output review failed its registered
screen.  Development and Test are not inputs.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.evaluation.formal_vlm import score_prediction_rows
from scripts import audit_w35_accum32_horizon128_terminal as terminal
from scripts.evaluate_w35_label_blind_development import sha256, write_json
from scripts.w35_frozen_runtime import ROOT


SCALE = 0.5
ARM = "accumulation_32_horizon128"
SOURCE_CASE = "accumulation_32_horizon128_exposure_0128"
CASE = "accumulation_32_horizon128_half_delta_exposure_0128"
OUTPUT = ROOT / "outputs/w35_accum32_horizon128_half_delta_20260911_v1"
SCRIPT = ROOT / "scripts/materialize_w35_accum32_horizon128_half_delta_v1.py"
TEST = ROOT / "tests/test_w35_accum32_horizon128_half_delta_v1.py"

INPUTS = {
    "output_config": {
        "path": ROOT / "configs/formal_comparisons/stage3/w35_accum32_horizon128_outputs_gpu5_v2.json",
        "sha256": "9c3a55d7d1a7a2aa29ab54c46b599d7ee4277d54a8a0083a7911f50fb333420f",
    },
    "output_result": {
        "path": ROOT / "outputs/w35_accum32_horizon128_monitor_outputs_gpu5_20260911_v2/result.json",
        "sha256": "5e77f128a71bd6b5ead3f34237b094a796e41c135ac382a18f6e9b2109c68bc6",
    },
    "output_analysis": {
        "path": ROOT / "outputs/w35_accum32_horizon128_monitor_outputs_gpu5_20260911_v2/analysis.json",
        "sha256": "58d11082d8ca7505b71fb138ad75b3ca9935595957af90c73fbf611906845f6f",
    },
    "output_completion": {
        "path": ROOT / "outputs/w35_accum32_horizon128_monitor_outputs_gpu5_20260911_v2/completion.json",
        "sha256": "b8825e5af05de0a783257764ed0cbdb7ccf2c214e366d63df05b2cce65667632",
    },
    "step0": {
        "path": ROOT / "outputs/w35_accum32_horizon128_gpu2_20260911_v1/accumulation_32_horizon128_step_0000_delta.pt",
        "sha256": "f8ef1f2b39de25e19735359fc215dda9d969d4a855c409f64fe1802d98f0e882",
    },
    "step4": {
        "path": ROOT / "outputs/w35_accum32_horizon128_gpu2_20260911_v1/accumulation_32_horizon128_step_0004_delta.pt",
        "sha256": "ab0acc4773616895740c871c009007a5eedcb32572c6f49c66e1bd11b0601b19",
    },
}


def checked_input(entry: dict[str, Any]) -> Path:
    path = Path(entry["path"]).resolve()
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"Bound half-delta input changed: {path}")
    return path


def interpolate_states(
    parent: dict[str, torch.Tensor],
    candidate: dict[str, torch.Tensor],
    scale: float,
) -> dict[str, torch.Tensor]:
    if not 0.0 < scale < 1.0 or parent.keys() != candidate.keys():
        raise ValueError("Half-delta interpolation contract differs")
    output = {}
    for name in parent:
        first, second = parent[name], candidate[name]
        if (
            not torch.is_tensor(first)
            or not torch.is_tensor(second)
            or first.shape != second.shape
            or first.dtype != second.dtype
            or not first.is_floating_point()
        ):
            raise ValueError(f"Incompatible trainable role tensor: {name}")
        output[name] = torch.lerp(first, second, scale).contiguous()
    return output


def projected_structured_decisions(
    parent_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    scale: float,
) -> dict[str, Any]:
    if not parent_rows or len(parent_rows) != len(candidate_rows):
        raise ValueError("Output cohorts differ")
    parent_scores = {
        row["sample_id"]: row
        for row in score_prediction_rows(parent_rows)["per_sample"]
    }
    projected_rows = []
    transitions = []
    candidate_score_rows = 0
    for parent, candidate in zip(parent_rows, candidate_rows):
        identity = ("sample_id", "dataset", "task_category", "answer_mode", "reference")
        if any(parent[key] != candidate[key] for key in identity):
            raise ValueError("Paired output identity differs")
        options = parent.get("candidates")
        first, second = parent.get("candidate_scores"), candidate.get("candidate_scores")
        if not options:
            continue
        candidate_score_rows += 1
        if (
            not isinstance(first, list)
            or not isinstance(second, list)
            or len(options) != len(first)
            or len(first) != len(second)
        ):
            raise ValueError("Candidate score surface differs")
        scores = [(1.0 - scale) * a + scale * b for a, b in zip(first, second)]
        prediction = str(options[max(range(len(scores)), key=scores.__getitem__)])
        row = {**parent, "prediction": prediction}
        projected_rows.append(row)
        if prediction != parent["prediction"]:
            transitions.append(row)
    scored = {
        row["sample_id"]: row
        for row in score_prediction_rows(projected_rows)["per_sample"]
    }
    effects = Counter()
    rows = []
    for row in transitions:
        before = parent_scores[row["sample_id"]]
        after = scored[row["sample_id"]]
        metric = "token_f1" if row["answer_mode"] == "generation" else "task_correct"
        difference = float(after[metric]) - float(before[metric])
        direction = "improved" if difference > 0 else "regressed" if difference < 0 else "neutral"
        effects[f"{row['answer_mode']}::{direction}"] += 1
        rows.append(
            {
                "sample_id": row["sample_id"],
                "dataset": row["dataset"],
                "answer_mode": row["answer_mode"],
                "parent_prediction": next(
                    value["prediction"]
                    for value in parent_rows
                    if value["sample_id"] == row["sample_id"]
                ),
                "projected_prediction": row["prediction"],
                "reference": row["reference"],
                "primary_difference": difference,
            }
        )
    return {
        "method": "linear interpolation of saved endpoint candidate log-likelihoods; diagnostic only",
        "scale": scale,
        "candidate_score_rows": candidate_score_rows,
        "transition_count": len(transitions),
        "effects": dict(sorted(effects.items())),
        "transitions": rows,
    }


def load_rows(completion: dict[str, Any], name: str) -> list[dict[str, Any]]:
    relative = f"gpu/{name}_scored.jsonl"
    path = INPUTS["output_completion"]["path"].parent / relative
    if completion["artifacts_sha256"].get(relative) != sha256(path):
        raise ValueError(f"Completed output row binding differs: {relative}")
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise PermissionError("Half-delta materialization is CPU-only")
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite half-delta output: {OUTPUT}")
    for entry in INPUTS.values():
        checked_input(entry)
    for path in (SCRIPT, TEST):
        if not path.is_file():
            raise FileNotFoundError(path)

    config = json.loads(INPUTS["output_config"]["path"].read_text())
    result = json.loads(INPUTS["output_result"]["path"].read_text())
    analysis = json.loads(INPUTS["output_analysis"]["path"].read_text())
    completion = json.loads(INPUTS["output_completion"]["path"].read_text())
    source = analysis["cases"][SOURCE_CASE]
    if (
        result.get("status") != "ACCUM32_HORIZON128_COMPLETE_MONITOR_OUTPUTS_COMPLETED"
        or completion.get("status") != "COMPLETED"
        or result.get("sample_count") != 332
        or result.get("sample_requests") != 664
        or analysis.get("candidates_for_development_registration") != []
        or source.get("ce_selected_eligible") is not True
        or source.get("candidate_ready_for_development_registration") is not False
        or source.get("screen", {}).get("output_screen_pass") is not False
    ):
        raise ValueError("Half-delta requires the completed failed full-delta output review")
    if any(result.get(key) != 0 for key in ("parameter_updates", "development_forwards", "test_forwards")):
        raise ValueError("Source output review crossed the zero-work boundary")

    parent_rows = load_rows(completion, "parent")
    candidate_rows = load_rows(completion, SOURCE_CASE)
    projection = projected_structured_decisions(parent_rows, candidate_rows, SCALE)
    if (
        projection["candidate_score_rows"] != 93
        or projection["transition_count"] != 4
        or projection["effects"] != {"numeric::improved": 3, "short::neutral": 1}
    ):
        raise ValueError("Half-delta prospective structured decision evidence changed")

    step0 = torch.load(INPUTS["step0"]["path"], map_location="cpu", weights_only=False)
    step4 = torch.load(INPUTS["step4"]["path"], map_location="cpu", weights_only=False)
    fixed = {
        "format_version": 1,
        "config_sha256": "f641658746e0e65f44df2e79a703d21f4e6f8445a62cc73c097c1ede05910a31",
        "parent": config["cases"][0]["checkpoint"],
        "arm": ARM,
    }
    for payload, updates, exposures in ((step0, 0, 0), (step4, 4, 128)):
        if any(payload.get(key) != value for key, value in fixed.items()):
            raise ValueError("Training checkpoint identity changed")
        if payload.get("optimizer_updates") != updates or payload.get("sample_exposures") != exposures:
            raise ValueError("Training checkpoint boundary changed")
    state = interpolate_states(step0["model_state"], step4["model_state"], SCALE)
    if len(state) != 393 or any(value.dtype != torch.float32 for value in state.values()):
        raise ValueError("Half-delta trainable role roster differs")

    squared_full = math.fsum(
        float(torch.sum((step4["model_state"][name] - step0["model_state"][name]).double() ** 2))
        for name in state
    )
    squared_half = math.fsum(
        float(torch.sum((state[name] - step0["model_state"][name]).double() ** 2))
        for name in state
    )
    ratio = math.sqrt(squared_half / squared_full)
    if not math.isclose(ratio, SCALE, rel_tol=2e-6, abs_tol=2e-8):
        raise RuntimeError("Materialized delta norm does not match the registered scale")

    OUTPUT.mkdir(parents=True)
    checkpoint = OUTPUT / "half_delta.pt"
    torch.save(
        {
            "format_version": 1,
            "scope": "Train-only half-delta follow-up; requires blind output review",
            "source_config_sha256": fixed["config_sha256"],
            "parent": fixed["parent"],
            "arm": ARM,
            "source_optimizer_updates": 4,
            "source_sample_exposures": 128,
            "delta_scale": SCALE,
            "model_state": state,
        },
        checkpoint,
    )
    checkpoint_entry = {"path": str(checkpoint), "sha256": sha256(checkpoint)}
    weight_identity = terminal.state_digest(state)
    diagnostic = {
        "status": "ACCUM32_HORIZON128_HALF_DELTA_DIAGNOSTIC_PASS",
        "scope": "Train-monitor only",
        "source_case": SOURCE_CASE,
        "source_primary": source["primary"],
        "source_vs_parent": source["vs_parent"],
        "source_screen": source["screen"],
        "selection": {
            "variable": "delta_scale",
            "registered_value": SCALE,
            "candidate_count": 1,
            "reason": "retain projected numeric repairs below the observed harmful WHU short-answer crossing",
        },
        "prospective_structured_projection": projection,
        "tensor_count": len(state),
        "delta_l2_ratio_vs_step4": ratio,
        "weight_identity": weight_identity,
        "checkpoint": checkpoint_entry,
        "model_forwards": 0,
        "parameter_updates": 0,
        "development_forwards": 0,
        "test_forwards": 0,
        "automatic_promotion": False,
    }
    write_json(OUTPUT / "diagnostic.json", diagnostic)
    proposal = {
        "status": "PROPOSED_HALF_DELTA_REQUIRES_BLIND_OUTPUT_REGISTRATION",
        "scope": "Train-only",
        "source_failed_output": INPUTS["output_analysis"],
        "delta_scale": SCALE,
        "cases": [
            config["cases"][0],
            {
                "name": CASE,
                "checkpoint": checkpoint_entry,
                "arm": ARM,
                "source_optimizer_updates": 4,
                "source_sample_exposures": 128,
                "delta_scale": SCALE,
                "aliases": ["half_delta_followup"],
                "weight_identity": weight_identity,
            },
        ],
        "automatic_training": False,
        "automatic_promotion": False,
        "development_or_test": False,
        "model_forwards": 0,
        "parameter_updates": 0,
        "development_forwards": 0,
        "test_forwards": 0,
    }
    write_json(OUTPUT / "output_proposal.json", proposal)
    artifacts = {
        "checkpoint": checkpoint_entry,
        "diagnostic": {"path": str(OUTPUT / "diagnostic.json"), "sha256": sha256(OUTPUT / "diagnostic.json")},
        "proposal": {"path": str(OUTPUT / "output_proposal.json"), "sha256": sha256(OUTPUT / "output_proposal.json")},
        "implementation": {
            str(SCRIPT): sha256(SCRIPT),
            str(TEST): sha256(TEST),
        },
        "inputs": {key: {"path": str(value["path"]), "sha256": value["sha256"]} for key, value in INPUTS.items()},
    }
    write_json(
        OUTPUT / "completion.json",
        {
            "status": "ACCUM32_HORIZON128_HALF_DELTA_MATERIALIZED",
            "delta_scale": SCALE,
            "weight_identity": weight_identity,
            "artifacts": artifacts,
            "model_forwards": 0,
            "parameter_updates": 0,
            "development_forwards": 0,
            "test_forwards": 0,
        },
    )
    print(json.dumps({"status": "HALF_DELTA_MATERIALIZED", "checkpoint": checkpoint_entry, "weight_identity": weight_identity, "delta_l2_ratio": ratio}))


if __name__ == "__main__":
    main()
