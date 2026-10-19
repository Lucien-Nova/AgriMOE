"""Materialize the single 3/8-delta Train-monitor follow-up candidate."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch

from scripts import audit_w35_accum32_horizon128_terminal as terminal
from scripts import materialize_w35_accum32_horizon128_half_delta_v1 as common
from scripts.materialize_w35_accum32_horizon128_half_delta_v2 import write_json_path_safe
from scripts.evaluate_w35_label_blind_development import sha256
from scripts.w35_frozen_runtime import ROOT


SCALE = 0.375
CASE = "accumulation_32_horizon128_three_eighths_delta_exposure_0128"
OUTPUT = ROOT / "outputs/w35_accum32_horizon128_three_eighths_delta_20260911_v1"
SCRIPT = ROOT / "scripts/materialize_w35_accum32_horizon128_three_eighths_v1.py"
TEST = ROOT / "tests/test_w35_accum32_horizon128_three_eighths_v1.py"
HALF = {
    "result": {
        "path": ROOT / "outputs/w35_accum32_horizon128_half_delta_outputs_gpu5_20260911_v1/result.json",
        "sha256": "373104e467a11a06ab69af7e3016ea330ac02316eaa6f51cfab82cb680007115",
    },
    "analysis": {
        "path": ROOT / "outputs/w35_accum32_horizon128_half_delta_outputs_gpu5_20260911_v1/analysis.json",
        "sha256": "dbd5c59b07255d0db37e03c764937881ce1d1840e54cfe30cf55e428b8f38b23",
    },
    "completion": {
        "path": ROOT / "outputs/w35_accum32_horizon128_half_delta_outputs_gpu5_20260911_v1/completion.json",
        "sha256": "930a64c3157c2514dd2d3e9a848c3cba412cda693d944fd625a49e06c56ae768",
    },
}


def checked(entry) -> Path:
    path = Path(entry["path"]).resolve()
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"Bound 3/8-delta input changed: {path}")
    return path


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise PermissionError("3/8-delta materialization is CPU-only")
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite 3/8-delta output: {OUTPUT}")
    for entry in (*common.INPUTS.values(), *HALF.values()):
        checked(entry)
    for path in (SCRIPT, TEST):
        if not path.is_file():
            raise FileNotFoundError(path)

    full_completion = json.loads(checked(common.INPUTS["output_completion"]).read_text())
    half_result = json.loads(checked(HALF["result"]).read_text())
    half_analysis = json.loads(checked(HALF["analysis"]).read_text())
    half_completion = json.loads(checked(HALF["completion"]).read_text())
    half_name = "accumulation_32_horizon128_half_delta_exposure_0128"
    half_case = half_analysis["cases"][half_name]
    criteria = half_case["screen"]["criteria"]
    if (
        half_result.get("status") != "ACCUM32_HORIZON128_COMPLETE_MONITOR_OUTPUTS_COMPLETED"
        or half_completion.get("status") != "COMPLETED"
        or half_analysis.get("candidates_for_development_registration") != []
        or half_case.get("candidate_ready_for_development_registration") is not False
        or criteria.get("generation_not_lower") is not False
        or any(
            criteria.get(key) is not True
            for key in (
                "all_finite",
                "all_five_modes_present",
                "macro_strictly_better",
                "short_not_lower",
                "no_mode_drop_over_002",
                "no_dataset_drop_over_003",
            )
        )
    ):
        raise ValueError("3/8 delta requires half delta to fail only generation non-regression")
    if any(half_result.get(key) != 0 for key in ("parameter_updates", "development_forwards", "test_forwards")):
        raise ValueError("Half-delta review crossed the zero-work boundary")

    parent_rows = common.load_rows(full_completion, "parent")
    full_rows = common.load_rows(full_completion, common.SOURCE_CASE)
    projection = common.projected_structured_decisions(parent_rows, full_rows, SCALE)
    if (
        projection["candidate_score_rows"] != 93
        or projection["transition_count"] != 1
        or projection["effects"] != {"numeric::improved": 1}
    ):
        raise ValueError("3/8-delta prospective structured evidence changed")

    step0 = torch.load(checked(common.INPUTS["step0"]), map_location="cpu", weights_only=False)
    step4 = torch.load(checked(common.INPUTS["step4"]), map_location="cpu", weights_only=False)
    state = common.interpolate_states(step0["model_state"], step4["model_state"], SCALE)
    squared_full = math.fsum(
        float(torch.sum((step4["model_state"][name] - step0["model_state"][name]).double() ** 2))
        for name in state
    )
    squared_scaled = math.fsum(
        float(torch.sum((state[name] - step0["model_state"][name]).double() ** 2))
        for name in state
    )
    ratio = math.sqrt(squared_scaled / squared_full)
    if len(state) != 393 or not math.isclose(ratio, SCALE, rel_tol=2e-6, abs_tol=2e-8):
        raise RuntimeError("3/8-delta tensor roster or norm differs")

    output_config = json.loads(checked(common.INPUTS["output_config"]).read_text())
    OUTPUT.mkdir(parents=True)
    checkpoint = OUTPUT / "three_eighths_delta.pt"
    torch.save(
        {
            "format_version": 1,
            "scope": "Train-only 3/8-delta follow-up; requires blind output review",
            "source_config_sha256": step0["config_sha256"],
            "parent": step0["parent"],
            "arm": common.ARM,
            "source_optimizer_updates": 4,
            "source_sample_exposures": 128,
            "delta_scale": SCALE,
            "model_state": state,
        },
        checkpoint,
    )
    checkpoint_entry = {"path": str(checkpoint), "sha256": sha256(checkpoint)}
    identity = terminal.state_digest(state)
    diagnostic = {
        "status": "ACCUM32_HORIZON128_THREE_EIGHTHS_DELTA_DIAGNOSTIC_PASS",
        "scope": "Train-monitor only",
        "parent_scale": 0.0,
        "failed_scales": [0.5, 1.0],
        "registered_scale": SCALE,
        "candidate_count": 1,
        "selection_reason": "above the first projected correct numeric crossing and below the first projected non-gain short crossing",
        "half_delta_primary": half_case["primary"],
        "half_delta_vs_parent": half_case["vs_parent"],
        "half_delta_screen": half_case["screen"],
        "prospective_structured_projection": projection,
        "tensor_count": len(state),
        "delta_l2_ratio_vs_step4": ratio,
        "weight_identity": identity,
        "checkpoint": checkpoint_entry,
        "model_forwards": 0,
        "parameter_updates": 0,
        "development_forwards": 0,
        "test_forwards": 0,
        "automatic_promotion": False,
    }
    write_json_path_safe(OUTPUT / "diagnostic.json", diagnostic)
    proposal = {
        "status": "PROPOSED_THREE_EIGHTHS_DELTA_REQUIRES_BLIND_OUTPUT_REGISTRATION",
        "scope": "Train-only",
        "source_failed_half_delta": {key: {"path": str(value["path"]), "sha256": value["sha256"]} for key, value in HALF.items()},
        "delta_scale": SCALE,
        "cases": [
            output_config["cases"][0],
            {
                "name": CASE,
                "checkpoint": checkpoint_entry,
                "arm": common.ARM,
                "source_optimizer_updates": 4,
                "source_sample_exposures": 128,
                "delta_scale": SCALE,
                "aliases": ["three_eighths_delta_followup"],
                "weight_identity": identity,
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
    write_json_path_safe(OUTPUT / "output_proposal.json", proposal)
    artifacts = {
        "checkpoint": checkpoint_entry,
        "diagnostic": {"path": str(OUTPUT / "diagnostic.json"), "sha256": sha256(OUTPUT / "diagnostic.json")},
        "proposal": {"path": str(OUTPUT / "output_proposal.json"), "sha256": sha256(OUTPUT / "output_proposal.json")},
        "implementation": {
            str(SCRIPT): sha256(SCRIPT),
            str(TEST): sha256(TEST),
            str(common.SCRIPT): sha256(common.SCRIPT),
        },
        "full_delta_inputs": {
            key: {"path": str(value["path"]), "sha256": value["sha256"]}
            for key, value in common.INPUTS.items()
        },
        "half_delta_inputs": {
            key: {"path": str(value["path"]), "sha256": value["sha256"]}
            for key, value in HALF.items()
        },
    }
    write_json_path_safe(
        OUTPUT / "completion.json",
        {
            "status": "ACCUM32_HORIZON128_THREE_EIGHTHS_DELTA_MATERIALIZED",
            "delta_scale": SCALE,
            "weight_identity": identity,
            "artifacts": artifacts,
            "model_forwards": 0,
            "parameter_updates": 0,
            "development_forwards": 0,
            "test_forwards": 0,
        },
    )
    print(json.dumps({"status": "THREE_EIGHTHS_DELTA_MATERIALIZED", "checkpoint": checkpoint_entry, "weight_identity": identity, "delta_l2_ratio": ratio}))


if __name__ == "__main__":
    main()
