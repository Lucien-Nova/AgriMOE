"""Versioned recovery runner for the interrupted equal-exposure output audit.

This runner reuses only complete, identity-checked raw cases from the failed v2 run.  A
partial case is deliberately recomputed from its beginning; no partial prediction prefix is
treated as a checkpoint.  The underlying v1 scorer and frozen-model guards remain unchanged.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from scripts import evaluate_w35_equal_exposure_outputs as v1
from scripts import evaluate_w35_equal_exposure_outputs_v2 as v2

ROOT = v1.ROOT
OLD_OUTPUT = ROOT / "outputs/w35_equal_exposure_monitor_outputs_20260908_v2"
NEW_OUTPUT = ROOT / "outputs/w35_equal_exposure_monitor_outputs_20260909_v5"
OLD_LOGDIR = ROOT / "logs/w35_equal_exposure_monitor_outputs_20260908_v2"
NEW_LOGDIR = ROOT / "logs/w35_equal_exposure_monitor_outputs_20260909_v5"
PATH_MAPPING = {
    # The source projection must match the original v1 registration; OLD_OUTPUT is only the
    # separate, audited raw-input cache used for reuse.
    "output": {
        "from": "outputs/w35_equal_exposure_monitor_outputs_20260908_v1",
        "to": str(NEW_OUTPUT.relative_to(ROOT)),
    },
    "logdir": {
        "from": "logs/w35_equal_exposure_monitor_outputs_20260908_v1",
        "to": str(NEW_LOGDIR.relative_to(ROOT)),
    },
    "gpu_lock": {
        "from": "logs/w35_equal_exposure_monitor_outputs_20260908_v1/run.lock",
        "to": str((NEW_LOGDIR / "run.lock").relative_to(ROOT)),
    },
}
COMPLETE_CASES = (
    "parent",
    "accumulation_4_exposure_0064",
    "accumulation_32_exposure_0064",
    "accumulation_4_exposure_0128",
    "accumulation_32_exposure_0128",
    "accumulation_4_exposure_0192",
)

# Project v2's strict registration validator onto this new, immutable output location.
v2.PATH_MAPPING = PATH_MAPPING
v2.IMPLEMENTATION = (Path(__file__).resolve(), ROOT / "tests/test_w35_equal_exposure_outputs_v3.py")


def _load_complete_rows(name: str, sample_ids: list[str]) -> list[dict]:
    if name not in COMPLETE_CASES:
        raise ValueError(f"Case is not registered for reuse: {name}")
    path = OLD_OUTPUT / "gpu" / f"{name}_raw.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != len(sample_ids) or [row.get("sample_id") for row in rows] != sample_ids:
        raise ValueError(f"Existing raw case is not a complete ordered identity match: {name}")
    if any("reference" in row or "answer" in row for row in rows):
        raise ValueError(f"Existing raw case crosses the reference-free boundary: {name}")
    return rows


def _recovery_predict_case(original_predict, reused_names):
    def predict_case(model, name, prepared, run, device, torch, visual, status, *, replay=None):
        if name not in reused_names:
            return original_predict(
                model, name, prepared, run, device, torch, visual, status, replay=replay
            )
        sample_ids = [plan["sample_id"] for plan in prepared["plans"]]
        rows = _load_complete_rows(name, sample_ids)
        for row in rows:
            v1.append_row(run / f"{name}_raw.jsonl", copy.deepcopy(row))
        return rows, {
            "sample_count": len(rows),
            "high_level_calls": {"generation_calls": 0, "candidate_score_calls": 0},
            "parameters_unchanged": True,
            "buffers_unchanged": True,
            "reused_complete_raw": True,
        }

    return predict_case


def run_gpu(reg, prepared, preflight, torch, np, w29, w35, visual, common):
    from scripts import evaluate_w35_lora_rollback as rollback

    original = rollback.predict_case
    rollback.predict_case = _recovery_predict_case(original, set(COMPLETE_CASES))
    try:
        v2.run_gpu(reg, prepared, preflight, torch, np, w29, w35, visual, common)
    finally:
        rollback.predict_case = original


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args(argv)
    reg = v2.load_registration(args.config, args.sha256, args.mode)
    v1.install_registered_bridge(v1.checked(reg.bound["frozen"]["runtime_snapshot"]))
    import torch

    from scripts import train_uft_r2s_w29_unified_batch1 as w29

    prepared, preflight = v2.prepare(reg, torch, w29)
    with v2.stage_lock(reg, create=args.mode == "cpu"):
        if args.mode == "cpu":
            v2.write_cpu(reg, prepared, preflight)
        else:
            import numpy as np

            from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
            from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
            from scripts import w35_visual_dependence as visual

            run_gpu(reg, prepared, preflight, torch, np, w29, w35, visual, common)


if __name__ == "__main__":
    main()
