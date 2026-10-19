#!/usr/bin/env python3
"""Finalize completed EarthVQA v7 progress without additional model forwards."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation import expert_load_statistics, group_expert_mutual_information
from agrimoe.evaluation.formal_vlm import score_prediction_rows
from scripts import evaluate_uft_r2s_w24_full_semantic_formal as formal_v4
from scripts import evaluate_uft_r2s_w24_v7_formal as formal_v7
from scripts import train_uft_r2s_w24_progressive_unfreeze as workspace


EXPECTED_STATUS = "W24_V7_EARTHVQA_OFFLINE_FINALIZATION_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def verified_json(path: Path, expected_sha256: str, label: str) -> dict[str, Any]:
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return json.loads(path.read_text())


def scoring_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Bind scorer uniqueness to an EarthVQA question, not its shared image."""

    converted: list[dict[str, Any]] = []
    seen = set()
    for row in rows:
        image_sample_id = str(row["sample_id"])
        question_id = str(row["question_id"])
        scoring_id = f"{image_sample_id}::question::{question_id}"
        if scoring_id in seen:
            raise ValueError(f"duplicate EarthVQA question identity: {scoring_id}")
        seen.add(scoring_id)
        converted.append(
            {
                **row,
                "sample_id": scoring_id,
                "image_sample_id": image_sample_id,
                "question_id": question_id,
            }
        )
    return converted


def question_level_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return score_prediction_rows(scoring_rows(rows))


def mode_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        mode: question_level_metrics(selected)
        for mode, selected in sorted(
            (mode, [row for row in rows if row["answer_mode"] == mode])
            for mode in {str(row["answer_mode"]) for row in rows}
        )
    }


def load_retry(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    retry_path = args.protocol.resolve()
    retry = verified_json(retry_path, args.protocol_sha256, "offline retry protocol")
    retry["_audit"] = {"path": str(retry_path), "sha256": args.protocol_sha256}
    if retry.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize EarthVQA offline finalization")
    output = workspace.resolve_workspace_path(retry["execution"]["output"])
    if args.output.resolve() != output.resolve():
        raise ValueError("offline output differs from the registered path")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite EarthVQA result: {output}")
    policy = retry.get("policy", {})
    if policy != {
        "model_forwards": 0,
        "parameter_updates": 0,
        "predictions_changed": False,
        "sample_selection_changed": False,
        "metric_formula_changed": False,
        "formal_result_use": "report_only",
    }:
        raise ValueError("offline finalization policy changed")
    for relative, expected in retry["implementation_sha256"].items():
        path = workspace.CODE_ROOT / relative
        if sha256_file(path) != expected:
            raise ValueError(f"offline implementation changed: {relative}")
    failure_spec = retry["failure_record"]
    failure = verified_json(
        workspace.resolve_workspace_path(failure_spec["path"]),
        failure_spec["sha256"],
        "EarthVQA failure record",
    )
    base_spec = retry["base_formal_protocol"]
    base_path = workspace.resolve_workspace_path(base_spec["path"])
    base_args = argparse.Namespace(
        protocol=base_path,
        protocol_sha256=base_spec["sha256"],
        dataset="earthvqa_val",
        output=output,
    )
    base, audit, _, _ = formal_v7.load_protocol(base_args)
    return retry, failure, {"protocol": base, "audit": audit}


def build_report(
    retry: dict[str, Any], failure: dict[str, Any], base_state: dict[str, Any]
) -> dict[str, Any]:
    base = base_state["protocol"]
    audit = base_state["audit"]
    progress_spec = retry["completed_progress"]
    progress_path = workspace.resolve_workspace_path(progress_spec["path"])
    if sha256_file(progress_path) != progress_spec["sha256"]:
        raise ValueError("completed EarthVQA progress changed")
    state = torch.load(progress_path, map_location="cpu", weights_only=False)
    formal_v4.validate_progress(state, state["identity"])
    expected = int(base["manifest"]["sample_count"])
    if int(state["next_sequence_index"]) != expected or len(state["rows"]) != expected:
        raise ValueError("EarthVQA progress is not complete")
    identity = state["identity"]
    if (
        identity.get("protocol_sha256") != audit["protocol"]["sha256"]
        or identity.get("manifest_sha256") != base["manifest"]["sha256"]
        or identity.get("checkpoint_sha256")
        != audit["artifacts"]["checkpoint"]["sha256"]
    ):
        raise ValueError("completed EarthVQA progress identity changed")
    rows = [state["rows"][str(position)] for position in range(expected)]
    question_level = scoring_rows(rows)
    if len({row["sample_id"] for row in question_level}) != expected:
        raise ValueError("EarthVQA question-level identities are not unique")
    metrics = score_prediction_rows(question_level)
    per_sample_load = torch.cat(list(state["per_sample_loads"]))
    routing = expert_load_statistics(per_sample_load.mean(dim=0))
    routing.update(
        {
            "task_expert_mutual_information": group_expert_mutual_information(
                torch.cat(list(state["task_ids"])), per_sample_load
            ),
            "modality_expert_mutual_information": group_expert_mutual_information(
                torch.cat(list(state["modality_ids"])), per_sample_load
            ),
        }
    )
    marker = workspace.resolve_workspace_path(base["execution"]["consumption_marker"])
    decoder_counts = dict(sorted(Counter(row["decoder"] for row in rows).items()))
    candidate_forwards = sum(
        len(row["candidate_scores"] or [])
        for row in rows
        if row["decoder"] == "train_candidate_likelihood"
    )
    return {
        "format_version": 1,
        "scope": "W24 v7 frozen EarthVQA formal evaluation, zero-forward offline finalization",
        "status": formal_v7.RESULT_STATUS,
        "dataset_key": "earthvqa_val",
        "evaluation_role": base["dataset_role"],
        "dataset": rows[0]["dataset"],
        "split": rows[0]["split"],
        "sample_count": expected,
        "protocol": audit["protocol"],
        "manifest": base["manifest"],
        "audit": audit,
        "consumption_marker_audit": {
            "path": str(marker.resolve()),
            "sha256": sha256_file(marker),
        },
        "progress_audit": {
            "path": str(progress_path.resolve()),
            "sha256": progress_spec["sha256"],
            "processed_batch_count": int(state["processed_batch_count"]),
            "resume_count": int(state["resume_count"]),
            "sample_count": expected,
        },
        "offline_finalization_audit": {
            "retry_protocol": retry["_audit"],
            "failure_record": retry["failure_record"],
            "failed_runner_log_sha256": failure["failed_runner_log"]["sha256"],
            "model_forwards": 0,
            "parameter_updates": 0,
            "scoring_identity": "image sample_id plus globally unique question_id",
            "predictions_changed": False,
        },
        "metrics": {**metrics, "by_answer_mode": mode_metrics(rows)},
        "mean_matched_language_loss": float(
            np.mean([row["matched_language_loss"] for row in rows])
        ),
        "routing": routing,
        "answer_mode_counts": dict(
            sorted(Counter(row["answer_mode"] for row in rows).items())
        ),
        "decoder_counts": decoder_counts,
        "policy_audit": {
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "formal_teacher_forced_sample_forwards": expected,
            "formal_decoding_sample_forwards": expected,
            "candidate_likelihood_sequence_forwards": candidate_forwards,
            "offline_finalization_model_forwards": 0,
            "parameter_prompt_scorer_checkpoint_selection_from_result": False,
            "result_use": "report_only",
        },
        "predictions": rows,
    }


def main() -> None:
    args = parse_args()
    retry, failure, base_state = load_retry(args)
    report = build_report(retry, failure, base_state)
    atomic_write_json(args.output.resolve(), report)
    print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
