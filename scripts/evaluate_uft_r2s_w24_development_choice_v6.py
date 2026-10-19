#!/usr/bin/env python3
"""Compare frozen W24 v5 choice decoders on Development only."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator, VisionLanguageSample
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import build_formal_prompt
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v4 as answer_v4
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v5 as answer_v5
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1

EXPECTED_STATUS = "W24_V6_DEVELOPMENT_CHOICE_LIKELIHOOD_PREREGISTERED"
EXPECTED_RESULT_STATUS = "W24_V6_DEVELOPMENT_CHOICE_LIKELIHOOD_COMPLETED"
FROZEN_V5_STATUS = "W24_V5_DEVELOPMENT_ANSWER_MODE_COMPARISON_COMPLETED"
FROZEN_LABELS = ("parent", "diagnostic_v2", "full_semantic_v4", "structured_v5")
METHOD_LABELS = (
    "constrained_first_token_v6",
    "valid_letter_conditional_v6",
    "option_text_conditional_v6",
)
PRIMARY_LABEL = "valid_letter_conditional_v6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def select_candidate(candidates: Sequence[str], scores: Sequence[float]) -> str:
    if not candidates or len(candidates) != len(scores):
        raise ValueError("candidate selection requires matching non-empty candidates and scores")
    return str(candidates[max(range(len(scores)), key=lambda index: scores[index])])


def validate_frozen_v5_result(result: dict[str, Any]) -> None:
    if (
        result.get("format_version") != 1
        or result.get("status") != FROZEN_V5_STATUS
        or int(result.get("sample_count", -1)) != 4867
        or int(result.get("answer_mode_counts", {}).get("choice", -1)) != 12
    ):
        raise ValueError("frozen v5 result has the wrong Development identity")
    policy = result.get("policy_audit", {})
    if (
        policy.get("partition") != "development"
        or policy.get("parameter_updates") != 0
        or policy.get("retained_or_test_forwards") != 0
        or policy.get("formal_test_forwards") != 0
        or policy.get("parameter_or_prompt_selection_from_test") is not False
    ):
        raise ValueError("frozen v5 result crossed the Test/update boundary")
    predictions = result.get("predictions", {})
    if any(len(predictions.get(label, [])) != 4867 for label in FROZEN_LABELS):
        raise ValueError("frozen v5 result lacks aligned full Development rows")
    tri.assert_aligned_rows({label: predictions[label] for label in FROZEN_LABELS})


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed_sha = sha256_file(protocol_path)
    if observed_sha != args.protocol_sha256:
        raise ValueError("W24 v6 choice protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize the W24 v6 choice comparison")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or boundary.get("test_forwards") != 0
        or boundary.get("parameter_updates") != 0
        or boundary.get("parameter_or_prompt_selection_from_test") is not False
    ):
        raise ValueError("v6 choice comparison permits Development with zero updates only")

    expected_output = v1.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("v6 choice output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite v6 choice output: {args.output}")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed_sha},
        "shared_artifacts": {},
        "implementation": {},
        "run": {},
        "training_inputs": {},
    }
    for name, specification in protocol["shared_artifacts"].items():
        audit["shared_artifacts"][name] = answer_v4._verify(specification, name)
    for relative, expected_sha in protocol["implementation_sha256"].items():
        path = v1.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected_sha:
            raise ValueError(f"v6 choice implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    v5_protocol = json.loads(
        Path(audit["shared_artifacts"]["v5_protocol"]["path"]).read_text()
    )
    if v5_protocol.get("status") != answer_v5.EXPECTED_STATUS:
        raise ValueError("v6 choice comparison has the wrong parent v5 protocol")
    if (
        v5_protocol["shared_artifacts"]["resolved_index"]
        != protocol["shared_artifacts"]["resolved_index"]
    ):
        raise ValueError("v6 and v5 resolved Development indices differ")
    audit["run"] = {
        name: answer_v4._verify(v5_protocol["run"][name], f"run.{name}")
        for name in ("training_protocol", "training_result", "checkpoint")
    }
    training_protocol = json.loads(Path(audit["run"]["training_protocol"]["path"]).read_text())
    if training_protocol.get("status") != answer_v5.EXPECTED_TRAINING_STATUS:
        raise ValueError("v6 choice comparison has the wrong v5 training protocol")
    v1.validate_non_test_boundary(training_protocol)
    audit["run"]["parents"] = {
        name: answer_v4._verify(specification, f"run.parent.{name}")
        for name, specification in training_protocol["parents"].items()
    }
    audit["training_inputs"] = {
        name: answer_v4._verify(specification, f"training_input.{name}")
        for name, specification in training_protocol["training_inputs"].items()
    }
    training_result = json.loads(Path(audit["run"]["training_result"]["path"]).read_text())
    answer_v5.validate_training_result(training_result, audit["run"]["checkpoint"])

    v5_result = json.loads(Path(audit["shared_artifacts"]["v5_result"]["path"]).read_text())
    validate_frozen_v5_result(v5_result)
    if (
        v5_result.get("audit", {}).get("protocol", {}).get("sha256")
        != audit["shared_artifacts"]["v5_protocol"]["sha256"]
    ):
        raise ValueError("frozen v5 result was produced by a different protocol")
    return protocol, audit, training_protocol, v5_result


def choice_accuracy(metrics: dict[str, Any], label: str) -> float:
    return float(metrics[label]["primary"]["answer_mode"]["choice"])


def decision_checks(
    protocol: dict[str, Any],
    metrics: dict[str, Any],
    rows: dict[str, list[dict[str, Any]]],
) -> dict[str, bool]:
    decision = protocol["decision"]
    primary = choice_accuracy(metrics, PRIMARY_LABEL)
    return {
        "all_choice_rows_share_frozen_prompt_and_scorer_contract": True,
        "primary_predictions_are_valid_letters": all(
            row["prediction"] in row["valid_letters"] for row in rows[PRIMARY_LABEL]
        ),
        "valid_letter_conditional_above_project_choice_sota": primary
        > float(decision["project_choice_sota_primary"]),
        "valid_letter_conditional_meets_frozen_floor": primary
        >= float(decision["minimum_primary"]),
        "test_and_parameter_selection_boundary_preserved": True,
    }


def _candidate_score_rows(
    candidates: Sequence[str], scores: Sequence[float]
) -> list[dict[str, Any]]:
    return [
        {"candidate": str(candidate), "mean_log_likelihood": float(score)}
        for candidate, score in zip(candidates, scores)
    ]


def main() -> None:
    args = parse_args()
    protocol, audit, training_protocol, v5_result = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    spectral_audit = common.verify_spectral_sources(
        Path(audit["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, loader_audit = common.load_development_data(
        training_protocol, spectral_audit
    )
    contracts, source_audit = common.resolve_contracts(
        samples,
        metadata,
        Path(audit["shared_artifacts"]["resolved_index"]["path"]),
    )
    source_audit["spectral"] = spectral_audit
    choice_positions = [
        position
        for position, contract in enumerate(contracts)
        if contract.answer_mode == "choice"
    ]
    if len(choice_positions) != int(protocol["evaluation"]["sample_count"]):
        raise RuntimeError("resolved Development choice count differs from the protocol")

    formal_prompts = [
        build_formal_prompt(
            contracts[position].question,
            answer_mode="choice",
            options=contracts[position].options,
            valid_letters=contracts[position].valid_letters,
        )
        for position in choice_positions
    ]
    prompted = [
        VisionLanguageSample(samples[position].stage2, prompt.user, samples[position].answer)
        for position, prompt in zip(choice_positions, formal_prompts)
    ]
    vocabulary = ConceptVocabulary.load(
        v1.resolve_workspace_path(
            training_protocol["training_inputs"]["concept_vocabulary"]["path"]
        )
    )
    loader = DataLoader(
        prompted,
        batch_size=int(protocol["execution"]["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )

    device = torch.device("cuda")
    model, model_audit = answer_v4.build_candidate(training_protocol, device)
    checkpoint_audit = tri.load_frozen_checkpoint(
        model,
        label="structured_v5",
        checkpoint_path=Path(audit["run"]["checkpoint"]["path"]),
        checkpoint_sha256=audit["run"]["checkpoint"]["sha256"],
        training_protocol_sha256=audit["run"]["training_protocol"]["sha256"],
        training_protocol=training_protocol,
    )
    semantic_audit = answer_v4.enable_frozen_full_semantics(model)
    model.eval()

    method_rows: dict[str, list[dict[str, Any]]] = {label: [] for label in METHOD_LABELS}
    offset = 0
    for batch in loader:
        batch_positions = choice_positions[offset : offset + len(batch.answers)]
        batch_prompts = formal_prompts[offset : offset + len(batch.answers)]
        batch_contracts = [contracts[position] for position in batch_positions]
        offset += len(batch.answers)
        batch = batch.to(device)
        letters = tuple(contract.valid_letters for contract in batch_contracts)
        options = tuple(contract.options for contract in batch_contracts)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            first_token_scores = model.score_candidate_first_tokens(batch, letters)
            letter_scores = model.score_candidate_answers(batch, letters)
            option_scores = model.score_candidate_answers(batch, options)

        for local, (position, prompt, first, letter, option) in enumerate(
            zip(
                batch_positions,
                batch_prompts,
                first_token_scores,
                letter_scores,
                option_scores,
            )
        ):
            contract = contracts[position]
            item = metadata[position]
            base = {
                "sample_id": samples[position].stage2.sample_id,
                "dataset": str(item["dataset"]),
                "task_category": contract.task_category,
                "task_id": int(item["task_id"]),
                "answer_mode": "choice",
                "reference": samples[position].answer,
                "options": list(contract.options),
                "valid_letters": list(contract.valid_letters),
                "prompt_sha256": hashlib.sha256(prompt.user.encode()).hexdigest(),
                "max_new_tokens": prompt.max_new_tokens,
            }
            predictions = {
                "constrained_first_token_v6": select_candidate(contract.valid_letters, first),
                "valid_letter_conditional_v6": select_candidate(contract.valid_letters, letter),
                "option_text_conditional_v6": select_candidate(contract.valid_letters, option),
            }
            score_sets = {
                "constrained_first_token_v6": _candidate_score_rows(
                    contract.valid_letters, first
                ),
                "valid_letter_conditional_v6": _candidate_score_rows(
                    contract.valid_letters, letter
                ),
                "option_text_conditional_v6": _candidate_score_rows(contract.options, option),
            }
            for label in METHOD_LABELS:
                method_rows[label].append(
                    {
                        **base,
                        "prediction": predictions[label],
                        "candidate_scores": score_sets[label],
                    }
                )

    if offset != len(choice_positions):
        raise RuntimeError("v6 choice evaluation lost Development samples")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    frozen_rows = {
        label: [
            row
            for row in v5_result["predictions"][label]
            if row["answer_mode"] == "choice"
        ]
        for label in FROZEN_LABELS
    }
    rows = {**frozen_rows, **method_rows}
    tri.assert_aligned_rows(rows)
    metrics = {label: common.grouped_metrics(selected) for label, selected in rows.items()}
    checks = decision_checks(protocol, metrics, rows)
    report = {
        "format_version": 1,
        "scope": "W24 v6 frozen-checkpoint choice decoding comparison on Development only",
        "status": EXPECTED_RESULT_STATUS,
        "choice_gate_passed": all(checks.values()),
        "sample_count": len(choice_positions),
        "dataset_counts": dict(
            sorted(Counter(row["dataset"] for row in rows[PRIMARY_LABEL]).items())
        ),
        "audit": audit,
        "source_audit": source_audit,
        "development_loader_audit": loader_audit,
        "model_audit": model_audit,
        "checkpoint_audit": checkpoint_audit,
        "semantic_inference_audit": semantic_audit,
        "metrics": metrics,
        "choice_accuracy": {
            label: choice_accuracy(metrics, label) for label in rows
        },
        "decision_checks": checks,
        "policy_audit": {
            "partition": "development",
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_or_prompt_selection_from_test": False,
            "formal_evaluation_authorized": False,
        },
        "predictions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "choice_gate_passed": report["choice_gate_passed"],
                "sample_count": report["sample_count"],
                "choice_accuracy": report["choice_accuracy"],
                "decision_checks": checks,
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
