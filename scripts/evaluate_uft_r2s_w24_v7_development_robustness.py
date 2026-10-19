#!/usr/bin/env python3
"""Report-only visual robustness of the frozen W24 v7 model on Development."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.trainers.vision_language_trainer import answer_token_f1
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v4 as answer_v4
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v5 as answer_v5
from scripts import run_uft_r2s_w22r_composite_smoke as smoke
from scripts import train_uft_r2s_w22m_decoder_visual_residual as w22m
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts import train_uft_r2s_w24_semantic_progress_v4 as training_v4


EXPECTED_STATUS = "W24_V7_DEVELOPMENT_ROBUSTNESS_PREREGISTERED"
RESULT_STATUS = "W24_V7_DEVELOPMENT_ROBUSTNESS_COMPLETED"
CONDITIONS = ("matched", "question_only", "same_task_shuffled", "blank")
ENTITY_CATEGORIES = ("crop", "disease")


class PlannedInterruption(RuntimeError):
    """Signal an exact, protocol-authorized Development checkpoint stop."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-batches", type=int, default=0)
    return parser.parse_args()


def verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha256 = sha256_file(protocol_path)
    if protocol_sha256 != args.protocol_sha256:
        raise ValueError("W24 v7 robustness protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W24 v7 robustness")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["internal_validation"]
        or boundary.get("selection_use") != "report_only"
        or boundary.get("formal_or_test_forwards") != 0
        or boundary.get("parameter_updates") != 0
        or boundary.get("post_result_selection") is not False
    ):
        raise ValueError("W24 v7 robustness crossed its non-Test boundary")
    if args.max_batches < 0:
        raise ValueError("max-batches cannot be negative")

    output = v1.resolve_workspace_path(protocol["execution"]["output"])
    progress = v1.resolve_workspace_path(protocol["execution"]["progress"])
    if args.output.resolve() != output.resolve():
        raise ValueError("W24 v7 robustness output differs from protocol")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite robustness result: {output}")
    if progress.resolve() != output.parent / f"{output.stem}.progress.pt":
        raise ValueError("robustness progress path differs from its fixed filename")
    if args.resume != progress.exists():
        raise ValueError("resume flag and robustness progress state differ")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha256},
        "artifacts": {},
        "implementation": {},
        "output": str(output),
        "progress": str(progress),
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = verify(specification, name)
    for relative, expected in protocol["implementation_sha256"].items():
        path = v1.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"robustness implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    training_protocol = json.loads(
        Path(audit["artifacts"]["training_protocol"]["path"]).read_text()
    )
    if training_protocol.get("status") != answer_v5.EXPECTED_TRAINING_STATUS:
        raise ValueError("robustness has the wrong training protocol")
    v1.validate_non_test_boundary(training_protocol)
    training_result = json.loads(
        Path(audit["artifacts"]["training_result"]["path"]).read_text()
    )
    answer_v5.validate_training_result(
        training_result, audit["artifacts"]["checkpoint"]
    )
    smoke_result = json.loads(
        Path(audit["artifacts"]["source_smoke_result"]["path"]).read_text()
    )
    if (
        smoke_result.get("status") != "W22R_COMPOSITE_RUNNER_SMOKE_PASSED"
        or smoke_result.get("partition") != "internal_validation"
        or not all(smoke_result.get("checks", {}).values())
    ):
        raise ValueError("source robustness smoke is not frozen-passing")
    return protocol, audit, training_protocol


def selected_indices(payload: dict[str, Any], partition: str) -> list[int]:
    indices = list(payload["partitions"][partition])
    return sorted(
        indices,
        key=lambda index: (
            str(payload["records"][index]["dataset"]),
            str(payload["records"][index]["task"]),
            str(payload["records"][index]["sample_id"]),
        ),
    )


def same_dataset_task_donors(
    payload: dict[str, Any], indices: Sequence[int]
) -> dict[int, int]:
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index in indices:
        record = payload["records"][index]
        groups[(str(record["dataset"]), str(record["task"]))].append(index)
    donors: dict[int, int] = {}
    for key, group in sorted(groups.items()):
        ordered = sorted(
            group, key=lambda index: str(payload["records"][index]["sample_id"])
        )
        if len({str(payload["records"][index]["image_sha256"]) for index in ordered}) < 2:
            raise ValueError(f"wrong-image cell lacks two image identities: {key}")
        for position, index in enumerate(ordered):
            source_hash = str(payload["records"][index]["image_sha256"])
            donor = next(
                candidate
                for offset in range(1, len(ordered))
                for candidate in [ordered[(position + offset) % len(ordered)]]
                if str(payload["records"][candidate]["image_sha256"])
                != source_hash
            )
            donors[index] = donor
    if set(donors) != set(indices):
        raise RuntimeError("wrong-image donor map is incomplete")
    return donors


def sequence_sha256(
    payload: dict[str, Any], indices: Sequence[int], donors: dict[int, int]
) -> str:
    digest = hashlib.sha256()
    for index in indices:
        record = payload["records"][index]
        donor = payload["records"][donors[index]]
        digest.update(
            "\t".join(
                (
                    str(record["sample_id"]),
                    str(record["image_sha256"]),
                    str(donor["sample_id"]),
                    str(donor["image_sha256"]),
                )
            ).encode()
        )
        digest.update(b"\n")
    return digest.hexdigest()


def progress_identity(
    *, protocol_sha256: str, checkpoint_sha256: str, cache_sha256: str,
    selected_sequence_sha256: str, conditions: Sequence[str], sample_count: int,
    batch_size: int, max_new_tokens: int,
) -> dict[str, Any]:
    return {
        "protocol_sha256": protocol_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "cache_sha256": cache_sha256,
        "selected_sequence_sha256": selected_sequence_sha256,
        "conditions": list(conditions),
        "sample_count": int(sample_count),
        "batch_size": int(batch_size),
        "max_new_tokens": int(max_new_tokens),
    }


def empty_progress(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "format_version": 1,
        "identity": identity,
        "next_index": 0,
        "processed_batch_count": 0,
        "resume_count": 0,
        "rows": [],
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),
    }


def validate_progress(state: dict[str, Any], identity: dict[str, Any]) -> None:
    if state.get("format_version") != 1 or state.get("identity") != identity:
        raise ValueError("robustness progress identity differs")
    rows = state.get("rows")
    if not isinstance(rows, list) or int(state.get("next_index", -1)) != len(rows):
        raise ValueError("robustness progress is not an exact prefix")
    if not 0 <= len(rows) <= int(identity["sample_count"]):
        raise ValueError("robustness progress sample count is invalid")


def build_model(
    training_protocol: dict[str, Any], audit: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, list[torch.nn.Module], dict[str, Any]]:
    w22o_protocol = json.loads(
        v1.resolve_workspace_path(training_protocol["parents"]["w22o_protocol"]["path"])
        .read_text()
    )
    model, wrappers, model_audit = training_v4.build_semantic_composite_model(
        w22o_protocol,
        v1.resolve_workspace_path(training_protocol["parents"]["w22r_checkpoint"]["path"]),
        device,
    )
    if len(wrappers) != 12:
        raise RuntimeError("robustness evaluator expected twelve residual wrappers")
    checkpoint_audit = tri.load_frozen_checkpoint(
        model,
        label="structured_v5",
        checkpoint_path=Path(audit["artifacts"]["checkpoint"]["path"]),
        checkpoint_sha256=audit["artifacts"]["checkpoint"]["sha256"],
        training_protocol_sha256=audit["artifacts"]["training_protocol"]["sha256"],
        training_protocol=training_protocol,
    )
    semantic_audit = answer_v4.enable_frozen_full_semantics(model)
    return model, wrappers, {
        "model": model_audit,
        "checkpoint": checkpoint_audit,
        "semantic_inference": semantic_audit,
    }


def parameter_versions(model: torch.nn.Module) -> dict[str, int]:
    return {name: int(parameter._version) for name, parameter in model.named_parameters()}


def forward_condition(
    model: torch.nn.Module,
    wrappers: list[torch.nn.Module],
    batch: Any,
    *,
    condition: str,
    device: torch.device,
    max_new_tokens: int,
) -> tuple[list[float], list[str]]:
    batch = batch.to(device)
    with ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        if condition == "question_only":
            stack.enter_context(model.without_visual_prefix())
            stack.enter_context(w22m.without_adapter_visual_condition(wrappers))
        stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
        output = model(batch)
        predictions = model.generate(batch, max_new_tokens=max_new_tokens)
    losses = [
        float(value) for value in output["per_sample_language_loss"].detach().float().cpu()
    ]
    return losses, [str(value) for value in predictions]


def normalized_text(value: str) -> str:
    return " ".join(str(value).casefold().split())


def normalized_entity_text(value: str) -> str:
    return " ".join(re.findall(r"\w+", str(value).casefold(), flags=re.UNICODE))


def extract_entities(value: str, terms: Sequence[str]) -> set[str]:
    normalized = f" {normalized_entity_text(value)} "
    return {
        str(term)
        for term in terms
        if normalized_entity_text(str(term))
        and f" {normalized_entity_text(str(term))} " in normalized
    }


def prediction_metrics(rows: Sequence[dict[str, Any]], condition: str) -> dict[str, float]:
    predictions = [str(row[f"{condition}_prediction"]) for row in rows]
    references = [str(row["reference"]) for row in rows]
    return {
        "sample_count": len(rows),
        "mean_language_loss": float(
            np.mean([float(row[f"{condition}_loss"]) for row in rows])
        ),
        "exact_match": float(
            np.mean(
                [
                    normalized_text(prediction) == normalized_text(reference)
                    for prediction, reference in zip(predictions, references)
                ]
            )
        ),
        "token_f1": float(
            np.mean(
                [
                    answer_token_f1(prediction, reference)
                    for prediction, reference in zip(predictions, references)
                ]
            )
        ),
        "rouge_l": float(
            np.mean(
                [
                    smoke.rouge_l(prediction, reference)
                    for prediction, reference in zip(predictions, references)
                ]
            )
        ),
        "non_empty_rate": float(
            np.mean([bool(normalized_text(prediction)) for prediction in predictions])
        ),
    }


def entity_consistency(
    rows: Sequence[dict[str, Any]], condition: str, vocabulary: ConceptVocabulary
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for category in ENTITY_CATEGORIES:
        terms = vocabulary.categories[category]
        pairs = [
            (
                extract_entities(str(row["matched_prediction"]), terms),
                extract_entities(str(row[f"{condition}_prediction"]), terms),
            )
            for row in rows
        ]
        matched_nonempty = [(matched, observed) for matched, observed in pairs if matched]
        report[category] = {
            "exact_set_consistency": float(
                np.mean([matched == observed for matched, observed in pairs])
            ),
            "mean_jaccard": float(
                np.mean(
                    [
                        len(matched & observed) / len(matched | observed)
                        if matched | observed
                        else 1.0
                        for matched, observed in pairs
                    ]
                )
            ),
            "matched_nonempty_support": len(matched_nonempty),
            "matched_entity_retention": float(
                np.mean(
                    [
                        len(matched & observed) / len(matched)
                        for matched, observed in matched_nonempty
                    ]
                )
            )
            if matched_nonempty
            else 0.0,
        }
    return report


def paired_interval(
    values: Sequence[float], *, seed: int, repeats: int
) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or repeats <= 0:
        raise ValueError("paired interval requires samples and positive repeats")
    generator = np.random.default_rng(seed)
    bootstraps = np.asarray(
        [generator.choice(array, size=len(array), replace=True).mean() for _ in range(repeats)]
    )
    lower, upper = np.quantile(bootstraps, [0.025, 0.975])
    return {
        "mean": float(array.mean()),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "repeats": int(repeats),
    }


def intervention_diagnostics(
    rows: Sequence[dict[str, Any]], condition: str, *, seed: int, repeats: int
) -> dict[str, Any]:
    differences = [
        float(row[f"{condition}_loss"]) - float(row["matched_loss"])
        for row in rows
    ]
    return {
        "loss_increase": paired_interval(differences, seed=seed, repeats=repeats),
        "worse_fraction": float(np.mean([value > 0.0 for value in differences])),
        "generation_change_rate": float(
            np.mean(
                [
                    normalized_text(str(row[f"{condition}_prediction"]))
                    != normalized_text(str(row["matched_prediction"]))
                    for row in rows
                ]
            )
        ),
    }


def grouped_diagnostics(
    rows: Sequence[dict[str, Any]], condition: str, *, seed: int, repeats: int
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["task"])].append(row)
    return {
        task: {
            "sample_count": len(selected),
            **intervention_diagnostics(
                selected, condition, seed=seed + position, repeats=repeats
            ),
        }
        for position, (task, selected) in enumerate(sorted(grouped.items()))
    }


def evaluate(
    *, protocol: dict[str, Any], audit: dict[str, Any], training_protocol: dict[str, Any],
    payload: dict[str, Any], indices: list[int], donors: dict[int, int],
    vocabulary: ConceptVocabulary, identity: dict[str, Any], device: torch.device,
    resume: bool, max_batches: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    progress_path = Path(audit["progress"])
    seed = int(protocol["execution"]["seed"])
    if resume:
        state = torch.load(progress_path, map_location="cpu", weights_only=False)
        validate_progress(state, identity)
        state["resume_count"] = int(state["resume_count"]) + 1
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    else:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        state = empty_progress(identity)

    model, wrappers, model_audit = build_model(training_protocol, audit, device)
    versions_before = parameter_versions(model)
    batch_size = int(protocol["execution"]["batch_size"])
    max_new_tokens = int(protocol["execution"]["max_new_tokens"])
    checkpoint_interval = int(protocol["execution"]["checkpoint_interval_batches"])
    start_index = int(state["next_index"])
    run_batch_count = 0
    for start in range(start_index, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        batches = {
            condition: smoke.intervention_batch(
                payload,
                batch_indices,
                donors,
                vocabulary,
                condition,
                batch_size,
            )[0]
            for condition in CONDITIONS
        }
        prompts = list(batches["matched"].questions)
        if any(list(batch.questions) != prompts for batch in batches.values()):
            raise RuntimeError("robustness prompt changed across interventions")
        outputs = {
            condition: forward_condition(
                model,
                wrappers,
                batches[condition],
                condition=condition,
                device=device,
                max_new_tokens=max_new_tokens,
            )
            for condition in CONDITIONS
        }
        for offset, index in enumerate(batch_indices):
            record = payload["records"][index]
            donor = payload["records"][donors[index]]
            row: dict[str, Any] = {
                "sample_id": str(record["sample_id"]),
                "dataset": str(record["dataset"]),
                "task": str(record["task"]),
                "reference": str(record["answer"]),
                "prompt": prompts[offset],
                "matched_image_sha256": str(record["image_sha256"]),
                "wrong_image_sample_id": str(donor["sample_id"]),
                "wrong_image_sha256": str(donor["image_sha256"]),
            }
            for condition in CONDITIONS:
                losses, predictions = outputs[condition]
                row[f"{condition}_loss"] = float(losses[offset])
                row[f"{condition}_prediction"] = str(predictions[offset])
            state["rows"].append(row)
        state["next_index"] = len(state["rows"])
        state["processed_batch_count"] = int(state["processed_batch_count"]) + 1
        state["torch_rng_state"] = torch.get_rng_state()
        state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        run_batch_count += 1
        checkpoint_due = (
            int(state["processed_batch_count"]) % checkpoint_interval == 0
            or int(state["next_index"]) == len(indices)
            or max_batches > 0 and run_batch_count >= max_batches
        )
        if checkpoint_due:
            atomic_torch_save(progress_path, state)
            print(
                "W24-v7-robustness "
                f"samples={state['next_index']}/{len(indices)} "
                f"batches={state['processed_batch_count']}",
                flush=True,
            )
        if max_batches > 0 and run_batch_count >= max_batches:
            if int(state["next_index"]) < len(indices):
                raise PlannedInterruption(
                    f"planned stop after {state['processed_batch_count']} batches"
                )
            break

    validate_progress(state, identity)
    if int(state["next_index"]) != len(indices):
        raise RuntimeError("robustness evaluation did not reach every sample")
    versions_after = parameter_versions(model)
    gradient_count = sum(
        parameter.grad is not None for parameter in model.parameters()
    )
    return list(state["rows"]), model_audit, {
        "path": str(progress_path.resolve()),
        "sha256": sha256_file(progress_path),
        "processed_batch_count": int(state["processed_batch_count"]),
        "resume_count": int(state["resume_count"]),
        "parameter_versions_unchanged": versions_before == versions_after,
        "parameter_gradient_count": int(gradient_count),
    }


def main() -> None:
    args = parse_args()
    protocol, audit, training_protocol = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    payload = load_private_mmap_cache(Path(audit["artifacts"]["cache"]["path"]))
    partition = str(protocol["execution"]["partition"])
    indices = selected_indices(payload, partition)
    donors = same_dataset_task_donors(payload, indices)
    expected = protocol["evaluation"]
    cell_count = len(
        {
            (
                str(payload["records"][index]["dataset"]),
                str(payload["records"][index]["task"]),
            )
            for index in indices
        }
    )
    if len(indices) != int(expected["sample_count"]) or cell_count != int(
        expected["dataset_task_cell_count"]
    ):
        raise ValueError("robustness Development identity set changed")
    if any(
        payload["records"][index]["image_sha256"]
        == payload["records"][donors[index]]["image_sha256"]
        for index in indices
    ):
        raise ValueError("robustness wrong-image donor retained matched content")

    vocabulary = ConceptVocabulary.load(
        Path(audit["artifacts"]["concept_vocabulary"]["path"])
    )
    identity = progress_identity(
        protocol_sha256=audit["protocol"]["sha256"],
        checkpoint_sha256=audit["artifacts"]["checkpoint"]["sha256"],
        cache_sha256=audit["artifacts"]["cache"]["sha256"],
        selected_sequence_sha256=sequence_sha256(payload, indices, donors),
        conditions=CONDITIONS,
        sample_count=len(indices),
        batch_size=int(protocol["execution"]["batch_size"]),
        max_new_tokens=int(protocol["execution"]["max_new_tokens"]),
    )
    Path(audit["output"]).parent.mkdir(parents=True, exist_ok=True)
    try:
        rows, model_audit, progress_audit = evaluate(
            protocol=protocol,
            audit=audit,
            training_protocol=training_protocol,
            payload=payload,
            indices=indices,
            donors=donors,
            vocabulary=vocabulary,
            identity=identity,
            device=torch.device("cuda"),
            resume=args.resume,
            max_batches=int(args.max_batches),
        )
    except PlannedInterruption as error:
        print(json.dumps({"status": "checkpointed", "reason": str(error)}), flush=True)
        return

    repeats = int(protocol["evaluation"]["bootstrap_repeats"])
    bootstrap_seed = int(protocol["evaluation"]["bootstrap_seed"])
    metrics = {
        condition: prediction_metrics(rows, condition) for condition in CONDITIONS
    }
    diagnostics = {
        condition: {
            **intervention_diagnostics(
                rows,
                condition,
                seed=bootstrap_seed + position,
                repeats=repeats,
            ),
            "entity_consistency": entity_consistency(rows, condition, vocabulary),
            "per_task": grouped_diagnostics(
                rows,
                condition,
                seed=bootstrap_seed + 100 * (position + 1),
                repeats=repeats,
            ),
        }
        for position, condition in enumerate(CONDITIONS[1:])
    }
    finite = all(
        np.isfinite(float(row[f"{condition}_loss"]))
        for row in rows
        for condition in CONDITIONS
    )
    checks = {
        "all_losses_finite": finite,
        "sample_count": len(rows) == int(expected["sample_count"]),
        "all_prompts_include_frozen_instruction": all("\n" in row["prompt"] for row in rows),
        "wrong_image_content_differs": all(
            row["matched_image_sha256"] != row["wrong_image_sha256"] for row in rows
        ),
        "four_condition_predictions_retained": all(
            all(f"{condition}_prediction" in row for condition in CONDITIONS)
            for row in rows
        ),
        "parameter_versions_unchanged": progress_audit[
            "parameter_versions_unchanged"
        ],
        "parameter_gradients_created": progress_audit["parameter_gradient_count"] == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"W24 v7 robustness checks failed: {checks}")
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS,
        "partition": partition,
        "sample_count": len(rows),
        "dataset_task_cell_count": cell_count,
        "protocol": audit["protocol"],
        "audit": audit,
        "model_audit": model_audit,
        "progress_audit": progress_audit,
        "identity": identity,
        "conditions": list(CONDITIONS),
        "metrics": metrics,
        "causal_diagnostics": diagnostics,
        "checks": checks,
        "predictions": rows,
        "policy_audit": {
            "partition": "internal_validation",
            "selection_use": "report_only",
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "post_result_selection": False,
            "raw_predictions_retained": True,
        },
    }
    atomic_write_json(Path(audit["output"]), result)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "predictions"},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
