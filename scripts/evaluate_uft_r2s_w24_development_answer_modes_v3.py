#!/usr/bin/env python3
"""Compare the W24 parent, v2 diagnostic, and v3 candidate on Development.

The runner has no Test input surface.  It reuses the frozen source resolver,
prompt builder, scorer, and Development loader from the v2 answer-mode runner,
while requiring independent checkpoint lineage for the auxiliary-zero v2
ablation and the context-safe v3 paper candidate.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import (
    ConceptVocabulary,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.evaluation import expert_load_statistics, group_expert_mutual_information
from agrimoe.evaluation.formal_vlm import build_formal_prompt
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts import train_uft_r2s_w24_progressive_unfreeze_v2 as v2

EXPECTED_STATUS = "W24_V3_DEVELOPMENT_ANSWER_MODE_TRI_COMPARISON_PREREGISTERED"
EXPECTED_RUNS = {
    "diagnostic_v2": {
        "role": "auxiliary_zero_diagnostic_ablation",
        "protocol_status": "W24_V2_IO_BOUNDED_PROGRESSIVE_UNFREEZE_PREREGISTERED",
        "result_status": "W24_V2_DEVELOPMENT_COMPLETED",
        "result_format": 2,
    },
    "context_safe_v3": {
        "role": "paper_candidate",
        "protocol_status": "W24_V3_CONTEXT_SAFE_MOE_AUXILIARY_PREREGISTERED",
        "result_status": "W24_V3_DEVELOPMENT_COMPLETED",
        "result_format": 3,
    },
}
ALIGNMENT_FIELDS = (
    "sample_id",
    "dataset",
    "task_category",
    "task_id",
    "answer_mode",
    "reference",
    "options",
    "valid_letters",
    "prompt_sha256",
    "max_new_tokens",
)
PROGRESS_LABELS = ("parent", "diagnostic_v2", "context_safe_v3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return {"path": str(path), "sha256": observed}


def _artifact_identities(specifications: dict[str, Any]) -> dict[str, str]:
    return {
        name: str(specification["sha256"])
        for name, specification in sorted(specifications.items())
    }


def _validate_result(
    label: str,
    expected: dict[str, Any],
    result: dict[str, Any],
) -> None:
    if (
        result.get("format_version") != expected["result_format"]
        or result.get("status") != expected["result_status"]
        or result.get("mode") != "development"
        or not result.get("checks")
        or not all(result["checks"].values())
    ):
        raise ValueError(f"{label} has not passed its frozen Development gates")
    policy = result.get("policy_audit", {})
    if (
        policy.get("formal_test_forwards") != 0
        or policy.get("retained_or_test_forwards") != 0
    ):
        raise ValueError(f"{label} crossed the registered Test boundary")

    reports = list(result.get("reports", []))
    router_reports = [
        report
        for report in reports
        if "router" in report.get("phase_audit", {}).get("roles", [])
    ]
    router_auxiliary = [
        float(report.get("mean_losses", {}).get("moe_loss", float("nan")))
        for report in router_reports
    ]
    if label == "diagnostic_v2":
        if not router_auxiliary or any(value != 0.0 for value in router_auxiliary):
            raise ValueError("diagnostic_v2 is not the registered auxiliary-zero ablation")
    else:
        auxiliary = result.get("moe_auxiliary_audit", {})
        if (
            auxiliary.get("finite") is not True
            or auxiliary.get("nonzero") is not True
            or result["checks"].get("router_phase_moe_auxiliary_finite") is not True
            or result["checks"].get("router_phase_moe_auxiliary_nonzero") is not True
        ):
            raise ValueError("context_safe_v3 lacks its non-zero auxiliary evidence")


def load_protocol(
    args: argparse.Namespace,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    protocol_path = args.protocol.resolve()
    observed_sha = sha256_file(protocol_path)
    if observed_sha != args.protocol_sha256:
        raise ValueError("W24 v3 answer-mode protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize the W24 v3 tri-comparison")

    boundary = protocol.get("data_boundary", {})
    if boundary.get("allowed_partitions") != ["development"]:
        raise ValueError("v3 answer-mode evaluation permits only Development")
    if boundary.get("test_forwards") != 0:
        raise ValueError("v3 answer-mode evaluation requires zero Test forwards")
    if boundary.get("parameter_updates") != 0:
        raise ValueError("v3 answer-mode evaluation requires zero parameter updates")
    if boundary.get("parameter_or_prompt_selection_from_test") is not False:
        raise ValueError("v3 answer-mode evaluation prohibits Test-based selection")

    expected_output = v1.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("v3 answer-mode output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite v3 answer-mode output: {args.output}")
    progress = protocol["execution"].get("progress", {})
    if set(progress) != set(PROGRESS_LABELS):
        raise ValueError("v3 answer-mode protocol must register three progress paths")
    progress_paths = {
        label: v1.resolve_workspace_path(path) for label, path in progress.items()
    }
    expected_progress_paths = {
        label: args.output.parent / f"{args.output.stem}.{label}.progress.pt"
        for label in PROGRESS_LABELS
    }
    if any(
        progress_paths[label].resolve() != expected_progress_paths[label].resolve()
        for label in PROGRESS_LABELS
    ):
        raise ValueError("v3 answer-mode progress path differs from its fixed filename")
    if int(protocol["execution"]["checkpoint_interval_batches"]) <= 0:
        raise ValueError("v3 answer-mode checkpoint interval must be positive")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed_sha},
        "shared_artifacts": {},
        "implementation": {},
        "runs": {},
        "progress_paths": {label: str(path) for label, path in progress_paths.items()},
    }
    for name, specification in protocol["shared_artifacts"].items():
        audit["shared_artifacts"][name] = _verify(specification, name)
    for relative, expected_sha in protocol["implementation_sha256"].items():
        path = v1.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected_sha:
            raise ValueError(f"v3 answer-mode implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    run_specs = protocol.get("runs", {})
    if set(run_specs) != set(EXPECTED_RUNS):
        raise ValueError("v3 answer-mode protocol must register exactly v2 and v3")
    training_protocols: dict[str, dict[str, Any]] = {}
    training_results: dict[str, dict[str, Any]] = {}
    for label, expected in EXPECTED_RUNS.items():
        specification = run_specs[label]
        if specification.get("role") != expected["role"]:
            raise ValueError(f"{label} has the wrong registered comparison role")
        run_audit = {
            name: _verify(specification[name], f"{label}.{name}")
            for name in ("training_protocol", "training_result", "checkpoint")
        }
        training_protocol = json.loads(
            Path(run_audit["training_protocol"]["path"]).read_text()
        )
        if training_protocol.get("status") != expected["protocol_status"]:
            raise ValueError(f"{label} has the wrong training protocol")
        v1.validate_non_test_boundary(training_protocol)
        run_audit["parents"] = {
            name: _verify(parent, f"{label}.parent.{name}")
            for name, parent in training_protocol["parents"].items()
        }
        run_audit["training_inputs"] = {
            name: _verify(training_input, f"{label}.training_input.{name}")
            for name, training_input in training_protocol["training_inputs"].items()
        }

        training_result = json.loads(Path(run_audit["training_result"]["path"]).read_text())
        _validate_result(label, expected, training_result)
        checkpoint = training_result.get("checkpoint", {})
        if (
            Path(checkpoint.get("path", "")).resolve()
            != Path(run_audit["checkpoint"]["path"]).resolve()
            or checkpoint.get("sha256") != run_audit["checkpoint"]["sha256"]
        ):
            raise ValueError(f"{label} result and registered checkpoint differ")
        audit["runs"][label] = run_audit
        training_protocols[label] = training_protocol
        training_results[label] = training_result

    v2_protocol = training_protocols["diagnostic_v2"]
    v3_protocol = training_protocols["context_safe_v3"]
    if (
        _artifact_identities(v2_protocol["parents"])
        != _artifact_identities(v3_protocol["parents"])
        or _artifact_identities(v2_protocol["training_inputs"])
        != _artifact_identities(v3_protocol["training_inputs"])
        or v2_protocol["training"] != v3_protocol["training"]
    ):
        raise ValueError("v2 and v3 do not share an identical frozen training contract")
    return protocol, audit, training_protocols, training_results


def expected_checkpoint_keys(
    model: torch.nn.Module, training_protocol: dict[str, Any]
) -> set[str]:
    schedule = v2.build_schedule(training_protocol, "development")
    roles, top_count = v2.cumulative_state_policy(schedule, len(schedule) - 1)
    base = model.language_model.get_base_model()
    decoder_count = len(base.model.layers)
    top_layers = set(range(decoder_count - top_count, decoder_count))
    return {
        name
        for name in model.state_dict()
        if v1.parameter_role(name, top_decoder_layers=top_layers) in roles
    }


def load_frozen_checkpoint(
    model: torch.nn.Module,
    *,
    label: str,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    training_protocol_sha256: str,
    training_protocol: dict[str, Any],
) -> dict[str, Any]:
    if sha256_file(checkpoint_path) != checkpoint_sha256:
        raise ValueError(f"{label} checkpoint changed before loading")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("format_version") != 2
        or checkpoint.get("protocol_sha256") != training_protocol_sha256
    ):
        raise ValueError(f"{label} checkpoint lineage mismatch")
    state = checkpoint.get("model_state", {})
    expected_keys = expected_checkpoint_keys(model, training_protocol)
    if set(state) != expected_keys:
        missing = sorted(expected_keys.difference(state))
        unexpected = sorted(set(state).difference(expected_keys))
        raise ValueError(
            f"{label} checkpoint tensor contract mismatch: "
            f"missing={missing[:3]}, unexpected={unexpected[:3]}"
        )
    model_state = model.state_dict()
    shape_mismatches = [
        name
        for name, value in state.items()
        if tuple(value.shape) != tuple(model_state[name].shape)
    ]
    if shape_mismatches:
        raise ValueError(f"{label} checkpoint tensor shape mismatch: {shape_mismatches[:3]}")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"{label} checkpoint contains unexpected tensors")
    audit = {
        "path": str(checkpoint_path.resolve()),
        "sha256": checkpoint_sha256,
        "format_version": int(checkpoint["format_version"]),
        "tensor_count": len(state),
        "parameter_count": sum(int(value.numel()) for value in state.values()),
        "tensor_names_sha256": hashlib.sha256("\n".join(sorted(state)).encode()).hexdigest(),
        "missing_frozen_parent_tensor_count": len(incompatible.missing_keys),
    }
    del checkpoint, state, model_state
    gc.collect()
    return audit


def assert_aligned_rows(named_rows: dict[str, list[dict[str, Any]]]) -> None:
    labels = list(named_rows)
    if not labels:
        raise ValueError("tri-comparison has no prediction rows")
    reference = named_rows[labels[0]]
    for label in labels[1:]:
        candidate = named_rows[label]
        if len(candidate) != len(reference):
            raise ValueError(f"{label} Development sample count differs")
        for position, (left, right) in enumerate(zip(reference, candidate)):
            if any(left.get(field) != right.get(field) for field in ALIGNMENT_FIELDS):
                raise ValueError(f"{label} prompt/scorer contract differs at row {position}")


def answer_evaluation_identity(
    *,
    protocol_sha256: str,
    label: str,
    model_sha256: str,
    samples: list[VisionLanguageSample],
    metadata: list[dict[str, Any]],
    contracts: list[common.AnswerContract],
    batch_size: int,
) -> dict[str, Any]:
    contract_rows = []
    for sample, item, contract in zip(samples, metadata, contracts):
        prompt = build_formal_prompt(
            contract.question,
            answer_mode=contract.answer_mode,
            options=contract.options,
            valid_letters=contract.valid_letters,
        )
        contract_rows.append(
            "\t".join(
                (
                    sample.stage2.sample_id,
                    str(item["dataset"]),
                    str(int(item["task_id"])),
                    contract.task_category,
                    contract.answer_mode,
                    hashlib.sha256(prompt.user.encode()).hexdigest(),
                    str(prompt.max_new_tokens),
                )
            )
        )
    return {
        "protocol_sha256": protocol_sha256,
        "label": label,
        "model_sha256": model_sha256,
        "partition": "development",
        "sample_count": len(samples),
        "contract_order_sha256": hashlib.sha256(
            "\n".join(contract_rows).encode()
        ).hexdigest(),
        "batch_size": batch_size,
    }


def empty_answer_evaluation_state(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "format_version": 1,
        "identity": identity,
        "next_sequence_index": 0,
        "processed_batch_count": 0,
        "resume_count": 0,
        "rows": {},
        "per_sample_loads": [],
        "task_ids": [],
        "modality_ids": [],
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),
    }


def validate_answer_evaluation_state(
    state: dict[str, Any], identity: dict[str, Any]
) -> None:
    if state.get("format_version") != 1 or state.get("identity") != identity:
        raise ValueError("answer-mode evaluation resume identity mismatch")
    next_index = int(state.get("next_sequence_index", -1))
    sample_count = int(identity["sample_count"])
    if not 0 <= next_index <= sample_count:
        raise ValueError("answer-mode evaluation next sequence index is invalid")
    if len(state.get("rows", {})) != next_index:
        raise ValueError("answer-mode evaluation prediction rows are misaligned")
    for name in ("per_sample_loads", "task_ids", "modality_ids"):
        observed = sum(int(value.shape[0]) for value in state.get(name, []))
        if observed != next_index:
            raise ValueError(f"answer-mode evaluation {name} is misaligned")


@torch.no_grad()
def resumable_evaluate(
    model: torch.nn.Module,
    samples: list[VisionLanguageSample],
    metadata: list[dict[str, Any]],
    contracts: list[common.AnswerContract],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    batch_size: int,
    *,
    progress_path: Path,
    identity: dict[str, Any],
    checkpoint_interval_batches: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    positions_by_mode: dict[str, list[int]] = defaultdict(list)
    for position, contract in enumerate(contracts):
        positions_by_mode[contract.answer_mode].append(position)
    segments = [(mode, positions) for mode, positions in sorted(positions_by_mode.items())]

    if progress_path.exists():
        state = torch.load(progress_path, map_location="cpu", weights_only=False)
        validate_answer_evaluation_state(state, identity)
        state["resume_count"] = int(state.get("resume_count", 0)) + 1
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    else:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        state = empty_answer_evaluation_state(identity)

    model.eval()
    segment_start = 0
    for mode, positions in segments:
        segment_end = segment_start + len(positions)
        next_index = int(state["next_sequence_index"])
        if next_index >= segment_end:
            segment_start = segment_end
            continue
        local_start = max(0, next_index - segment_start)
        selected_positions = positions[local_start:]
        formal_prompts = [
            build_formal_prompt(
                contracts[position].question,
                answer_mode=mode,
                options=contracts[position].options,
                valid_letters=contracts[position].valid_letters,
            )
            for position in selected_positions
        ]
        prompted = [
            VisionLanguageSample(samples[position].stage2, prompt.user, samples[position].answer)
            for position, prompt in zip(selected_positions, formal_prompts)
        ]
        loader = DataLoader(
            prompted,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=VisionLanguageCollator(vocabulary),
        )
        offset = 0
        max_new_tokens = formal_prompts[0].max_new_tokens
        for batch in loader:
            batch_positions = selected_positions[offset : offset + len(batch.answers)]
            batch_prompts = formal_prompts[offset : offset + len(batch.answers)]
            offset += len(batch.answers)
            batch = batch.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(batch)
            predictions = model.generate(batch, max_new_tokens=max_new_tokens)
            diagnostics = output.get("moe_diagnostics")
            if diagnostics is None or not diagnostics["layers"]:
                raise RuntimeError("answer-mode evaluation requires routing diagnostics")
            loads = torch.tensor(
                [layer["per_sample_load"] for layer in diagnostics["layers"]]
            ).mean(dim=0)
            state["per_sample_loads"].append(loads)
            state["task_ids"].append(
                batch.stage2.task_ids.masked_fill(~batch.stage2.task_mask, -1).cpu()
            )
            state["modality_ids"].append(v1.dominant_modality(batch))
            for local, (position, prediction, prompt) in enumerate(
                zip(batch_positions, predictions, batch_prompts)
            ):
                contract = contracts[position]
                item = metadata[position]
                state["rows"][str(position)] = {
                    "sample_id": samples[position].stage2.sample_id,
                    "dataset": str(item["dataset"]),
                    "task_category": contract.task_category,
                    "task_id": int(item["task_id"]),
                    "answer_mode": contract.answer_mode,
                    "prediction": prediction,
                    "reference": samples[position].answer,
                    "options": list(contract.options),
                    "valid_letters": list(contract.valid_letters),
                    "prompt_sha256": hashlib.sha256(prompt.user.encode()).hexdigest(),
                    "max_new_tokens": prompt.max_new_tokens,
                    "matched_language_loss": float(
                        output["per_sample_language_loss"][local].float().cpu()
                    ),
                }
            state["next_sequence_index"] = int(state["next_sequence_index"]) + len(
                batch.answers
            )
            state["processed_batch_count"] = int(state["processed_batch_count"]) + 1
            state["torch_rng_state"] = torch.get_rng_state()
            state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
            checkpoint_due = (
                int(state["processed_batch_count"]) % checkpoint_interval_batches == 0
                or int(state["next_sequence_index"]) == len(samples)
            )
            if checkpoint_due:
                atomic_torch_save(progress_path, state)
                print(
                    f"W24-answer-mode label={identity['label']} "
                    f"samples={state['next_sequence_index']}/{len(samples)} "
                    f"batches={state['processed_batch_count']}",
                    flush=True,
                )
        if offset != len(selected_positions):
            raise RuntimeError(f"answer-mode evaluation lost {mode} samples")
        segment_start = segment_end

    validate_answer_evaluation_state(state, identity)
    if int(state["next_sequence_index"]) != len(samples):
        raise RuntimeError("answer-mode evaluation did not reach every Development row")
    rows = [state["rows"][str(position)] for position in range(len(samples))]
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
    progress_audit = {
        "path": str(progress_path.resolve()),
        "sha256": sha256_file(progress_path),
        "sample_count": len(rows),
        "processed_batch_count": int(state["processed_batch_count"]),
        "resume_count": int(state["resume_count"]),
    }
    return rows, routing, progress_audit


def _mean_language_loss(rows: list[dict[str, Any]]) -> float:
    return float(np.mean([float(row["matched_language_loss"]) for row in rows]))


def _build_parent(
    training_protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    w22o_protocol = json.loads(
        v1.resolve_workspace_path(training_protocol["parents"]["w22o_protocol"]["path"])
        .read_text()
    )
    model, wrappers, model_audit = common.build_composite_model(
        w22o_protocol,
        v1.resolve_workspace_path(training_protocol["parents"]["w22r_checkpoint"]["path"]),
        device,
    )
    if len(wrappers) != 12:
        raise RuntimeError("W24 v3 answer-mode evaluator expected twelve residual wrappers")
    model.requires_grad_(False).eval()
    return model, model_audit


def main() -> None:
    args = parse_args()
    protocol, audit, training_protocols, training_results = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    training_protocol = training_protocols["context_safe_v3"]
    spectral_audit = common.verify_spectral_sources(
        Path(audit["runs"]["context_safe_v3"]["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, development_loader_audit = common.load_development_data(
        training_protocol, spectral_audit
    )
    resolved_index_path = Path(audit["shared_artifacts"]["resolved_index"]["path"])
    contracts, source_audit = common.resolve_contracts(
        samples, metadata, resolved_index_path
    )
    source_audit["spectral"] = spectral_audit
    vocabulary = ConceptVocabulary.load(
        v1.resolve_workspace_path(
            training_protocol["training_inputs"]["concept_vocabulary"]["path"]
        )
    )
    device = torch.device("cuda")
    batch_size = int(protocol["execution"]["batch_size"])
    checkpoint_interval = int(protocol["execution"]["checkpoint_interval_batches"])
    parent_identity_sha = hashlib.sha256(
        json.dumps(
            _artifact_identities(training_protocol["parents"]), sort_keys=True
        ).encode()
    ).hexdigest()

    model, parent_model_audit = _build_parent(training_protocol, device)
    parent_rows, parent_routing, parent_progress_audit = resumable_evaluate(
        model,
        samples,
        metadata,
        contracts,
        vocabulary,
        device,
        batch_size,
        progress_path=Path(audit["progress_paths"]["parent"]),
        identity=answer_evaluation_identity(
            protocol_sha256=audit["protocol"]["sha256"],
            label="parent",
            model_sha256=parent_identity_sha,
            samples=samples,
            metadata=metadata,
            contracts=contracts,
            batch_size=batch_size,
        ),
        checkpoint_interval_batches=checkpoint_interval,
        seed=seed,
    )
    v2_checkpoint_audit = load_frozen_checkpoint(
        model,
        label="diagnostic_v2",
        checkpoint_path=Path(audit["runs"]["diagnostic_v2"]["checkpoint"]["path"]),
        checkpoint_sha256=audit["runs"]["diagnostic_v2"]["checkpoint"]["sha256"],
        training_protocol_sha256=audit["runs"]["diagnostic_v2"]["training_protocol"][
            "sha256"
        ],
        training_protocol=training_protocols["diagnostic_v2"],
    )
    v2_rows, v2_routing, v2_progress_audit = resumable_evaluate(
        model,
        samples,
        metadata,
        contracts,
        vocabulary,
        device,
        batch_size,
        progress_path=Path(audit["progress_paths"]["diagnostic_v2"]),
        identity=answer_evaluation_identity(
            protocol_sha256=audit["protocol"]["sha256"],
            label="diagnostic_v2",
            model_sha256=audit["runs"]["diagnostic_v2"]["checkpoint"]["sha256"],
            samples=samples,
            metadata=metadata,
            contracts=contracts,
            batch_size=batch_size,
        ),
        checkpoint_interval_batches=checkpoint_interval,
        seed=seed,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    model, v3_parent_model_audit = _build_parent(training_protocol, device)
    if v3_parent_model_audit != parent_model_audit:
        raise RuntimeError("independently rebuilt parent changed before v3 loading")
    v3_checkpoint_audit = load_frozen_checkpoint(
        model,
        label="context_safe_v3",
        checkpoint_path=Path(audit["runs"]["context_safe_v3"]["checkpoint"]["path"]),
        checkpoint_sha256=audit["runs"]["context_safe_v3"]["checkpoint"]["sha256"],
        training_protocol_sha256=audit["runs"]["context_safe_v3"]["training_protocol"][
            "sha256"
        ],
        training_protocol=training_protocol,
    )
    v3_rows, v3_routing, v3_progress_audit = resumable_evaluate(
        model,
        samples,
        metadata,
        contracts,
        vocabulary,
        device,
        batch_size,
        progress_path=Path(audit["progress_paths"]["context_safe_v3"]),
        identity=answer_evaluation_identity(
            protocol_sha256=audit["protocol"]["sha256"],
            label="context_safe_v3",
            model_sha256=audit["runs"]["context_safe_v3"]["checkpoint"]["sha256"],
            samples=samples,
            metadata=metadata,
            contracts=contracts,
            batch_size=batch_size,
        ),
        checkpoint_interval_batches=checkpoint_interval,
        seed=seed,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    rows = {
        "parent": parent_rows,
        "diagnostic_v2": v2_rows,
        "context_safe_v3": v3_rows,
    }
    assert_aligned_rows(rows)
    metrics = {label: common.grouped_metrics(selected) for label, selected in rows.items()}
    repeats = int(protocol["decision"]["bootstrap_repeats"])
    bootstrap_seed = int(protocol["decision"]["bootstrap_seed"])
    comparisons = {
        "diagnostic_v2_vs_parent": common.paired_primary_comparison(
            metrics["diagnostic_v2"], metrics["parent"], repeats=repeats, seed=bootstrap_seed
        ),
        "context_safe_v3_vs_parent": common.paired_primary_comparison(
            metrics["context_safe_v3"], metrics["parent"], repeats=repeats, seed=bootstrap_seed
        ),
        "context_safe_v3_vs_diagnostic_v2": common.paired_primary_comparison(
            metrics["context_safe_v3"],
            metrics["diagnostic_v2"],
            repeats=repeats,
            seed=bootstrap_seed,
        ),
    }
    losses = {label: _mean_language_loss(selected) for label, selected in rows.items()}
    v3_parent = comparisons["context_safe_v3_vs_parent"]
    v3_v2 = comparisons["context_safe_v3_vs_diagnostic_v2"]
    decision = protocol["decision"]
    decision_checks = {
        "all_rows_share_frozen_prompt_and_scorer_contract": True,
        "context_safe_v3_primary_above_registered_parent_floor": (
            v3_parent["macro_dataset_task_difference"]
            >= float(decision["minimum_v3_macro_dataset_task_difference_vs_parent"])
        ),
        "context_safe_v3_bootstrap_above_registered_parent_floor": (
            v3_parent["paired_macro_dataset_task_bootstrap"]["ci95_lower"]
            >= float(decision["minimum_v3_bootstrap_ci95_lower_vs_parent"])
        ),
        "context_safe_v3_language_loss_within_registered_parent_ceiling": (
            losses["context_safe_v3"] - losses["parent"]
            <= float(decision["maximum_v3_mean_loss_difference_vs_parent"])
        ),
        "context_safe_v3_primary_not_below_diagnostic_v2": (
            not bool(decision["require_v3_not_below_v2"])
            or v3_v2["macro_dataset_task_difference"] >= 0.0
        ),
        "context_safe_v3_nonempty": all(
            str(row["prediction"]).strip() for row in v3_rows
        ),
    }
    report = {
        "format_version": 2,
        "scope": "W24 parent/v2/v3 source-resolved Development answer-mode tri-comparison",
        "status": "W24_V3_DEVELOPMENT_ANSWER_MODE_TRI_COMPARISON_COMPLETED",
        "answer_mode_gate_passed": all(decision_checks.values()),
        "sample_count": len(v3_rows),
        "answer_mode_counts": dict(
            sorted(Counter(row["answer_mode"] for row in v3_rows).items())
        ),
        "dataset_counts": dict(sorted(Counter(row["dataset"] for row in v3_rows).items())),
        "audit": audit,
        "source_audit": source_audit,
        "development_loader_audit": development_loader_audit,
        "model_audit": parent_model_audit,
        "checkpoint_audit": {
            "diagnostic_v2": v2_checkpoint_audit,
            "context_safe_v3": v3_checkpoint_audit,
        },
        "evaluation_progress_audit": {
            "parent": parent_progress_audit,
            "diagnostic_v2": v2_progress_audit,
            "context_safe_v3": v3_progress_audit,
        },
        "training_result_sha256": {
            label: audit["runs"][label]["training_result"]["sha256"]
            for label in EXPECTED_RUNS
        },
        "metrics": metrics,
        "paired_comparisons": comparisons,
        "mean_matched_language_loss": {
            **losses,
            "context_safe_v3_minus_parent": losses["context_safe_v3"] - losses["parent"],
            "context_safe_v3_minus_diagnostic_v2": (
                losses["context_safe_v3"] - losses["diagnostic_v2"]
            ),
        },
        "routing": {
            "parent": parent_routing,
            "diagnostic_v2": v2_routing,
            "context_safe_v3": v3_routing,
        },
        "decision_checks": decision_checks,
        "policy_audit": {
            "partition": "development",
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_or_prompt_selection_from_test": False,
            "training_formal_test_forwards": {
                label: result["policy_audit"]["formal_test_forwards"]
                for label, result in training_results.items()
            },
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
                "answer_mode_gate_passed": report["answer_mode_gate_passed"],
                "sample_count": report["sample_count"],
                "primary": {
                    label: values["primary"] for label, values in metrics.items()
                },
                "paired_comparisons": comparisons,
                "mean_matched_language_loss": report["mean_matched_language_loss"],
                "routing": report["routing"],
                "decision_checks": decision_checks,
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
