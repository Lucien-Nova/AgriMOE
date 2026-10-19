#!/usr/bin/env python3
"""Resumably finalize a completed W24 training progress file on Development.

The original v2/v3 training runner checkpoints optimizer progress but performs
its final Development generation as one uncheckpointed pass.  This recovery
runner accepts only a SHA-locked, fully completed training progress artifact,
performs no parameter updates, and atomically checkpoints Development outputs.
It has no Test or retained-evaluation input surface.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator, VisionLanguageSample
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts import train_uft_r2s_w24_progressive_unfreeze_v2 as v2
from scripts import train_uft_r2s_w24_progressive_unfreeze_v3 as v3

EXPECTED_STATUS = "W24_DEVELOPMENT_RESUMABLE_FINALIZATION_PREREGISTERED"
TRAINING_STATUS = {
    2: "W24_V2_IO_BOUNDED_PROGRESSIVE_UNFREEZE_PREREGISTERED",
    3: "W24_V3_CONTEXT_SAFE_MOE_AUXILIARY_PREREGISTERED",
}
FINAL_STATUS = {
    2: "W24_V2_DEVELOPMENT_COMPLETED",
    3: "W24_V3_DEVELOPMENT_COMPLETED",
}
FAILED_STATUS = {2: "W24_V2_GATES_FAILED", 3: "W24_V3_GATES_FAILED"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return {"path": str(path), "sha256": observed}


def load_finalization_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("W24 finalization protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize resumable W24 finalization")
    revision = int(protocol.get("training_revision", 0))
    if revision not in TRAINING_STATUS:
        raise ValueError("finalization protocol has an unsupported training revision")
    boundary = protocol.get("data_boundary", {})
    if boundary.get("allowed_partitions") != ["development"]:
        raise ValueError("W24 finalization permits only Development")
    if boundary.get("test_forwards") != 0:
        raise ValueError("W24 finalization requires zero Test forwards")
    if boundary.get("parameter_updates") != 0:
        raise ValueError("W24 finalization requires zero parameter updates")
    if boundary.get("parameter_or_prompt_selection_from_test") is not False:
        raise ValueError("W24 finalization prohibits Test-based selection")

    execution = protocol["execution"]
    expected_output_dir = v1.resolve_workspace_path(execution["output_dir"])
    if args.output_dir.resolve() != expected_output_dir:
        raise ValueError("finalization output directory differs from the registered path")
    registered_paths = {
        name: v1.resolve_workspace_path(execution[name])
        for name in ("evaluation_progress", "checkpoint", "result")
    }
    expected_paths = {
        "evaluation_progress": args.output_dir / "development_evaluation_progress.pt",
        "checkpoint": args.output_dir / "checkpoint_development_only.pt",
        "result": args.output_dir / "result.json",
    }
    if any(
        registered_paths[name].resolve() != expected.resolve()
        for name, expected in expected_paths.items()
    ):
        raise ValueError("finalization artifact path differs from its fixed filename")
    if registered_paths["result"].exists():
        raise FileExistsError(
            f"refusing to overwrite completed W24 result: {registered_paths['result']}"
        )

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha},
        "artifacts": {},
        "implementation": {},
        "execution_paths": {name: str(path) for name, path in registered_paths.items()},
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = _verify(specification, name)
    for relative, expected_sha in protocol["implementation_sha256"].items():
        path = v1.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected_sha:
            raise ValueError(f"W24 finalization implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    training_protocol_path = Path(audit["artifacts"]["training_protocol"]["path"])
    training_protocol_sha = audit["artifacts"]["training_protocol"]["sha256"]
    original_status = v1.EXPECTED_STATUS
    v1.EXPECTED_STATUS = TRAINING_STATUS[revision]
    try:
        training_protocol, training_audit = v1.load_protocol(
            SimpleNamespace(
                protocol=training_protocol_path,
                protocol_sha256=training_protocol_sha,
                mode="development",
                output_dir=args.output_dir,
                resume=Path(audit["artifacts"]["training_progress"]["path"]),
                stop_after_optimizer_steps=0,
            )
        )
    finally:
        v1.EXPECTED_STATUS = original_status
    if training_protocol.get("status") != TRAINING_STATUS[revision]:
        raise ValueError("finalizer received the wrong W24 training protocol")
    if (
        int(protocol["evaluation"]["batch_size"])
        != int(training_protocol["evaluation"]["batch_size"])
        or int(protocol["evaluation"]["max_new_tokens"])
        != int(training_protocol["evaluation"]["max_new_tokens"])
    ):
        raise ValueError("finalization changed the frozen Development evaluation budget")
    if int(protocol["evaluation"]["checkpoint_interval_batches"]) <= 0:
        raise ValueError("evaluation checkpoint interval must be positive")
    return protocol, audit, training_protocol, training_audit


def expected_checkpoint_keys(
    model: torch.nn.Module, schedule: list[dict[str, Any]]
) -> set[str]:
    roles, top_count = v2.cumulative_state_policy(schedule, len(schedule) - 1)
    base = model.language_model.get_base_model()
    decoder_count = len(base.model.layers)
    top_layers = set(range(decoder_count - top_count, decoder_count))
    return {
        name
        for name in model.state_dict()
        if v1.parameter_role(name, top_decoder_layers=top_layers) in roles
    }


def validate_training_progress(
    state: dict[str, Any],
    *,
    audit: dict[str, Any],
    model: torch.nn.Module,
    schedule: list[dict[str, Any]],
) -> None:
    v2.validate_resume_lineage(state, audit, "development", len(schedule))
    total_steps = sum(int(item["optimizer_steps"]) for item in schedule)
    reports = list(state.get("reports", []))
    if (
        int(state.get("next_schedule_index", -1)) != len(schedule)
        or int(state.get("next_batch_index", -1)) != 0
        or state.get("optimizer") is not None
        or state.get("scheduler") is not None
        or int(state.get("global_optimizer_step", -1)) != total_steps
        or len(reports) != len(schedule)
    ):
        raise ValueError("W24 training progress is not a completed phase-boundary artifact")
    if [int(report.get("optimizer_steps", -1)) for report in reports] != [
        int(item["optimizer_steps"]) for item in schedule
    ]:
        raise ValueError("W24 training progress reports an incomplete optimizer budget")
    expected_keys = expected_checkpoint_keys(model, schedule)
    observed_state = state.get("model_state", {})
    if set(observed_state) != expected_keys:
        raise ValueError("W24 training progress has an incomplete model-state contract")
    model_state = model.state_dict()
    mismatched = [
        name
        for name, value in observed_state.items()
        if tuple(value.shape) != tuple(model_state[name].shape)
    ]
    if mismatched:
        raise ValueError(f"W24 training progress tensor shape mismatch: {mismatched[:3]}")


def evaluation_identity(
    *,
    protocol_sha256: str,
    training_protocol_sha256: str,
    training_progress_sha256: str,
    samples: list[VisionLanguageSample],
    metadata: list[dict[str, Any]],
    batch_size: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    rows = [
        f"{sample.stage2.sample_id}\t{item['dataset']}\t{int(item['task_id'])}"
        for sample, item in zip(samples, metadata)
    ]
    return {
        "finalization_protocol_sha256": protocol_sha256,
        "training_protocol_sha256": training_protocol_sha256,
        "training_progress_sha256": training_progress_sha256,
        "partition": "development",
        "sample_count": len(samples),
        "sample_order_sha256": hashlib.sha256("\n".join(rows).encode()).hexdigest(),
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
    }


def empty_evaluation_state(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "format_version": 1,
        "identity": identity,
        "next_sample_index": 0,
        "processed_batch_count": 0,
        "resume_count": 0,
        "losses": [],
        "predictions": [],
        "references": [],
        "per_sample_loads": [],
        "task_ids": [],
        "modality_ids": [],
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),
    }


def validate_evaluation_state(
    state: dict[str, Any], identity: dict[str, Any]
) -> None:
    if state.get("format_version") != 1 or state.get("identity") != identity:
        raise ValueError("Development evaluation resume identity mismatch")
    next_index = int(state.get("next_sample_index", -1))
    sample_count = int(identity["sample_count"])
    if not 0 <= next_index <= sample_count:
        raise ValueError("Development evaluation next sample index is invalid")
    if not (
        len(state.get("losses", []))
        == len(state.get("predictions", []))
        == len(state.get("references", []))
        == next_index
    ):
        raise ValueError("Development evaluation scalar accumulators are misaligned")
    for name in ("per_sample_loads", "task_ids", "modality_ids"):
        values = list(state.get(name, []))
        observed = sum(int(value.shape[0]) for value in values)
        if observed != next_index:
            raise ValueError(f"Development evaluation {name} is misaligned")


@torch.no_grad()
def resumable_evaluate(
    model: torch.nn.Module,
    samples: list[VisionLanguageSample],
    metadata: list[dict[str, Any]],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    *,
    batch_size: int,
    max_new_tokens: int,
    checkpoint_interval_batches: int,
    progress_path: Path,
    identity: dict[str, Any],
    training_rng_state: torch.Tensor,
    training_cuda_rng_state: list[torch.Tensor],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if progress_path.exists():
        state = torch.load(progress_path, map_location="cpu", weights_only=False)
        validate_evaluation_state(state, identity)
        state["resume_count"] = int(state.get("resume_count", 0)) + 1
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    else:
        torch.set_rng_state(training_rng_state)
        torch.cuda.set_rng_state_all(training_cuda_rng_state)
        state = empty_evaluation_state(identity)

    model.eval()
    next_index = int(state["next_sample_index"])
    indices = list(range(next_index, len(samples)))
    loader = DataLoader(
        v1.PromptedDataset(samples, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    for local_batch_index, batch in enumerate(loader, start=1):
        batch = batch.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(batch)
        predictions = model.generate(batch, max_new_tokens=max_new_tokens)
        diagnostics = output.get("moe_diagnostics")
        if diagnostics is None or not diagnostics["layers"]:
            raise RuntimeError("W24 finalization requires routing diagnostics")
        loads = torch.tensor(
            [layer["per_sample_load"] for layer in diagnostics["layers"]]
        ).mean(dim=0)
        state["losses"].extend(output["per_sample_language_loss"].float().cpu().tolist())
        state["predictions"].extend(predictions)
        state["references"].extend(batch.answers)
        state["per_sample_loads"].append(loads)
        state["task_ids"].append(
            batch.stage2.task_ids.masked_fill(~batch.stage2.task_mask, -1).cpu()
        )
        state["modality_ids"].append(v1.dominant_modality(batch))
        state["next_sample_index"] = int(state["next_sample_index"]) + len(batch.answers)
        state["processed_batch_count"] = int(state["processed_batch_count"]) + 1
        state["torch_rng_state"] = torch.get_rng_state()
        state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        checkpoint_due = (
            local_batch_index % checkpoint_interval_batches == 0
            or int(state["next_sample_index"]) == len(samples)
        )
        if checkpoint_due:
            atomic_torch_save(progress_path, state)
            print(
                "W24-finalization "
                f"samples={state['next_sample_index']}/{len(samples)} "
                f"batches={state['processed_batch_count']}",
                flush=True,
            )

    validate_evaluation_state(state, identity)
    if int(state["next_sample_index"]) != len(samples):
        raise RuntimeError("Development finalization did not reach every sample")
    evaluation = aggregate_evaluation(state, samples, metadata)
    return evaluation, {
        "path": str(progress_path.resolve()),
        "sha256": sha256_file(progress_path),
        "processed_batch_count": int(state["processed_batch_count"]),
        "resume_count": int(state["resume_count"]),
        "next_sample_index": int(state["next_sample_index"]),
    }


def aggregate_evaluation(
    state: dict[str, Any],
    samples: list[VisionLanguageSample],
    metadata: list[dict[str, Any]],
) -> dict[str, Any]:
    predictions = list(state["predictions"])
    references = list(state["references"])
    losses = [float(value) for value in state["losses"]]
    per_sample_load = torch.cat(list(state["per_sample_loads"]))
    routing = v1.expert_load_statistics(per_sample_load.mean(dim=0))
    routing.update(
        {
            "task_expert_mutual_information": v1.group_expert_mutual_information(
                torch.cat(list(state["task_ids"])), per_sample_load
            ),
            "modality_expert_mutual_information": v1.group_expert_mutual_information(
                torch.cat(list(state["modality_ids"])), per_sample_load
            ),
        }
    )
    token_f1 = [v1.answer_token_f1(pred, ref) for pred, ref in zip(predictions, references)]
    exact = [
        v1.normalized_exact_match(pred, ref) for pred, ref in zip(predictions, references)
    ]
    buckets: dict[str, list[float]] = {}
    for item, value in zip(metadata, token_f1):
        key = f"{item['dataset']}::task_{int(item['task_id'])}"
        buckets.setdefault(key, []).append(value)
    bucket_f1 = {key: float(np.mean(values)) for key, values in sorted(buckets.items())}
    return {
        "sample_count": len(predictions),
        "mean_language_loss": float(np.mean(losses)),
        "token_f1": float(np.mean(token_f1)),
        "exact_match": float(np.mean(exact)),
        "nonempty_rate": float(np.mean([bool(text.strip()) for text in predictions])),
        "macro_dataset_task_token_f1": float(np.mean(list(bucket_f1.values()))),
        "dataset_task_token_f1": bucket_f1,
        "routing": routing,
        "predictions": [
            {
                "sample_id": samples[index].stage2.sample_id,
                "dataset": metadata[index]["dataset"],
                "task_id": metadata[index]["task_id"],
                "prediction": prediction,
                "reference": reference,
            }
            for index, (prediction, reference) in enumerate(zip(predictions, references))
        ],
    }


def result_checks(
    *,
    revision: int,
    protocol: dict[str, Any],
    reports: list[dict[str, Any]],
    train_coverage: dict[str, Any],
    development_coverage: dict[str, Any],
    evaluation: dict[str, Any],
    optimizer_steps: int,
    total_optimizer_steps: int,
) -> tuple[dict[str, bool], dict[str, Any] | None]:
    routing = evaluation["routing"]
    gates = protocol["evaluation"]["routing_gates"]
    expected_tasks = list(range(13))
    gradient_checks = {
        f"gradient_{role}": any(
            report["maximum_gradient_norms"].get(role, 0.0) > 0.0 for report in reports
        )
        for role in ("bridge", "residual", "lora", "expert_adapter", "router", "top_decoder")
    }
    checks = {
        "all_tasks_train": train_coverage["task_ids"] == expected_tasks,
        "all_tasks_development": development_coverage["task_ids"] == expected_tasks,
        "all_modalities_train": train_coverage["modality_ids"] == [0, 1, 2],
        "all_modalities_development": development_coverage["modality_ids"] == [0, 1, 2],
        "finite_training": bool(
            np.isfinite(
                [value for report in reports for value in report["mean_losses"].values()]
            ).all()
        ),
        "nonempty_generation": evaluation["nonempty_rate"] == 1.0,
        "minimum_expert_load": routing["minimum_load"] >= float(gates["minimum_load"]),
        "maximum_expert_load": routing["maximum_load"] <= float(gates["maximum_load"]),
        "load_cv": routing["load_cv"] <= float(gates["maximum_load_cv"]),
        "normalized_entropy": routing["normalized_entropy"]
        >= float(gates["minimum_normalized_entropy"]),
        "optimizer_budget_exact": optimizer_steps == total_optimizer_steps,
        "formal_test_forwards_zero": True,
        **gradient_checks,
    }
    auxiliary = None
    if revision == 3:
        auxiliary = v3.router_auxiliary_audit(reports)
        checks.update(
            {
                "router_phase_moe_auxiliary_finite": bool(auxiliary["finite"]),
                "router_phase_moe_auxiliary_nonzero": bool(auxiliary["nonzero"]),
            }
        )
    return checks, auxiliary


def write_or_validate_checkpoint(
    *,
    checkpoint_path: Path,
    training_progress_path: Path,
    training_progress_sha256: str,
    training_protocol_sha256: str,
    scope: str,
    reports: list[dict[str, Any]],
) -> dict[str, Any]:
    if sha256_file(training_progress_path) != training_progress_sha256:
        raise ValueError("training progress changed before checkpoint finalization")
    training_state = torch.load(training_progress_path, map_location="cpu", weights_only=False)
    expected_payload = {
        "format_version": 2,
        "scope": scope,
        "protocol_sha256": training_protocol_sha256,
        "model_state": training_state["model_state"],
        "reports": reports,
    }
    if checkpoint_path.exists():
        observed = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if (
            observed.get("format_version") != 2
            or observed.get("scope") != scope
            or observed.get("protocol_sha256") != training_protocol_sha256
            or observed.get("reports") != reports
            or set(observed.get("model_state", {})) != set(expected_payload["model_state"])
            or any(
                not torch.equal(observed["model_state"][name], value)
                for name, value in expected_payload["model_state"].items()
            )
        ):
            raise ValueError("existing Development checkpoint is not recoverable")
    else:
        atomic_torch_save(checkpoint_path, expected_payload)
    return {"path": str(checkpoint_path.resolve()), "sha256": sha256_file(checkpoint_path)}


def main() -> None:
    args = parse_args()
    finalization_protocol, finalization_audit, training_protocol, training_audit = (
        load_finalization_protocol(args)
    )
    revision = int(finalization_protocol["training_revision"])
    seed = int(training_protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    samples, metadata = v1.load_training_data(training_protocol, "development")
    train_coverage = v1.coverage(metadata["train"])
    development_coverage = v1.coverage(metadata["development"])
    device = torch.device("cuda")
    w22o_protocol = json.loads(
        v1.resolve_workspace_path(training_protocol["parents"]["w22o_protocol"]["path"])
        .read_text()
    )
    builder = v2.build_composite_model if revision == 2 else v3.build_context_safe_composite_model
    model, wrappers, model_audit = builder(
        w22o_protocol,
        v1.resolve_workspace_path(training_protocol["parents"]["w22r_checkpoint"]["path"]),
        device,
    )
    if len(wrappers) != 12:
        raise RuntimeError("W24 finalizer expected twelve W22R residual wrappers")
    schedule = v2.build_schedule(training_protocol, "development")
    training_progress_path = Path(
        finalization_audit["artifacts"]["training_progress"]["path"]
    )
    training_state = torch.load(training_progress_path, map_location="cpu", weights_only=False)
    validate_training_progress(
        training_state, audit=training_audit, model=model, schedule=schedule
    )
    incompatible = model.load_state_dict(training_state["model_state"], strict=False)
    if incompatible.unexpected_keys:
        raise ValueError("W24 training progress contains unexpected model tensors")
    reports = list(training_state["reports"])
    optimizer_steps = int(training_state["global_optimizer_step"])
    training_resume_count = int(training_state.get("resume_count", 0))
    training_rng_state = training_state["torch_rng_state"]
    training_cuda_rng_state = training_state["cuda_rng_state"]
    del training_state
    gc.collect()
    model.requires_grad_(False).eval()
    vocabulary = ConceptVocabulary.load(
        v1.resolve_workspace_path(
            training_protocol["training_inputs"]["concept_vocabulary"]["path"]
        )
    )
    batch_size = int(finalization_protocol["evaluation"]["batch_size"])
    max_new_tokens = int(finalization_protocol["evaluation"]["max_new_tokens"])
    identity = evaluation_identity(
        protocol_sha256=finalization_audit["protocol"]["sha256"],
        training_protocol_sha256=training_audit["protocol"]["sha256"],
        training_progress_sha256=finalization_audit["artifacts"]["training_progress"][
            "sha256"
        ],
        samples=samples["development"],
        metadata=metadata["development"],
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
    )
    evaluation, evaluation_progress_audit = resumable_evaluate(
        model,
        samples["development"],
        metadata["development"],
        vocabulary,
        device,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        checkpoint_interval_batches=int(
            finalization_protocol["evaluation"]["checkpoint_interval_batches"]
        ),
        progress_path=Path(finalization_audit["execution_paths"]["evaluation_progress"]),
        identity=identity,
        training_rng_state=training_rng_state,
        training_cuda_rng_state=training_cuda_rng_state,
    )
    total_optimizer_steps = sum(int(item["optimizer_steps"]) for item in schedule)
    checks, auxiliary = result_checks(
        revision=revision,
        protocol=training_protocol,
        reports=reports,
        train_coverage=train_coverage,
        development_coverage=development_coverage,
        evaluation=evaluation,
        optimizer_steps=optimizer_steps,
        total_optimizer_steps=total_optimizer_steps,
    )
    checkpoint = write_or_validate_checkpoint(
        checkpoint_path=Path(finalization_audit["execution_paths"]["checkpoint"]),
        training_progress_path=training_progress_path,
        training_progress_sha256=finalization_audit["artifacts"]["training_progress"][
            "sha256"
        ],
        training_protocol_sha256=training_audit["protocol"]["sha256"],
        scope=training_protocol["scope"],
        reports=reports,
    )
    passed = bool(checks) and all(checks.values())
    result = {
        "format_version": revision,
        "scope": training_protocol["scope"],
        "status": FINAL_STATUS[revision] if passed else FAILED_STATUS[revision],
        "mode": "development",
        "artifact_audit": training_audit,
        "finalization_audit": finalization_audit,
        "model_audit": model_audit,
        "train_coverage": train_coverage,
        "development_coverage": development_coverage,
        "schedule": schedule,
        "reports": reports,
        "optimizer_steps": optimizer_steps,
        "resume_count": training_resume_count,
        "evaluation": evaluation,
        "evaluation_progress": evaluation_progress_audit,
        "checkpoint": checkpoint,
        "checks": checks,
        "policy_audit": {
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_selection_from_test": False,
            "parameter_updates_during_finalization": 0,
        },
        "finalized_from_completed_progress": True,
    }
    if revision == 3:
        result.update(
            {
                "moe_auxiliary_audit": auxiliary,
                "runner_revision": 3,
            }
        )
    result_path = Path(finalization_audit["execution_paths"]["result"])
    atomic_write_json(result_path, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "checks": checks,
                "optimizer_steps": optimizer_steps,
                "sample_count": evaluation["sample_count"],
                "evaluation_progress": evaluation_progress_audit,
                "checkpoint": checkpoint,
                "policy_audit": result["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
