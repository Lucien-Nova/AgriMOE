#!/usr/bin/env python3
"""Run the one-time W18-D independent confirmation for frozen W17 and D3."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.plant_expert import PLANT_EXPERT_TASKS
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.role_gated_hierarchical_entity_probe import (
    RoleGatedConditionalDiseaseResidual,
)
from scripts.train_select_uft_r2s_hierarchical_w18bd import (
    ROLE_TO_ID,
    compare,
    score_logits,
)
from scripts.train_select_uft_r2s_local_entity_probes import (
    fused_logits,
    macro_recall,
    make_model,
    predict,
    top1,
)
from scripts.train_select_uft_r2s_plant_expansion import MODEL_SETTINGS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--w17-protocol", type=Path, required=True)
    parser.add_argument("--w17-result", type=Path, required=True)
    parser.add_argument("--w17-checkpoint", type=Path, required=True)
    parser.add_argument("--w18bd3-protocol", type=Path, required=True)
    parser.add_argument("--w18bd3-result", type=Path, required=True)
    parser.add_argument("--w18bd3-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    """Verify every immutable artifact before confirmation identities are consumed."""

    if args.output_dir.exists():
        raise FileExistsError(f"W18-D confirmation was already started: {args.output_dir}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W18-D confirmation protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "W18D_ONE_TIME_INDEPENDENT_CONFIRMATION":
        raise ValueError("protocol does not authorize W18-D confirmation")
    locked = {
        "cache": args.cache,
        "concept_vocabulary": args.concept_vocabulary,
        "w17_protocol": args.w17_protocol,
        "w17_result": args.w17_result,
        "w17_checkpoint": args.w17_checkpoint,
        "w18bd3_protocol": args.w18bd3_protocol,
        "w18bd3_result": args.w18bd3_result,
        "w18bd3_checkpoint": args.w18bd3_checkpoint,
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the frozen W18-D protocol")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"W18-D implementation changed after freeze: {relative}")
    return protocol


def verify_parent_artifacts(args: argparse.Namespace, protocol: dict[str, Any]) -> dict[str, Any]:
    """Require the exact frozen W17 control and passed D3 candidate."""

    w17_protocol = json.loads(args.w17_protocol.read_text())
    w17_result = json.loads(args.w17_result.read_text())
    w17_checkpoint = torch.load(args.w17_checkpoint, map_location="cpu", weights_only=False)
    if w17_result["status"] != "W17_TRAIN_SCREEN_FAILED":
        raise ValueError("W18-D control must preserve the W17 screen status")
    if w17_result["winner"] != "w170_replay_ce":
        raise ValueError("W18-D control is not the frozen W17 replay-CE winner")
    if w17_checkpoint["winner"] != "w170_replay_ce":
        raise ValueError("W17 checkpoint winner metadata differs")
    if w17_checkpoint["protocol_sha256"] != sha256_file(args.w17_protocol):
        raise ValueError("W17 checkpoint protocol identity differs")
    if w17_result["protocol_sha256"] != sha256_file(args.w17_protocol):
        raise ValueError("W17 result protocol identity differs")
    if w17_result["checkpoint"]["sha256"] != sha256_file(args.w17_checkpoint):
        raise ValueError("W17 result does not reference the frozen control checkpoint")

    d3_protocol = json.loads(args.w18bd3_protocol.read_text())
    d3_result = json.loads(args.w18bd3_result.read_text())
    d3_checkpoint = torch.load(args.w18bd3_checkpoint, map_location="cpu", weights_only=False)
    if d3_result["status"] != "W18BD3_TRAIN_SCREEN_PASSED":
        raise ValueError("W18-D requires the passed W18-B-D3 result")
    if d3_result["winner"] != protocol["candidate"]["name"]:
        raise ValueError("W18-D candidate differs from the D3 winner")
    if d3_checkpoint["candidate"] != protocol["candidate"]["name"]:
        raise ValueError("D3 checkpoint candidate metadata differs")
    if d3_checkpoint["protocol_sha256"] != sha256_file(args.w18bd3_protocol):
        raise ValueError("D3 checkpoint protocol identity differs")
    if d3_result["protocol_sha256"] != sha256_file(args.w18bd3_protocol):
        raise ValueError("D3 result protocol identity differs")
    if d3_result["checkpoint"]["sha256"] != sha256_file(args.w18bd3_checkpoint):
        raise ValueError("D3 result does not reference the frozen candidate checkpoint")
    if d3_checkpoint["best_epoch"] != protocol["candidate"]["best_epoch"]:
        raise ValueError("D3 checkpoint epoch differs from the confirmation protocol")
    if d3_checkpoint["frozen_parent"]["w17_checkpoint_sha256"] != sha256_file(
        args.w17_checkpoint
    ):
        raise ValueError("D3 checkpoint is not anchored to the frozen W17 control")
    return {
        "w17_protocol": w17_protocol,
        "w17_result": w17_result,
        "w17_checkpoint": w17_checkpoint,
        "d3_protocol": d3_protocol,
        "d3_result": d3_result,
        "d3_checkpoint": d3_checkpoint,
    }


def build_confirmation_partition(
    cache: dict[str, Any],
    vocabulary: ConceptVocabulary,
    protocol: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, Any]]:
    """Map frozen identity metadata to the unchanged W17/D3 tensor interface."""

    records = cache["records"]
    expected_count = int(protocol["data"]["expected_count"])
    expected_shape = tuple(protocol["data"]["expected_projected_shape"])
    projected = cache["projected_visual"]
    mask = cache["visual_mask"]
    if len(records) != expected_count or tuple(projected.shape) != expected_shape:
        raise ValueError("W18-D cache count or projected shape differs")
    if projected.dtype != torch.bfloat16 or not torch.isfinite(projected).all():
        raise ValueError("W18-D projected cache must be finite bfloat16")
    if mask.shape != projected.shape[:2] or not mask.all():
        raise ValueError("W18-D visual mask differs from the frozen RGB cache contract")
    if cache["policy"]["candidate_or_control_head_forwards"] != 0:
        raise ValueError("W18-D cache was already exposed to a confirmation head")

    crop_lookup = {term: index for index, term in enumerate(vocabulary.categories["crop"])}
    disease_lookup = {
        term: index for index, term in enumerate(vocabulary.categories["disease"])
    }
    try:
        crop_targets = torch.tensor(
            [crop_lookup[record["crop"]] for record in records], dtype=torch.long
        )
        disease_targets = torch.tensor(
            [disease_lookup[record["disease"]] for record in records], dtype=torch.long
        )
        disease_evidence = torch.tensor(
            [
                disease_lookup[record["disease_evidence"]]
                if record["disease_evidence"] is not None
                else -1
                for record in records
            ],
            dtype=torch.long,
        )
    except KeyError as error:
        raise ValueError(f"W18-D label is outside the frozen vocabulary: {error}") from error

    question_tasks = torch.tensor(
        [int(record["question_task_id"]) for record in records], dtype=torch.long
    )
    unified_tasks = torch.tensor([int(record["task_id"]) for record in records], dtype=torch.long)
    role_ids = torch.tensor(
        [ROLE_TO_ID[record["disease_role"]] for record in records], dtype=torch.long
    )
    if not ((question_tasks >= 0) & (question_tasks < len(PLANT_EXPERT_TASKS))).all():
        raise ValueError("W18-D question task ID is outside PlantExpertVQA")
    if (disease_evidence >= 0).ne(role_ids == ROLE_TO_ID["target"]).any():
        raise ValueError("W18-D target-role evidence contract differs")

    domains = {}
    domain_counts = Counter(record["domain"] for record in records)
    for domain in protocol["data"]["domains"]:
        domains[domain] = torch.tensor(
            [index for index, record in enumerate(records) if record["domain"] == domain],
            dtype=torch.long,
        )
    if dict(domain_counts) != protocol["data"]["expected_domain_counts"]:
        raise ValueError("W18-D domain counts differ from the confirmation protocol")
    image_hashes = [record["image_sha256"] for record in records]
    if len(set(image_hashes)) != len(image_hashes):
        raise ValueError("W18-D confirmation reuses image content")

    partition = {
        "projected_visual": projected,
        "visual_mask": mask,
        "crop_targets": crop_targets,
        "disease_targets": disease_targets,
        "task_ids": unified_tasks,
        "question_task_ids": question_tasks,
        "disease_role_ids": role_ids,
        "disease_evidence": disease_evidence,
        "sample_ids": tuple(f"w18d-confirm:{record['question_id']}" for record in records),
        "image_sha256": tuple(image_hashes),
        "count": len(records),
        "token_count": projected.shape[1],
        "token_dim": projected.shape[2],
    }
    audit = {
        "count": len(records),
        "shape": list(projected.shape),
        "dtype": str(projected.dtype),
        "domain_counts": dict(sorted(domain_counts.items())),
        "stratum_counts": dict(
            sorted(Counter(f"{r['domain']}:{r['stratum']}" for r in records).items())
        ),
        "unique_image_sha256": len(set(image_hashes)),
        "answer_text_loaded": False,
    }
    return partition, domains, audit


def build_frozen_models(
    parents: dict[str, Any],
    partition: dict[str, Any],
    vocabulary: ConceptVocabulary,
    protocol: dict[str, Any],
) -> tuple[torch.nn.Module, RoleGatedConditionalDiseaseResidual, tuple[tuple[int, int], ...]]:
    """Load strict checkpoint tensor sets on CPU before the one-time forward begins."""

    pairs = tuple(tuple(pair) for pair in parents["w17_checkpoint"]["pairs"])
    control = make_model(
        MODEL_SETTINGS,
        partition,
        vocabulary,
        len(pairs),
        parents["d3_protocol"],
        torch.device("cpu"),
    )
    control.load_state_dict(parents["w17_checkpoint"]["model_state"], strict=True)
    model_config = parents["d3_protocol"]["model"]
    candidate = RoleGatedConditionalDiseaseResidual(
        token_dim=int(partition["token_dim"]),
        crop_classes=len(vocabulary.categories["crop"]),
        disease_classes=len(vocabulary.categories["disease"]),
        question_task_classes=len(PLANT_EXPERT_TASKS),
        hidden_dim=int(model_config["hidden_dim"]),
        context_dim=int(model_config["question_context_dim"]),
        crop_adapter_rank=int(model_config["crop_adapter_rank"]),
        dropout=float(model_config["dropout"]),
        maximum_residual=float(model_config["maximum_residual"]),
    )
    candidate.load_state_dict(parents["d3_checkpoint"]["model_state"], strict=True)
    control.requires_grad_(False).eval()
    candidate.requires_grad_(False).eval()
    if any(not torch.isfinite(parameter).all() for parameter in control.parameters()):
        raise ValueError("W17 control checkpoint contains non-finite parameters")
    if any(not torch.isfinite(parameter).all() for parameter in candidate.parameters()):
        raise ValueError("D3 candidate checkpoint contains non-finite parameters")
    parameter_counts = {
        "control": sum(parameter.numel() for parameter in control.parameters()),
        "candidate": sum(parameter.numel() for parameter in candidate.parameters()),
    }
    expected_counts = {
        "control": int(protocol["control"]["parameter_count"]),
        "candidate": int(protocol["candidate"]["parameter_count"]),
    }
    if parameter_counts != expected_counts:
        raise ValueError(f"W18-D model parameter counts differ: {parameter_counts}")
    return control, candidate, pairs


def predict_candidate_once(
    candidate: RoleGatedConditionalDiseaseResidual,
    partition: dict[str, Any],
    base_crop_logits: torch.Tensor,
    base_disease_logits: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, bool]]:
    """Run exactly one D3 pass per identity and audit protected roles in that pass."""

    disease_outputs = []
    unsafe_identity = True
    all_indices = torch.arange(partition["count"])
    with torch.no_grad():
        for start in range(0, len(all_indices), batch_size):
            selected = all_indices[start : start + batch_size]
            role_ids = partition["disease_role_ids"][selected].to(device)
            base_disease = base_disease_logits[selected].to(device)
            output = candidate(
                partition["projected_visual"][selected].float().to(device),
                partition["visual_mask"][selected].to(device),
                partition["question_task_ids"][selected].to(device),
                role_ids,
                partition["disease_evidence"][selected].to(device),
                base_disease,
                base_crop_logits[selected].to(device).softmax(dim=-1),
            )
            observed = output["disease_log_probs"]
            if torch.isnan(observed).any() or not torch.isfinite(observed).any(dim=-1).all():
                raise FloatingPointError("D3 confirmation emitted an invalid distribution")
            if not torch.isfinite(output["residual_logits"]).all():
                raise FloatingPointError("D3 confirmation emitted a non-finite residual")
            unsafe = (role_ids != candidate.ABSENT_ROLE) & (
                role_ids != candidate.TARGET_ROLE
            )
            if unsafe.any():
                unsafe_identity &= torch.equal(
                    observed[unsafe], base_disease[unsafe].log_softmax(dim=-1)
                )
                unsafe_identity &= bool(
                    torch.count_nonzero(output["residual_logits"][unsafe]) == 0
                )
            disease_outputs.append(observed.float().cpu())
    return torch.cat(disease_outputs), {
        "frozen_crop_exact_identity": True,
        "unsafe_role_exact_identity": bool(unsafe_identity),
    }


def score_strata(
    logits: torch.Tensor,
    partition: dict[str, Any],
    records: list[dict[str, Any]],
    domain: str,
) -> dict[str, Any]:
    """Report non-gating per-stratum disease metrics for transparent diagnosis."""

    results = {}
    for stratum in ("implicit_disease", "explicit_target", "comparison", "other_absent"):
        indices = torch.tensor(
            [
                index
                for index, record in enumerate(records)
                if record["domain"] == domain and record["stratum"] == stratum
            ],
            dtype=torch.long,
        )
        results[stratum] = {
            "count": len(indices),
            "disease_top1": top1(logits[indices], partition["disease_targets"][indices]),
            "disease_macro_recall": macro_recall(
                logits[indices], partition["disease_targets"][indices]
            ),
        }
    return results


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    parents = verify_parent_artifacts(args, protocol)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    if cache["protocol_sha256"] != protocol["parent"]["cache_protocol_sha256"]:
        raise ValueError("W18-D cache protocol identity differs")
    if cache["manifest_sha256"] != protocol["parent"]["identity_manifest_sha256"]:
        raise ValueError("W18-D cache manifest identity differs")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    partition, domains, data_audit = build_confirmation_partition(
        cache, vocabulary, protocol
    )
    control, candidate, pairs = build_frozen_models(
        parents, partition, vocabulary, protocol
    )
    device = torch.device("cuda")
    control = control.to(device)
    candidate = candidate.to(device)

    # This marker is written immediately before the first head forward. Any later failure
    # keeps the directory occupied, preventing accidental reuse of the one-time identities.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    marker = args.output_dir / "confirmation_consumption_started.json"
    atomic_write_json(
        marker,
        {
            "format_version": 1,
            "status": "W18D_CONFIRMATION_CONSUMPTION_STARTED",
            "protocol_sha256": args.protocol_sha256,
            "cache_sha256": sha256_file(args.cache),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "authorized_head_forwards_per_identity": {"w17_control": 1, "w18bd3_candidate": 1},
        },
    )

    all_indices = torch.arange(partition["count"])
    control_output = predict(
        control,
        partition,
        all_indices,
        int(protocol["evaluation"]["batch_size"]),
        device,
    )
    base_crop_logits, base_disease_logits = fused_logits(
        control_output, pairs, float(protocol["control"]["joint_inference_strength"])
    )
    candidate_disease_logits, identity_checks = predict_candidate_once(
        candidate,
        partition,
        base_crop_logits,
        base_disease_logits,
        int(protocol["evaluation"]["batch_size"]),
        device,
    )

    control_metrics = {}
    candidate_metrics = {}
    control_strata = {}
    candidate_strata = {}
    for domain, indices in domains.items():
        control_metrics[domain] = score_logits(
            base_crop_logits[indices], base_disease_logits[indices], partition, indices
        )
        candidate_metrics[domain] = score_logits(
            base_crop_logits[indices], candidate_disease_logits[indices], partition, indices
        )
        control_strata[domain] = score_strata(
            base_disease_logits, partition, cache["records"], domain
        )
        candidate_strata[domain] = score_strata(
            candidate_disease_logits, partition, cache["records"], domain
        )

    domain_a, domain_b = protocol["data"]["domains"]
    comparison = compare(
        {"old": control_metrics[domain_a], "new": control_metrics[domain_b]},
        {"old": candidate_metrics[domain_a], "new": candidate_metrics[domain_b]},
        protocol,
        smoke=False,
    )
    comparison["checks"].update(identity_checks)
    comparison["passed"] = all(comparison["checks"].values())
    status = (
        "W18D_INDEPENDENT_CONFIRMATION_PASSED"
        if comparison["passed"]
        else "W18D_INDEPENDENT_CONFIRMATION_FAILED"
    )
    result = {
        "format_version": 1,
        "scope": "UFT-R2-S W18-D one-time Train-only independent confirmation",
        "status": status,
        "protocol_sha256": args.protocol_sha256,
        "candidate": protocol["candidate"]["name"],
        "data_audit": data_audit,
        "control": control_metrics,
        "candidate_result": candidate_metrics,
        "non_gating_stratum_diagnostics": {
            "control": control_strata,
            "candidate": candidate_strata,
        },
        "comparison": comparison,
        "winner": protocol["candidate"]["name"] if comparison["passed"] else "w170_replay_ce",
        "policy": {
            "parameter_updates": 0,
            "optimizer_steps": 0,
            "head_forwards_per_identity": {"w17_control": 1, "w18bd3_candidate": 1},
            "answer_text_loaded": False,
            "calibration_forwards": 0,
            "previous_confirmation_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
            "confirmation_consumed": True,
            "multi_seed_authorized": bool(comparison["passed"]),
            "unified_moe_migration_authorized": bool(comparison["passed"]),
        },
        "artifacts": {
            "consumption_marker": {
                "path": str(marker.resolve()),
                "sha256": sha256_file(marker),
            }
        },
    }
    result_path = args.output_dir / "result.json"
    atomic_write_json(result_path, result)
    print(
        json.dumps(
            {
                "status": status,
                "comparison": comparison,
                "winner": result["winner"],
                "result": str(result_path.resolve()),
                "sha256": sha256_file(result_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
