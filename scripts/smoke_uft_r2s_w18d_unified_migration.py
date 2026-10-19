#!/usr/bin/env python3
"""Smoke-test the frozen W18-D sidecar inside the unified AgriMoE model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.unified_role_gated_entity import (
    FrozenRoleGatedEntitySidecar,
    resolve_role_gated_questions,
)
from agrimoe.models.moe.entity_conditioned import attach_entity_conditioned_controller
from scripts.train_evaluate_uft_r2s_factor import load_u2_bridge
from scripts.train_uft_cached_seed import build_model


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_STATUS = "W18D_UNIFIED_MIGRATION_SMOKE_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def resolve_workspace_path(value: str) -> Path:
    """Resolve protocol paths against the immutable workspace root."""

    path = Path(value)
    return path if path.is_absolute() else WORKSPACE_ROOT / path


def verify_file(path: Path, expected_sha256: str, name: str) -> dict[str, Any]:
    """Fail before model loading if any preregistered input has changed."""

    if not path.is_file():
        raise FileNotFoundError(f"missing {name}: {path}")
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(
            f"{name} SHA-256 mismatch: expected={expected_sha256} observed={observed}"
        )
    return {"path": str(path.resolve()), "sha256": observed}


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize the W18-D migration smoke")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite smoke output: {args.output}")

    # Verify every ordinary file artifact and the four locked Qwen files.
    input_audit: dict[str, Any] = {}
    for name, specification in protocol["runtime_inputs"].items():
        if name == "qwen_model":
            continue
        input_audit[name] = verify_file(
            resolve_workspace_path(specification["path"]),
            specification["sha256"],
            name,
        )
    qwen = protocol["runtime_inputs"]["qwen_model"]
    qwen_root = resolve_workspace_path(qwen["path"])
    qwen_files = {
        "config.json": qwen["config_sha256"],
        "model.safetensors.index.json": qwen["index_sha256"],
        "model-00001-of-00002.safetensors": qwen["shard_sha256"][0],
        "model-00002-of-00002.safetensors": qwen["shard_sha256"][1],
    }
    input_audit["qwen_model"] = {
        filename: verify_file(qwen_root / filename, expected, f"Qwen {filename}")
        for filename, expected in qwen_files.items()
    }
    return protocol, {"protocol": protocol_audit, "runtime_inputs": input_audit}


def verify_implementation(protocol: dict[str, Any]) -> dict[str, Any]:
    """Verify all preregistered implementation files that existed at registration."""

    audit = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        if expected == "registered_before_implementation":
            audit[relative] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "registration": expected,
            }
        else:
            audit[relative] = verify_file(path, expected, relative)
    return audit


def load_unique_training_sample(
    protocol: dict[str, Any], cache_path: Path, confirmation_manifest: Path
) -> tuple[Any, Any, dict[str, Any]]:
    """Load one locked Train sample and prove it is not a W18-D confirmation identity."""

    payload = torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)
    sample_specification = protocol["sample"]
    group_name = sample_specification["dataset_group"]
    group = payload["groups"][group_name]
    matches = [
        sample
        for sample in group
        if sample.stage2.sample_id == sample_specification["sample_id"]
    ]
    if len(matches) != int(sample_specification["required_unique_cache_match"]):
        raise ValueError("locked smoke sample is absent or duplicated in the UFT Train cache")
    sample = matches[0]
    if sample.question != sample_specification["question"]:
        raise ValueError("locked smoke question differs from the protocol")

    confirmation = json.loads(confirmation_manifest.read_text())
    confirmation_question_ids = {
        str(record["question_id"]) for record in confirmation["records"]
    }
    overlap = int(sample_specification["question_id"] in confirmation_question_ids)
    if overlap != int(
        sample_specification["required_w18d_confirmation_identity_overlap"]
    ):
        raise ValueError("locked smoke sample overlaps W18-D independent confirmation")
    return payload, sample, {
        "cache_scope": payload["scope"],
        "dataset_group": group_name,
        "dataset_group_count": len(group),
        "sample_id": sample.stage2.sample_id,
        "question_id": sample_specification["question_id"],
        "question": sample.question,
        "pair_id": sample.stage2.pair_id,
        "confirmation_identity_overlap": overlap,
    }


def build_unified_model(
    protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, Any, dict[str, Any]]:
    """Rebuild Seed91 R6 and strictly overlay the bridge portion of U2."""

    inputs = protocol["runtime_inputs"]
    run_config = resolve_workspace_path(inputs["r6_run_config"]["path"])
    arguments = SimpleNamespace(
        seed=int(protocol["execution"]["seed"]),
        query_config=resolve_workspace_path(inputs["query_config"]["path"]),
        qwen_model=resolve_workspace_path(inputs["qwen_model"]["path"]),
        concept_vocabulary=resolve_workspace_path(inputs["concept_vocabulary"]["path"]),
        r5_model_config=resolve_workspace_path(inputs["r5_model_config"]["path"]),
        r6_run_dir=run_config.parent,
    )
    bridge, collator, initialization = build_model(arguments, device)
    u2_audit = load_u2_bridge(
        bridge, resolve_workspace_path(inputs["u2_checkpoint"]["path"])
    )
    if u2_audit["loaded_tensor_count"] != int(
        protocol["acceptance"]["u2_bridge_tensor_count"]
    ):
        raise ValueError("U2 bridge tensor count differs from the preregistration")
    bridge.requires_grad_(False).eval()
    return bridge, collator, {"initialization": initialization, "u2_load": u2_audit}


def build_sidecar(
    protocol: dict[str, Any], vocabulary: ConceptVocabulary, device: torch.device
) -> tuple[FrozenRoleGatedEntitySidecar, dict[str, Any]]:
    inputs = protocol["runtime_inputs"]
    sidecar = FrozenRoleGatedEntitySidecar.from_checkpoints(
        v0_checkpoint=resolve_workspace_path(inputs["v0_checkpoint"]["path"]),
        v0_sha256=inputs["v0_checkpoint"]["sha256"],
        w17_checkpoint=resolve_workspace_path(inputs["w17_checkpoint"]["path"]),
        w17_sha256=inputs["w17_checkpoint"]["sha256"],
        d3_checkpoint=resolve_workspace_path(inputs["d3_checkpoint"]["path"]),
        d3_sha256=inputs["d3_checkpoint"]["sha256"],
        vocabulary=vocabulary,
    ).to(device)
    sidecar.eval()
    total_parameters = sum(parameter.numel() for parameter in sidecar.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in sidecar.parameters() if parameter.requires_grad
    )
    return sidecar, {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "w17_pair_count": len(sidecar.pairs),
        "artifact_audit": sidecar.artifact_audit,
    }


def parameter_snapshot(
    modules: dict[str, torch.nn.Module],
) -> dict[str, tuple[int, int]]:
    """Track storage pointers and tensor versions without copying multi-billion parameters."""

    return {
        f"{module_name}.{parameter_name}": (parameter.data_ptr(), parameter._version)
        for module_name, module in modules.items()
        for parameter_name, parameter in module.named_parameters()
    }


def prediction_tensors(output: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {
        name: value
        for name, value in output["stage2_output"]["predictions"].items()
        if isinstance(value, torch.Tensor)
    }


def route_probabilities(controller: Any) -> list[torch.Tensor]:
    probabilities = []
    for layer in controller.layers:
        value = layer.router.last_probabilities
        if value is None:
            raise RuntimeError("Router probabilities were not captured by the labeled forward")
        probabilities.append(value.detach().float().cpu().clone())
    return probabilities


def summarize_route_changes(
    original: list[torch.Tensor], overridden: list[torch.Tensor]
) -> tuple[list[dict[str, Any]], float]:
    if len(original) != len(overridden):
        raise ValueError("original and overridden routes contain different MoE layer counts")
    records = []
    maximum = 0.0
    for position, (before, after) in enumerate(zip(original, overridden)):
        if before.shape != after.shape:
            raise ValueError("Router shape changed under a concept-only override")
        difference = (after - before).abs()
        layer_maximum = float(difference.max())
        maximum = max(maximum, layer_maximum)
        records.append(
            {
                "position": position,
                "shape": list(before.shape),
                "original_mean_probability": before.mean(dim=(0, 1)).tolist(),
                "overridden_mean_probability": after.mean(dim=(0, 1)).tolist(),
                "max_abs_change": layer_maximum,
            }
        )
    return records, maximum


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    artifact_audit["implementation"] = verify_implementation(protocol)
    inputs = protocol["runtime_inputs"]
    cache_payload, sample, sample_audit = load_unique_training_sample(
        protocol,
        resolve_workspace_path(inputs["uft_train_cache"]["path"]),
        resolve_workspace_path(inputs["w18d_confirmation_manifest"]["path"]),
    )

    device = torch.device("cuda")
    bridge, collator, model_audit = build_unified_model(protocol, device)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(inputs["concept_vocabulary"]["path"])
    )
    sidecar, sidecar_audit = build_sidecar(protocol, vocabulary, device)
    batch = collator([sample]).to(device)
    questions = resolve_role_gated_questions(
        batch.questions,
        (protocol["sample"]["question_category"],),
        vocabulary,
    )

    parent_controller = bridge.moe_controller
    parent_layer_ids = tuple(id(layer) for layer in parent_controller.layers)
    controller = attach_entity_conditioned_controller(bridge)
    attached_layer_ids = tuple(id(layer) for layer in controller.layers)
    modules = {"bridge": bridge, "sidecar": sidecar}
    before_parameters = parameter_snapshot(modules)

    with torch.no_grad():
        entity_prediction = sidecar(
            batch.stage2.visual_tokens,
            batch.stage2.visual_mask,
            batch.stage2.modality_ids,
            batch.stage2.token_type_ids,
            questions,
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            original_output = bridge(batch)
        original_routes = route_probabilities(controller)

        original_context = controller._context_from_batch(batch.stage2)
        with controller.predicted_entity_concepts(
            entity_prediction.concept_targets,
            entity_prediction.concept_mask,
        ):
            overridden_context = controller._context_from_batch(batch.stage2)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                overridden_output = bridge(batch)
        overridden_routes = route_probabilities(controller)
        restored_context = controller._context_from_batch(batch.stage2)

    after_parameters = parameter_snapshot(modules)
    original_predictions = prediction_tensors(original_output)
    overridden_predictions = prediction_tensors(overridden_output)
    tensor_names_identical = set(original_predictions) == set(overridden_predictions)
    bit_exact = tensor_names_identical and all(
        torch.equal(original_predictions[name], overridden_predictions[name])
        for name in original_predictions
    )
    route_records, route_maximum = summarize_route_changes(
        original_routes, overridden_routes
    )
    concept_maximum = float(
        (
            entity_prediction.concept_targets
            - batch.stage2.concept_targets.to(entity_prediction.concept_targets.dtype)
        )
        .abs()
        .max()
    )
    context_matches_sidecar = bool(
        torch.equal(
            overridden_context.concept_targets, entity_prediction.concept_targets
        )
        and torch.equal(overridden_context.concept_mask, entity_prediction.concept_mask)
        and not overridden_context.concept_targets.requires_grad
    )
    context_restored = bool(
        controller._entity_concept_override is None
        and torch.equal(restored_context.concept_targets, original_context.concept_targets)
        and torch.equal(restored_context.concept_mask, original_context.concept_mask)
        and all(layer.context is None for layer in controller.layers)
    )
    gradients_created = sum(
        parameter.grad is not None
        for module in modules.values()
        for parameter in module.parameters()
    )
    role_name = next(
        name
        for name, role_id in {"absent": 0, "target": 1, "comparison": 2, "ambiguous": 3}.items()
        if role_id == int(questions.disease_role_ids[0])
    )
    acceptance = protocol["acceptance"]
    checks = {
        "all_runtime_hashes_match": True,
        "sample_identity_is_train_only_and_unique": sample_audit[
            "confirmation_identity_overlap"
        ]
        == 0,
        "w18d_confirmation_identity_forwards": 0
        == int(acceptance["w18d_confirmation_identity_forwards"]),
        "sidecar_total_parameters": sidecar_audit["total_parameters"]
        == int(acceptance["sidecar_total_parameters"]),
        "sidecar_trainable_parameters": sidecar_audit["trainable_parameters"]
        == int(acceptance["sidecar_trainable_parameters"]),
        "w17_pair_count": sidecar_audit["w17_pair_count"]
        == int(acceptance["w17_pair_count"]),
        "question_role_equals": role_name == acceptance["question_role_equals"],
        "u2_bridge_tensor_count": model_audit["u2_load"]["loaded_tensor_count"]
        == int(acceptance["u2_bridge_tensor_count"]),
        "moe_layer_objects_shared_after_controller_attach": parent_layer_ids
        == attached_layer_ids,
        "stage2_prediction_tensor_set_identical": tensor_names_identical,
        "stage2_predictions_bit_exact": bit_exact,
        "router_override_matches_detached_sidecar_output": context_matches_sidecar,
        "router_override_changes_at_least_one_concept_value": concept_maximum > 0.0,
        "router_probability_max_abs_change_strictly_positive": route_maximum > 0.0,
        "router_override_context_restored_after_exit": context_restored,
        "parameter_storage_and_version_unchanged": before_parameters == after_parameters,
        "parameter_gradients_created": gradients_created
        == int(acceptance["parameter_gradients_created"]),
        "optimizer_steps": int(acceptance["optimizer_steps"]) == 0,
    }
    passed = all(checks.values())
    crop_id = int(entity_prediction.crop_ids[0])
    disease_id = int(entity_prediction.disease_ids[0])
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": (
            "W18D_UNIFIED_MIGRATION_SMOKE_PASSED"
            if passed
            else "W18D_UNIFIED_MIGRATION_SMOKE_FAILED"
        ),
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "sample_audit": sample_audit,
        "model_audit": model_audit,
        "sidecar_audit": sidecar_audit,
        "entity_prediction": {
            "question_role": role_name,
            "crop_id": crop_id,
            "crop": vocabulary.categories["crop"][crop_id],
            "disease_id": disease_id,
            "disease": vocabulary.categories["disease"][disease_id],
            "concept_mask_count": int(entity_prediction.concept_mask.sum()),
            "concept_max_abs_change_from_original_context": concept_maximum,
        },
        "forwards": {
            "original_router_loss": float(original_output["loss"].float().cpu()),
            "overridden_router_loss": float(overridden_output["loss"].float().cpu()),
            "router_probability_max_abs_change": route_maximum,
            "router_layers": route_records,
            "stage2_prediction_shapes": {
                name: list(value.shape) for name, value in original_predictions.items()
            },
        },
        "checks": checks,
        "policy_audit": {
            "training_sample_forwards": 2,
            "sidecar_training_sample_forwards": 1,
            "w18d_confirmation_identity_forwards": 0,
            "calibration_forwards": 0,
            "independent_holdout_forwards": 0,
            "formal_test_forwards": 0,
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "candidate_selection": False,
        },
        "passed": passed,
    }
    # Keep the mmap-backed payload alive until all sample tensors have been consumed.
    del cache_payload
    atomic_write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    if not passed:
        raise RuntimeError("W18-D unified migration smoke failed preregistered checks")


if __name__ == "__main__":
    main()
