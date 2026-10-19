#!/usr/bin/env python3
"""Compare the cached W19-A visual path with final online U2 visual inference."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms import functional as VF

from agrimoe.data import ConceptVocabulary, MultimodalCollator, UnifiedAgriSample
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.unified_role_gated_entity import (
    UnifiedEntityPrediction,
    resolve_role_gated_questions,
)
from agrimoe.models.moe.entity_conditioned import attach_entity_conditioned_controller
from scripts.build_uft_r2s_factor_cache import load_final_visual_tokenizer
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    build_sidecar,
    build_unified_model,
    parameter_snapshot,
    resolve_workspace_path,
    verify_file,
)

EXPECTED_STATUS = "W19A2_VISUAL_CHAIN_DIAGNOSIS_PREREGISTERED"
RETRY_STATUS = "W19A2_VISUAL_CHAIN_DIAGNOSIS_V2_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify every locked artifact before loading any neural-network module."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "protocol")
    protocol_document = json.loads(protocol_path.read_text())
    retry_audit = None
    if protocol_document.get("status") == RETRY_STATUS:
        parent = protocol_document["parent_protocol"]
        parent_path = resolve_workspace_path(parent["path"])
        parent_protocol_audit = verify_file(parent_path, parent["sha256"], "W19-A2 parent protocol")
        protocol = json.loads(parent_path.read_text())
        if protocol.get("status") != parent["required_status"]:
            raise ValueError("W19-A2 retry parent protocol status differs")
        failed = protocol_document["failed_attempt"]
        failed_result_path = resolve_workspace_path(failed["result"]["path"])
        failed_result_audit = verify_file(
            failed_result_path,
            failed["result"]["sha256"],
            "W19-A2 failed result",
        )
        failed_result = json.loads(failed_result_path.read_text())
        if failed_result.get("status") != failed["result"]["required_status"]:
            raise ValueError("W19-A2 retry does not reference the registered failed status")
        failed_runner = failed_result["artifact_audit"]["implementation"][
            "scripts/diagnose_uft_r2s_w19a2_visual_chain.py"
        ]["sha256"]
        if failed_runner != failed["implementation_sha256"]:
            raise ValueError("W19-A2 failed runner identity differs from the retry protocol")
        retry_audit = {
            "protocol": protocol_document,
            "parent_protocol": parent_protocol_audit,
            "failed_result": failed_result_audit,
            "failed_log": verify_file(
                resolve_workspace_path(failed["log"]["path"]),
                failed["log"]["sha256"],
                "W19-A2 failed log",
            ),
        }
        protocol = dict(protocol)
        protocol["_engineering_retry"] = protocol_document
        expected_output = resolve_workspace_path(protocol_document["retry_execution"]["output"])
        if args.output.resolve() != expected_output.resolve():
            raise ValueError("W19-A2 retry output differs from the preregistered path")
    else:
        protocol = protocol_document
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize the W19-A2 visual diagnosis")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W19-A2 output: {args.output}")

    parent_audit = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parent_audit[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"parent {name} has not reached its required status")

    runtime_audit = {}
    for name, specification in protocol["runtime_inputs"].items():
        if name == "qwen_model":
            continue
        runtime_audit[name] = verify_file(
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
    runtime_audit["qwen_model"] = {
        filename: verify_file(qwen_root / filename, expected, f"Qwen {filename}")
        for filename, expected in qwen_files.items()
    }

    implementation_audit = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        if expected == "registered_before_implementation":
            implementation_audit[relative] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "registration": expected,
            }
        else:
            implementation_audit[relative] = verify_file(path, expected, relative)
    audit = {
        "protocol": protocol_audit,
        "parents": parent_audit,
        "runtime_inputs": runtime_audit,
        "implementation": implementation_audit,
    }
    if retry_audit is not None:
        audit["engineering_retry"] = retry_audit
    return protocol, audit


def audit_u2_checkpoint(protocol: dict[str, Any]) -> dict[str, int]:
    """Count the bridge and visual overlays without applying either state dictionary."""

    specification = protocol["runtime_inputs"]["u2_checkpoint"]
    path = resolve_workspace_path(specification["path"])
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    state = payload["trainable_model"]
    bridge = {name: value for name, value in state.items() if name.startswith("bridge.")}
    visual = {name: value for name, value in state.items() if name.startswith("visual_tokenizer.")}
    observed = {
        "trainable_tensor_count": len(state),
        "bridge_tensor_count": len(bridge),
        "visual_tensor_count": len(visual),
        "visual_numel": sum(value.numel() for value in visual.values()),
    }
    expected = {
        "trainable_tensor_count": int(specification["expected_trainable_tensor_count"]),
        "bridge_tensor_count": int(specification["expected_bridge_tensor_count"]),
        "visual_tensor_count": int(specification["expected_visual_tensor_count"]),
        "visual_numel": int(specification["expected_visual_numel"]),
    }
    if observed != expected:
        raise ValueError(f"U2 tensor census mismatch: observed={observed} expected={expected}")
    del payload
    return observed


def load_locked_sample(
    protocol: dict[str, Any],
) -> tuple[Any, Any, dict[str, Any]]:
    """Resolve the exact Train sample, raw image and W18-D exclusion before a forward."""

    inputs = protocol["runtime_inputs"]
    sample_specification = protocol["sample"]
    cache_path = resolve_workspace_path(inputs["uft_train_cache"]["path"])
    payload = torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)
    group = payload["groups"][sample_specification["dataset_group"]]
    matches = [
        sample for sample in group if sample.stage2.sample_id == sample_specification["sample_id"]
    ]
    if len(matches) != int(sample_specification["required_unique_cache_match"]):
        raise ValueError("locked W19-A2 cache sample is absent or duplicated")
    sample = matches[0]
    if sample.question != sample_specification["question"]:
        raise ValueError("cached question differs from the locked W19-A2 question")
    if sample.stage2.pair_id != sample_specification["pair_id"]:
        raise ValueError("cached pair identity differs from W19-A2")
    if (
        list(sample.stage2.visual_tokens.shape)
        != sample_specification["expected_cached_token_shape"]
    ):
        raise ValueError("cached visual-token shape differs from W19-A2")

    manifest_path = resolve_workspace_path(inputs["plant_train_manifest"]["path"])
    manifest = json.loads(manifest_path.read_text())
    records = [
        record
        for record in manifest["records"]
        if str(record["question_id"]) == sample_specification["question_id"]
    ]
    if len(records) != int(sample_specification["required_unique_manifest_match"]):
        raise ValueError("locked W19-A2 raw manifest record is absent or duplicated")
    record = records[0]
    image_path = Path(record["image_reference"]).resolve()
    expected_image = resolve_workspace_path(inputs["raw_image"]["path"]).resolve()
    if image_path != expected_image:
        raise ValueError("raw manifest image path differs from the locked image")

    confirmation_path = resolve_workspace_path(inputs["w18d_confirmation_manifest"]["path"])
    confirmation = json.loads(confirmation_path.read_text())
    confirmation_ids = {str(record["question_id"]) for record in confirmation["records"]}
    overlap = int(sample_specification["question_id"] in confirmation_ids)
    if overlap != int(sample_specification["required_w18d_confirmation_identity_overlap"]):
        raise ValueError("W19-A2 sample overlaps the W18-D confirmation identities")

    crop = tuple(sample.stage2.semantics.crop or ())
    disease = tuple(sample.stage2.semantics.disease or ())
    if sample_specification["expected_crop"] not in crop:
        raise ValueError("cached Train semantics do not contain the locked crop")
    if sample_specification["expected_disease"] not in disease:
        raise ValueError("cached Train semantics do not contain the locked disease")
    return (
        payload,
        sample,
        {
            "cache_scope": payload["scope"],
            "cache_group_count": len(group),
            "sample_id": sample.stage2.sample_id,
            "question_id": sample_specification["question_id"],
            "question": sample.question,
            "pair_id": sample.stage2.pair_id,
            "cached_visual_shape": list(sample.stage2.visual_tokens.shape),
            "raw_image": str(image_path),
            "raw_image_sha256": sha256_file(image_path),
            "w18d_confirmation_identity_overlap": overlap,
            "crop_semantics": list(crop),
            "disease_semantics": list(disease),
        },
    )


def build_online_visual_path(
    protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, torch.nn.Module, dict[str, Any]]:
    """Load Stage1 DOFA, then strictly overlay all final U2 visual tensors."""

    inputs = protocol["runtime_inputs"]
    arguments = SimpleNamespace(
        stage1_checkpoint=resolve_workspace_path(inputs["stage1_checkpoint"]["path"]),
        dofa_checkpoint=resolve_workspace_path(inputs["dofa_checkpoint"]["path"]),
        dofa_source_root=resolve_workspace_path("DOFA"),
        u2_checkpoint=resolve_workspace_path(inputs["u2_checkpoint"]["path"]),
        r6_run_dir=resolve_workspace_path(inputs["r6_run_config"]["path"]).parent,
    )
    return load_final_visual_tokenizer(arguments, device)


def load_raw_rgb_batch(protocol: dict[str, Any], device: torch.device) -> Any:
    """Apply the exact deterministic 224x224 RGB preprocessing used by U2 training."""

    image_path = resolve_workspace_path(protocol["runtime_inputs"]["raw_image"]["path"])
    with Image.open(image_path) as image:
        rgb = VF.pil_to_tensor(VF.resize(image.convert("RGB"), [224, 224])).float().div_(255)
    sample = UnifiedAgriSample(
        sample_id=protocol["sample"]["sample_id"],
        rgb=rgb,
        sensor_id="PlantExpertVQA-RGB",
        scale_id="plant-closeup",
        pair_id=protocol["sample"]["pair_id"],
    )
    return MultimodalCollator(variable_bands="pad")([sample]).to(device)


def adapter_states_bit_exact(first: torch.nn.Module, second: torch.nn.Module) -> bool:
    """Prove both paths use numerically identical frozen R3 adapter weights."""

    first_state = first.state_dict()
    second_state = second.state_dict()
    return set(first_state) == set(second_state) and all(
        torch.equal(first_state[name].detach().cpu(), second_state[name].detach().cpu())
        for name in first_state
    )


def make_online_batch(
    cached_batch: Any,
    visual: torch.nn.Module,
    rgb_adapter: torch.nn.Module,
    raw_images: Any,
) -> tuple[Any, dict[str, torch.Tensor | None]]:
    """Replace only cached visual tensors while preserving every language-side field."""

    with torch.no_grad():
        encoded = visual(raw_images)
        rgb_mask = encoded.mask & (encoded.modality_ids == 0)
        tokens = rgb_adapter(encoded.tokens, rgb_mask)
    stage2 = replace(
        cached_batch.stage2,
        visual_tokens=tokens,
        visual_mask=encoded.mask,
        modality_ids=encoded.modality_ids,
        token_type_ids=encoded.token_type_ids,
        token_wavelengths=encoded.wavelengths,
    )
    return replace(cached_batch, stage2=stage2), {
        "visual_mask": encoded.mask,
        "modality_ids": encoded.modality_ids,
        "token_type_ids": encoded.token_type_ids,
        "token_wavelengths": encoded.wavelengths,
        "wavelength_mask": encoded.wavelength_mask,
    }


def compare_visual_tokens(cached: torch.Tensor, online: torch.Tensor) -> dict[str, float]:
    """Compute fixed scale-sensitive and direction-sensitive visual-chain differences."""

    if cached.shape != online.shape:
        return {
            "mean_abs_difference": float("inf"),
            "max_abs_difference": float("inf"),
            "root_mean_square_difference": float("inf"),
            "flattened_cosine_similarity": float("nan"),
        }
    cached_float = cached.detach().float().reshape(1, -1)
    online_float = online.detach().float().reshape(1, -1)
    difference = online_float - cached_float
    return {
        "mean_abs_difference": float(difference.abs().mean().cpu()),
        "max_abs_difference": float(difference.abs().max().cpu()),
        "root_mean_square_difference": float(difference.square().mean().sqrt().cpu()),
        "flattened_cosine_similarity": float(
            F.cosine_similarity(cached_float, online_float, dim=1).cpu()
        ),
    }


def optional_tensor_equal(first: torch.Tensor | None, second: torch.Tensor | None) -> bool:
    if first is None or second is None:
        return first is None and second is None
    if first.is_floating_point() or second.is_floating_point():
        return bool(torch.allclose(first, second, rtol=0.0, atol=0.0, equal_nan=True))
    return torch.equal(first, second)


def summarize_entity(
    prediction: UnifiedEntityPrediction,
    vocabulary: ConceptVocabulary,
    expected_crop: str,
    expected_disease: str,
) -> dict[str, Any]:
    """Record complete frozen Sidecar posteriors only through compact scalar summaries."""

    crop_probabilities = prediction.crop_logits.float().softmax(dim=-1)[0]
    disease_probabilities = prediction.disease_log_probs.float().exp()[0]
    crop_id = int(prediction.crop_ids[0])
    disease_id = int(prediction.disease_ids[0])
    crop_lookup = {name: index for index, name in enumerate(vocabulary.categories["crop"])}
    disease_lookup = {name: index for index, name in enumerate(vocabulary.categories["disease"])}
    return {
        "crop_top1_id": crop_id,
        "crop_top1_name": vocabulary.categories["crop"][crop_id],
        "crop_top1_probability": float(crop_probabilities[crop_id].cpu()),
        "expected_crop_probability": float(crop_probabilities[crop_lookup[expected_crop]].cpu()),
        "crop_top1_correct": vocabulary.categories["crop"][crop_id] == expected_crop,
        "disease_top1_id": disease_id,
        "disease_top1_name": vocabulary.categories["disease"][disease_id],
        "disease_top1_probability": float(disease_probabilities[disease_id].cpu()),
        "expected_disease_probability": float(
            disease_probabilities[disease_lookup[expected_disease]].cpu()
        ),
        "disease_top1_correct": (vocabulary.categories["disease"][disease_id] == expected_disease),
        "crop_probabilities": crop_probabilities.cpu(),
        "disease_probabilities": disease_probabilities.cpu(),
    }


def clone_stage2_predictions(output: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().float().cpu().clone()
        for name, value in output["stage2_output"]["predictions"].items()
        if isinstance(value, torch.Tensor)
    }


def clone_routes(controller: Any) -> list[torch.Tensor]:
    routes = []
    for layer in controller.layers:
        probabilities = layer.router.last_probabilities
        if probabilities is None:
            raise RuntimeError("Router probabilities were not captured")
        routes.append(probabilities.detach().float().cpu().clone())
    return routes


@torch.no_grad()
def run_route(
    bridge: torch.nn.Module,
    controller: Any,
    batch: Any,
    override: tuple[torch.Tensor, torch.Tensor] | None,
) -> dict[str, Any]:
    """Run one labeled loss forward and immediately discard large answer logits."""

    context = (
        controller.predicted_entity_concepts(*override) if override is not None else nullcontext()
    )
    with context:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = bridge.forward_with_answer_logits(batch)
    result = {
        "loss": float(output["per_sample_language_loss"][0].detach().float().cpu()),
        "stage2_predictions": clone_stage2_predictions(output),
        "routes": clone_routes(controller),
    }
    del output
    return result


def tensors_bit_exact(first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]) -> bool:
    return set(first) == set(second) and all(
        torch.equal(first[name], second[name]) for name in first
    )


def tensor_dictionary_difference(
    first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]
) -> dict[str, Any]:
    if set(first) != set(second):
        raise ValueError("Stage2 prediction tensor sets differ between visual paths")
    details = {}
    maximum = 0.0
    weighted_sum = 0.0
    count = 0
    for name in sorted(first):
        if first[name].shape != second[name].shape:
            raise ValueError(f"Stage2 prediction shape changed for {name}")
        difference = (second[name] - first[name]).abs()
        details[name] = {
            "shape": list(first[name].shape),
            "mean_abs_difference": float(difference.mean()),
            "max_abs_difference": float(difference.max()),
        }
        maximum = max(maximum, float(difference.max()))
        weighted_sum += float(difference.sum())
        count += difference.numel()
    return {
        "mean_abs_difference": weighted_sum / count,
        "max_abs_difference": maximum,
        "tensor_count": len(details),
        "per_tensor": details,
    }


def route_difference(first: list[torch.Tensor], second: list[torch.Tensor]) -> dict[str, Any]:
    if len(first) != len(second):
        raise ValueError("Router layer counts differ")
    total = 0.0
    count = 0
    maximum = 0.0
    for before, after in zip(first, second):
        if before.shape != after.shape:
            raise ValueError("Router probability shapes differ")
        difference = (after - before).abs()
        total += float(difference.sum())
        count += difference.numel()
        maximum = max(maximum, float(difference.max()))
    return {
        "mean_abs_difference": total / count,
        "max_abs_difference": maximum,
        "compared_probability_count": count,
    }


def all_finite(route_outputs: list[dict[str, Any]], entities: list[Any]) -> bool:
    route_values_finite = all(
        bool(torch.isfinite(torch.tensor(route["loss"])))
        and all(bool(torch.isfinite(value).all()) for value in route["stage2_predictions"].values())
        and all(bool(torch.isfinite(value).all()) for value in route["routes"])
        for route in route_outputs
    )
    # Joint entity marginals intentionally encode unreachable classes with -inf logits.
    # The protocol therefore audits the actual softmax/exp probabilities consumed downstream.
    posterior_values_finite = all(
        bool(torch.isfinite(entity.crop_logits.float().softmax(dim=-1)).all())
        and bool(torch.isfinite(entity.disease_log_probs.float().exp()).all())
        and bool(torch.isfinite(entity.concept_targets).all())
        for entity in entities
    )
    return route_values_finite and posterior_values_finite


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    u2_census = audit_u2_checkpoint(protocol)
    cache_payload, sample, sample_audit = load_locked_sample(protocol)

    torch.manual_seed(int(protocol["execution"]["seed"]))
    torch.cuda.manual_seed_all(int(protocol["execution"]["seed"]))
    device = torch.device("cuda")
    bridge, cached_collator, model_audit = build_unified_model(protocol, device)
    visual, online_adapter, visual_audit = build_online_visual_path(protocol, device)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    sidecar, sidecar_audit = build_sidecar(protocol, vocabulary, device)
    controller = attach_entity_conditioned_controller(bridge)

    cached_adapter = cached_collator.rgb_adapter
    adapters_exact = adapter_states_bit_exact(cached_adapter, online_adapter)
    modules = {
        "bridge": bridge,
        "sidecar": sidecar,
        "visual": visual,
        "cached_adapter": cached_adapter,
        "online_adapter": online_adapter,
    }
    before_parameters = parameter_snapshot(modules)

    cached_batch = cached_collator([sample]).to(device)
    raw_images = load_raw_rgb_batch(protocol, device)
    online_batch, online_metadata = make_online_batch(
        cached_batch, visual, online_adapter, raw_images
    )
    cached_metadata = {
        "visual_mask": cached_batch.stage2.visual_mask,
        "modality_ids": cached_batch.stage2.modality_ids,
        "token_type_ids": cached_batch.stage2.token_type_ids,
        "token_wavelengths": cached_batch.stage2.token_wavelengths,
    }

    questions = resolve_role_gated_questions(
        cached_batch.questions,
        (protocol["sample"]["question_category"],),
        vocabulary,
    )
    with torch.no_grad():
        cached_entity = sidecar(
            cached_batch.stage2.visual_tokens,
            cached_batch.stage2.visual_mask,
            cached_batch.stage2.modality_ids,
            cached_batch.stage2.token_type_ids,
            questions,
        )
        online_entity = sidecar(
            online_batch.stage2.visual_tokens,
            online_batch.stage2.visual_mask,
            online_batch.stage2.modality_ids,
            online_batch.stage2.token_type_ids,
            questions,
        )

    cached_zero = (
        torch.zeros_like(cached_entity.concept_targets),
        torch.zeros_like(cached_entity.concept_mask),
    )
    online_zero = (
        torch.zeros_like(online_entity.concept_targets),
        torch.zeros_like(online_entity.concept_mask),
    )
    cached_no = run_route(bridge, controller, cached_batch, cached_zero)
    cached_direct = run_route(
        bridge,
        controller,
        cached_batch,
        (cached_entity.concept_targets, cached_entity.concept_mask),
    )
    online_no = run_route(bridge, controller, online_batch, online_zero)
    online_direct = run_route(
        bridge,
        controller,
        online_batch,
        (online_entity.concept_targets, online_entity.concept_mask),
    )

    visual_metrics = compare_visual_tokens(
        cached_batch.stage2.visual_tokens, online_batch.stage2.visual_tokens
    )
    thresholds = protocol["diagnostic_thresholds"]
    divergence_checks = {
        "mean_abs_difference": visual_metrics["mean_abs_difference"]
        >= float(thresholds["minimum_visual_mean_absolute_difference"]),
        "max_abs_difference": visual_metrics["max_abs_difference"]
        >= float(thresholds["minimum_visual_max_absolute_difference"]),
        "flattened_cosine_similarity": visual_metrics["flattened_cosine_similarity"]
        <= float(thresholds["maximum_visual_flattened_cosine_similarity_for_divergence"]),
    }
    visual_divergence = all(divergence_checks.values())

    cached_entity_summary = summarize_entity(
        cached_entity,
        vocabulary,
        protocol["sample"]["expected_crop"],
        protocol["sample"]["expected_disease"],
    )
    online_entity_summary = summarize_entity(
        online_entity,
        vocabulary,
        protocol["sample"]["expected_crop"],
        protocol["sample"]["expected_disease"],
    )
    crop_posterior_difference = float(
        (online_entity_summary["crop_probabilities"] - cached_entity_summary["crop_probabilities"])
        .abs()
        .max()
    )
    disease_posterior_difference = float(
        (
            online_entity_summary["disease_probabilities"]
            - cached_entity_summary["disease_probabilities"]
        )
        .abs()
        .max()
    )
    sidecar_response_changed = (
        max(crop_posterior_difference, disease_posterior_difference)
        >= float(thresholds["minimum_sidecar_posterior_max_absolute_difference"])
        or cached_entity_summary["crop_top1_id"] != online_entity_summary["crop_top1_id"]
        or cached_entity_summary["disease_top1_id"] != online_entity_summary["disease_top1_id"]
    )
    for summary in (cached_entity_summary, online_entity_summary):
        summary.pop("crop_probabilities")
        summary.pop("disease_probabilities")

    shape_equal = cached_batch.stage2.visual_tokens.shape == online_batch.stage2.visual_tokens.shape
    expected_shape = [1, *protocol["acceptance"]["token_shape_equals"]]
    shape_expected = list(cached_batch.stage2.visual_tokens.shape) == expected_shape
    metadata_checks = {
        "visual_mask_equal": optional_tensor_equal(
            cached_metadata["visual_mask"], online_metadata["visual_mask"]
        ),
        "modality_ids_equal": optional_tensor_equal(
            cached_metadata["modality_ids"], online_metadata["modality_ids"]
        ),
        "token_type_ids_equal": optional_tensor_equal(
            cached_metadata["token_type_ids"], online_metadata["token_type_ids"]
        ),
        "token_wavelengths_equal_nan_aware": optional_tensor_equal(
            cached_metadata["token_wavelengths"], online_metadata["token_wavelengths"]
        ),
    }
    route_outputs = [cached_no, cached_direct, online_no, online_direct]
    finite = all_finite(route_outputs, [cached_entity, online_entity])
    same_path_stage2_exact = {
        "cached": tensors_bit_exact(
            cached_no["stage2_predictions"], cached_direct["stage2_predictions"]
        ),
        "online": tensors_bit_exact(
            online_no["stage2_predictions"], online_direct["stage2_predictions"]
        ),
    }
    after_parameters = parameter_snapshot(modules)
    gradients_created = sum(
        parameter.grad is not None
        for module in modules.values()
        for parameter in module.parameters()
    )
    engineering_checks = {
        "cached_and_online_token_shapes_equal": shape_equal,
        "token_shape_equals_protocol": shape_expected,
        "modality_and_token_type_metadata_equal": all(
            metadata_checks[name]
            for name in ("visual_mask_equal", "modality_ids_equal", "token_type_ids_equal")
        ),
        "r3_adapter_states_bit_exact": adapters_exact,
        "u2_bridge_tensor_count": u2_census["bridge_tensor_count"]
        == int(protocol["acceptance"]["u2_bridge_tensor_count"]),
        "u2_visual_overlay_tensor_count": u2_census["visual_tensor_count"]
        == int(protocol["acceptance"]["u2_visual_overlay_tensor_count"]),
        "u2_visual_overlay_numel": u2_census["visual_numel"]
        == int(protocol["acceptance"]["u2_visual_overlay_numel"]),
        "same_path_stage2_predictions_bit_exact_between_router_conditions": all(
            same_path_stage2_exact.values()
        ),
        "parameter_storage_and_version_unchanged": before_parameters == after_parameters,
        "parameter_gradients_created": gradients_created
        == int(protocol["acceptance"]["parameter_gradients_created"]),
        "all_losses_and_probabilities_finite": finite,
        "w18d_confirmation_identity_forwards": sample_audit["w18d_confirmation_identity_overlap"]
        == int(protocol["acceptance"]["w18d_confirmation_identity_forwards"]),
    }
    engineering_passed = all(engineering_checks.values())
    if not engineering_passed:
        status = "W19A2_VISUAL_CHAIN_DIAGNOSIS_FAILED"
        next_action = "repair the failed integrity check before any W19 continuation"
    elif visual_divergence:
        status = "W19A2_VISUAL_CHAIN_DIVERGENCE_CONFIRMED"
        next_action = (
            "treat W19-A as cached-chain-only and rerun Train-only Router diagnosis "
            "through the final online U2 visual path"
        )
    else:
        status = "W19A2_VISUAL_CHAIN_DIVERGENCE_NOT_CONFIRMED"
        next_action = (
            "audit preprocessing and visual checkpoint overlay before deciding whether "
            "W19-A can represent final online inference"
        )

    result = {
        "format_version": 1,
        "scope": protocol.get("_engineering_retry", {}).get("scope", protocol["scope"]),
        "status": status,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "sample_audit": sample_audit,
        "u2_checkpoint_census": u2_census,
        "model_audit": model_audit,
        "visual_load_audit": visual_audit,
        "sidecar_audit": sidecar_audit,
        "visual_chain_metrics": {
            "cached_shape": list(cached_batch.stage2.visual_tokens.shape),
            "online_shape": list(online_batch.stage2.visual_tokens.shape),
            **visual_metrics,
            "metadata_checks": metadata_checks,
            "divergence_threshold_checks": divergence_checks,
            "visual_chain_divergence_confirmed": visual_divergence,
        },
        "entity_diagnostics": {
            "cached_stage4_r3": cached_entity_summary,
            "online_u2_r3": online_entity_summary,
            "crop_posterior_max_abs_difference": crop_posterior_difference,
            "disease_posterior_max_abs_difference": disease_posterior_difference,
            "sidecar_response_changed": sidecar_response_changed,
        },
        "language_diagnostics": {
            "cached_stage4_r3": {
                "no_concept_loss": cached_no["loss"],
                "direct_d3_loss": cached_direct["loss"],
                "direct_d3_minus_no_concept": cached_direct["loss"] - cached_no["loss"],
                "direct_d3_from_no_concept_router_change": route_difference(
                    cached_no["routes"], cached_direct["routes"]
                ),
            },
            "online_u2_r3": {
                "no_concept_loss": online_no["loss"],
                "direct_d3_loss": online_direct["loss"],
                "direct_d3_minus_no_concept": online_direct["loss"] - online_no["loss"],
                "direct_d3_from_no_concept_router_change": route_difference(
                    online_no["routes"], online_direct["routes"]
                ),
            },
            "online_minus_cached": {
                "no_concept_loss": online_no["loss"] - cached_no["loss"],
                "direct_d3_loss": online_direct["loss"] - cached_direct["loss"],
                "no_concept_router_change": route_difference(
                    cached_no["routes"], online_no["routes"]
                ),
                "direct_d3_router_change": route_difference(
                    cached_direct["routes"], online_direct["routes"]
                ),
                "stage2_prediction_change": tensor_dictionary_difference(
                    cached_no["stage2_predictions"], online_no["stage2_predictions"]
                ),
            },
            "same_path_stage2_bit_exact": same_path_stage2_exact,
        },
        "engineering_checks": engineering_checks,
        "decision": {
            "engineering_passed": engineering_passed,
            "visual_chain_divergence_confirmed": visual_divergence,
            "sidecar_response_changed": sidecar_response_changed,
            "w19a_authorizes_w19b": engineering_passed and not visual_divergence,
            "next": next_action,
        },
        "policy_audit": {
            "selected_train_samples": 1,
            "raw_visual_forwards": 1,
            "sidecar_sample_forwards": 2,
            "labeled_router_forwards": 4,
            "generation_forwards": 0,
            "w18d_confirmation_identity_forwards": 0,
            "calibration_forwards": 0,
            "independent_holdout_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_updates": 0,
            "optimizer_steps": 0,
            "candidate_selection": False,
            "language_loss_direction_used_for_selection": False,
            "engineering_retry": (
                {
                    "failed_attempt_preserved": True,
                    "prior_raw_visual_forwards": protocol["_engineering_retry"]["failed_attempt"][
                        "sample_forwards"
                    ]["raw_visual"],
                    "prior_sidecar_forwards": protocol["_engineering_retry"]["failed_attempt"][
                        "sample_forwards"
                    ]["sidecar"],
                    "prior_labeled_router_forwards": protocol["_engineering_retry"][
                        "failed_attempt"
                    ]["sample_forwards"]["labeled_router"],
                    "authorized_correction": protocol["_engineering_retry"][
                        "authorized_correction"
                    ]["only_change"],
                }
                if "_engineering_retry" in protocol
                else None
            ),
        },
    }
    atomic_write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    del cache_payload


if __name__ == "__main__":
    main()
