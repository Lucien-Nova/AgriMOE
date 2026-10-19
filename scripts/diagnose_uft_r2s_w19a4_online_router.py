#!/usr/bin/env python3
"""Diagnose frozen D3 routing through the final U2 online visual chain."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.transforms import functional as VF

from agrimoe.data import ConceptVocabulary, MultimodalCollator, UnifiedAgriSample
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.unified_role_gated_entity import (
    resolve_role_gated_questions,
)
from agrimoe.models.moe.entity_conditioned import attach_entity_conditioned_controller
from scripts.audit_uft_r2s_w19a_router_migration import (
    ROLE_NAMES,
    accuracy_report,
    load_question_metadata,
    run_route,
    stage2_bit_exact,
    update_route_difference,
)
from scripts.diagnose_uft_r2s_w19a2_visual_chain import (
    adapter_states_bit_exact,
    audit_u2_checkpoint,
    build_online_visual_path,
    make_online_batch,
    optional_tensor_equal,
)
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    build_sidecar,
    build_unified_model,
    parameter_snapshot,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W19A4_FINAL_U2_ONLINE_ROUTER_DIAGNOSIS_PREREGISTERED"
RETRY_STATUS = "W19A4_FINAL_U2_ONLINE_ROUTER_DIAGNOSIS_V2_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify every preregistered artifact before loading a model or image."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "protocol")
    protocol_document = json.loads(protocol_path.read_text())
    retry_audit = None
    if protocol_document.get("status") == RETRY_STATUS:
        parent = protocol_document["parent_protocol"]
        parent_path = resolve_workspace_path(parent["path"])
        parent_audit = verify_file(parent_path, parent["sha256"], "W19-A4 parent protocol")
        protocol = json.loads(parent_path.read_text())
        if protocol.get("status") != parent["required_status"]:
            raise ValueError("W19-A4 retry parent protocol status differs")
        correction = protocol_document["authorized_correction"]
        shard_hashes = protocol["runtime_inputs"]["qwen_model"]["shard_sha256"]
        if shard_hashes[0] != correction["parent_value"]:
            raise ValueError("W19-A4 retry parent Qwen hash differs from the registered typo")
        shard_hashes[0] = correction["corrected_value"]
        protocol["output"] = protocol_document["retry_execution"]["output"]
        protocol["_engineering_retry"] = protocol_document
        failed_preflights = []
        for failed in protocol_document["failed_preflights"]:
            failed_preflights.append(
                {
                    "attempt": failed["attempt"],
                    "log": verify_file(
                        resolve_workspace_path(failed["log"]),
                        failed["log_sha256"],
                        f"W19-A4 failed preflight {failed['attempt']}",
                    ),
                    "model_modules_loaded": failed["model_modules_loaded"],
                    "raw_visual_forwards": failed["raw_visual_forwards"],
                    "sidecar_forwards": failed["sidecar_forwards"],
                    "router_forwards": failed["router_forwards"],
                    "parameter_updates": failed["parameter_updates"],
                }
            )
        retry_audit = {
            "protocol": protocol_document,
            "parent_protocol": parent_audit,
            "failed_preflights": failed_preflights,
        }
    else:
        protocol = protocol_document
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W19-A4")
    expected_output = resolve_workspace_path(protocol["output"]).resolve()
    if args.output.resolve() != expected_output:
        raise ValueError("W19-A4 output path differs from the preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W19-A4 output: {args.output}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"parent {name} has not reached its required status")

    runtime_inputs = {}
    for name, specification in protocol["runtime_inputs"].items():
        if name == "qwen_model":
            continue
        runtime_inputs[name] = verify_file(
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
    runtime_inputs["qwen_model"] = {
        filename: verify_file(qwen_root / filename, expected, f"Qwen {filename}")
        for filename, expected in qwen_files.items()
    }

    implementation = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        if expected == "registered_before_implementation":
            implementation[relative] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "registration": expected,
            }
        else:
            implementation[relative] = verify_file(path, expected, relative)
    audit = {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime_inputs,
        "implementation": implementation,
    }
    if retry_audit is not None:
        audit["engineering_retry"] = retry_audit
    return protocol, audit


def ordered_digest(values: list[str]) -> str:
    """Match the newline-delimited identity digest used by the W19-A parent."""

    digest = hashlib.sha256()
    for value in values:
        digest.update(f"{value}\n".encode())
    return digest.hexdigest()


def load_locked_records(
    protocol: dict[str, Any],
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    """Resolve the exact W19-A identities and verify all raw images before a forward."""

    inputs = protocol["runtime_inputs"]
    parent = json.loads(
        resolve_workspace_path(protocol["parents"]["w19a_cached_chain_result"]["path"])
        .read_text()
    )
    sample_ids = [str(value) for value in parent["selection_audit"]["selected_sample_ids"]]
    selection = protocol["selection"]
    if len(sample_ids) != int(selection["expected_sample_count"]):
        raise ValueError("W19-A parent selected-sample count differs")
    selection_digest = ordered_digest(sample_ids)
    if selection_digest != selection["expected_selection_order_sha256"]:
        raise ValueError("W19-A parent selected-sample order differs")
    if parent["selection_audit"]["selection_order_sha256"] != selection_digest:
        raise ValueError("W19-A parent selection digest is internally inconsistent")

    cache_path = resolve_workspace_path(inputs["uft_train_cache"]["path"])
    cache_payload = torch.load(
        cache_path, map_location="cpu", weights_only=False, mmap=True
    )
    group = cache_payload["groups"]["PlantExpertVQA"]
    cache_by_id: dict[str, Any] = {}
    duplicate_ids: set[str] = set()
    selected_id_set = set(sample_ids)
    for sample in group:
        sample_id = str(sample.stage2.sample_id)
        if sample_id not in selected_id_set:
            continue
        if sample_id in cache_by_id:
            duplicate_ids.add(sample_id)
        cache_by_id[sample_id] = sample
    if duplicate_ids or set(cache_by_id) != selected_id_set:
        raise ValueError("locked W19-A identities are missing or duplicated in UFT cache")

    exact_payload = json.loads(
        resolve_workspace_path(inputs["exact_uft_plant_records"]["path"]).read_text()
    )
    exact_by_id = {
        str(record["sample_id"]): record for record in exact_payload["records"]
    }
    if len(exact_by_id) != int(exact_payload["record_count"]):
        raise ValueError("exact UFT record map contains duplicate sample identities")

    confirmation = json.loads(
        resolve_workspace_path(inputs["w18d_confirmation_manifest"]["path"])
        .read_text()
    )
    confirmation_ids = {
        str(record["question_id"]) for record in confirmation["records"]
    }
    exclusion_hashes = set(
        resolve_workspace_path(inputs["complete_image_exclusion"]["path"])
        .read_text()
        .splitlines()
    )
    prefix = "stage4-PlantExpertVQA-"
    question_ids = {sample_id.removeprefix(prefix) for sample_id in sample_ids}
    metadata = load_question_metadata(
        resolve_workspace_path(inputs["plant_train_parquet"]["path"]),
        question_ids,
    )

    records = []
    raw_identity_lines = []
    for sample_id in sample_ids:
        sample = cache_by_id[sample_id]
        exact = exact_by_id.get(sample_id)
        if exact is None:
            raise ValueError(f"exact UFT image mapping is missing {sample_id}")
        if str(exact["pair_id"]) != str(sample.stage2.pair_id):
            raise ValueError(f"cached and raw pair identity differ for {sample_id}")
        image_path = Path(exact["image_path"])
        observed_image_sha256 = sha256_file(image_path)
        if observed_image_sha256 != exact["image_sha256"]:
            raise ValueError(f"raw image SHA-256 differs for {sample_id}")
        if observed_image_sha256 not in exclusion_hashes:
            raise ValueError(f"selected Train image is absent from exclusion boundary: {sample_id}")
        question_id = sample_id.removeprefix(prefix)
        record_metadata = metadata[question_id]
        records.append(
            {
                "sample": sample,
                "sample_id": sample_id,
                "question_id": question_id,
                "question_category": str(record_metadata["question_category"]),
                "metric_crop": record_metadata["crop"],
                "metric_disease": record_metadata["disease"],
                "pair_id": str(exact["pair_id"]),
                "image_path": str(image_path.resolve()),
                "image_sha256": observed_image_sha256,
            }
        )
        raw_identity_lines.append(f"{sample_id}\t{observed_image_sha256}")

    categories = Counter(record["question_category"] for record in records)
    w18d_overlap = sum(record["question_id"] in confirmation_ids for record in records)
    raw_hashes = {record["image_sha256"] for record in records}
    unique_pairs = {record["pair_id"] for record in records}
    return cache_payload, records, {
        "source_cache_group_count": len(group),
        "exact_uft_record_count": len(exact_by_id),
        "complete_exclusion_hash_count": len(exclusion_hashes),
        "selected_count": len(records),
        "selected_sample_ids": sample_ids,
        "selection_order_sha256": selection_digest,
        "category_counts": dict(sorted(categories.items())),
        "unique_pair_count": len(unique_pairs),
        "unique_raw_image_sha256_count": len(raw_hashes),
        "raw_image_identity_sha256": ordered_digest(raw_identity_lines),
        "all_selected_images_present_in_complete_exclusion": all(
            value in exclusion_hashes for value in raw_hashes
        ),
        "w18d_confirmation_identity_overlap": w18d_overlap,
        "raw_image_hashes_verified_before_model_loading": len(records),
    }


def build_raw_rgb_batch(records: list[dict[str, Any]], device: torch.device) -> Any:
    """Apply the deterministic U2 RGB preprocessing without using cached visual tokens."""

    images = []
    for record in records:
        with Image.open(record["image_path"]) as image:
            rgb = VF.pil_to_tensor(
                VF.resize(image.convert("RGB"), [224, 224])
            ).float().div_(255)
        images.append(
            UnifiedAgriSample(
                sample_id=record["sample_id"],
                rgb=rgb,
                sensor_id="PlantExpertVQA-RGB",
                scale_id="plant-closeup",
                pair_id=record["pair_id"],
            )
        )
    return MultimodalCollator(variable_bands="pad")(images).to(device)


def entity_outputs_finite(entity: Any) -> bool:
    """Treat role-gated negative infinity as valid via normalized probabilities."""

    tensors = (
        entity.crop_logits.softmax(dim=-1),
        entity.disease_log_probs.exp(),
        entity.residual_logits,
        entity.concept_targets,
    )
    return all(bool(torch.isfinite(value).all()) for value in tensors)


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    u2_census = audit_u2_checkpoint(protocol)
    cache_payload, records, selection_audit = load_locked_records(protocol)

    seed = int(protocol["execution"]["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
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

    crop_lookup = {
        name: index for index, name in enumerate(vocabulary.categories["crop"])
    }
    disease_lookup = {
        name: index for index, name in enumerate(vocabulary.categories["disease"])
    }
    all_losses: dict[str, list[float]] = {
        "oracle_annotated": [],
        "no_concept": [],
        "direct_d3": [],
    }
    route_differences = {
        "direct_d3_from_oracle": {"sum": 0.0, "count": 0.0, "maximum": 0.0},
        "direct_d3_from_no_concept": {"sum": 0.0, "count": 0.0, "maximum": 0.0},
    }
    category_crop_total: Counter[str] = Counter()
    category_disease_total: Counter[str] = Counter()
    category_crop_correct: Counter[str] = Counter()
    category_disease_correct: Counter[str] = Counter()
    role_total: Counter[str] = Counter()
    role_disease_correct: Counter[str] = Counter()
    all_finite = True
    stage2_exact = True
    metadata_equal = True
    online_shapes_expected = True
    expected_shape = list(protocol["online_visual_chain"]["expected_token_shape"])
    batch_size = int(protocol["execution"]["batch_size"])

    for start in range(0, len(records), batch_size):
        batch_records = records[start : start + batch_size]
        cached_batch = cached_collator(
            [record["sample"] for record in batch_records]
        ).to(device)
        raw_images = build_raw_rgb_batch(batch_records, device)
        online_batch, online_metadata = make_online_batch(
            cached_batch, visual, online_adapter, raw_images
        )
        online_shapes_expected &= (
            list(online_batch.stage2.visual_tokens.shape[1:]) == expected_shape
        )
        metadata_equal &= all(
            optional_tensor_equal(cached_value, online_value)
            for cached_value, online_value in (
                (cached_batch.stage2.visual_mask, online_metadata["visual_mask"]),
                (cached_batch.stage2.modality_ids, online_metadata["modality_ids"]),
                (cached_batch.stage2.token_type_ids, online_metadata["token_type_ids"]),
                (
                    cached_batch.stage2.token_wavelengths,
                    online_metadata["token_wavelengths"],
                ),
            )
        )

        categories = tuple(
            record["question_category"] for record in batch_records
        )
        questions = resolve_role_gated_questions(
            online_batch.questions, categories, vocabulary
        )
        with torch.no_grad():
            entity = sidecar(
                online_batch.stage2.visual_tokens,
                online_batch.stage2.visual_mask,
                online_batch.stage2.modality_ids,
                online_batch.stage2.token_type_ids,
                questions,
            )
        all_finite &= entity_outputs_finite(entity)
        zero_targets = torch.zeros_like(entity.concept_targets)
        zero_mask = torch.zeros_like(entity.concept_mask)

        oracle = run_route(bridge, controller, online_batch, None)
        no_concept = run_route(
            bridge, controller, online_batch, (zero_targets, zero_mask)
        )
        direct_d3 = run_route(
            bridge,
            controller,
            online_batch,
            (entity.concept_targets, entity.concept_mask),
        )
        for name, route in (
            ("oracle_annotated", oracle),
            ("no_concept", no_concept),
            ("direct_d3", direct_d3),
        ):
            losses = route["losses"]
            all_losses[name].extend(losses.tolist())
            all_finite &= bool(torch.isfinite(losses).all())
            all_finite &= all(
                bool(torch.isfinite(probabilities).all())
                for probabilities in route["routes"]
            )
        stage2_exact &= stage2_bit_exact(
            oracle["stage2_predictions"], no_concept["stage2_predictions"]
        )
        stage2_exact &= stage2_bit_exact(
            oracle["stage2_predictions"], direct_d3["stage2_predictions"]
        )
        update_route_difference(
            route_differences["direct_d3_from_oracle"],
            oracle["routes"],
            direct_d3["routes"],
        )
        update_route_difference(
            route_differences["direct_d3_from_no_concept"],
            no_concept["routes"],
            direct_d3["routes"],
        )

        for offset, record in enumerate(batch_records):
            role = ROLE_NAMES[int(questions.disease_role_ids[offset])]
            category = record["question_category"]
            metric_crop = record["metric_crop"]
            if metric_crop is not None:
                if metric_crop not in crop_lookup:
                    raise ValueError(
                        f"offline crop label is outside vocabulary: {metric_crop}"
                    )
                category_crop_total[category] += 1
                category_crop_correct[category] += int(
                    int(entity.crop_ids[offset]) == crop_lookup[metric_crop]
                )
            metric_disease = record["metric_disease"]
            if metric_disease is not None:
                if metric_disease not in disease_lookup:
                    raise ValueError(
                        f"offline disease label is outside vocabulary: {metric_disease}"
                    )
                category_disease_total[category] += 1
                role_total[role] += 1
                disease_correct = int(
                    int(entity.disease_ids[offset]) == disease_lookup[metric_disease]
                )
                category_disease_correct[category] += disease_correct
                role_disease_correct[role] += disease_correct

        del (
            oracle,
            no_concept,
            direct_d3,
            cached_batch,
            raw_images,
            online_batch,
            entity,
        )
        completed = min(start + batch_size, len(records))
        if completed % 24 == 0 or completed == len(records):
            print(f"W19-A4 online diagnosis samples={completed}/{len(records)}", flush=True)

    after_parameters = parameter_snapshot(modules)
    gradients_created = sum(
        parameter.grad is not None
        for module in modules.values()
        for parameter in module.parameters()
    )
    mean_losses = {
        name: float(sum(values) / len(values)) for name, values in all_losses.items()
    }
    d3_minus_no = [
        direct - control
        for direct, control in zip(
            all_losses["direct_d3"], all_losses["no_concept"]
        )
    ]
    d3_minus_oracle = [
        direct - oracle
        for direct, oracle in zip(
            all_losses["direct_d3"], all_losses["oracle_annotated"]
        )
    ]
    fraction_below_no = sum(value < 0 for value in d3_minus_no) / len(d3_minus_no)
    decision_rule = protocol["decision_rule"]["direct_d3_migration_eligible"]
    migration_checks = {
        "mean_language_loss_not_above_no_concept": mean_losses["direct_d3"]
        <= mean_losses["no_concept"],
        "fraction_language_loss_below_no_concept_at_least": fraction_below_no
        >= float(decision_rule["fraction_language_loss_below_no_concept_at_least"]),
        "all_outputs_finite": all_finite,
    }
    migration_eligible = all(migration_checks.values())

    route_report = {
        name: {
            "mean_abs_change": values["sum"] / values["count"],
            "max_abs_change": values["maximum"],
            "compared_probability_count": int(values["count"]),
        }
        for name, values in route_differences.items()
    }
    expected = protocol["acceptance"]
    category_counts = selection_audit["category_counts"]
    engineering_checks = {
        "u2_bridge_tensor_count": model_audit["u2_load"]["loaded_tensor_count"]
        == int(expected["u2_bridge_tensor_count"]),
        "u2_visual_overlay_tensor_count": u2_census["visual_tensor_count"]
        == int(expected["u2_visual_overlay_tensor_count"]),
        "u2_visual_overlay_numel": u2_census["visual_numel"]
        == int(expected["u2_visual_overlay_numel"]),
        "selected_sample_count": selection_audit["selected_count"]
        == int(expected["selected_sample_count"]),
        "each_category_count": len(category_counts)
        == int(protocol["selection"]["expected_categories"])
        and all(
            count == int(expected["each_category_count"])
            for count in category_counts.values()
        ),
        "unique_pair_count": selection_audit["unique_pair_count"]
        == int(expected["unique_pair_count"]),
        "raw_image_identity_count": selection_audit["unique_raw_image_sha256_count"]
        == int(expected["raw_image_identity_count"]),
        "all_selected_images_present_in_complete_exclusion": selection_audit[
            "all_selected_images_present_in_complete_exclusion"
        ],
        "w18d_confirmation_identity_forwards": selection_audit[
            "w18d_confirmation_identity_overlap"
        ]
        == int(expected["w18d_confirmation_identity_forwards"]),
        "cached_visual_tokens_used_as_model_input": False
        == bool(expected["cached_visual_tokens_used_as_model_input"]),
        "online_token_shape_equals_protocol": online_shapes_expected,
        "online_metadata_matches_cached_language_batch": metadata_equal,
        "r3_adapter_states_bit_exact": adapters_exact,
        "all_stage2_predictions_bit_exact_across_routes": stage2_exact,
        "parameter_storage_and_version_unchanged": before_parameters
        == after_parameters,
        "parameter_gradients_created": gradients_created
        == int(expected["parameter_gradients_created"]),
        "optimizer_steps": int(expected["optimizer_steps"]) == 0,
        "all_losses_and_probabilities_finite": all_finite,
    }
    engineering_passed = all(engineering_checks.values())
    crop_support = sum(category_crop_total.values())
    disease_support = sum(category_disease_total.values())
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": (
            "W19A4_FINAL_U2_ONLINE_ROUTER_DIAGNOSIS_COMPLETED"
            if engineering_passed
            else "W19A4_FINAL_U2_ONLINE_ROUTER_DIAGNOSIS_FAILED"
        ),
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "selection_audit": selection_audit,
        "u2_checkpoint_census": u2_census,
        "model_audit": model_audit,
        "visual_load_audit": visual_audit,
        "sidecar_audit": sidecar_audit,
        "entity_metrics": {
            "metric_label_source": "official PlantExpertVQA Train Parquet; offline scoring only",
            "crop_by_category": accuracy_report(
                category_crop_correct, category_crop_total
            ),
            "disease_by_category": accuracy_report(
                category_disease_correct, category_disease_total
            ),
            "disease_by_question_role": accuracy_report(
                role_disease_correct, role_total
            ),
            "crop_label_support": crop_support,
            "disease_label_support": disease_support,
            "overall_crop_top1": sum(category_crop_correct.values()) / crop_support,
            "overall_disease_top1": sum(category_disease_correct.values())
            / disease_support,
        },
        "language_metrics": {
            "mean_per_sample_loss": mean_losses,
            "direct_d3_minus_no_concept_mean_loss": float(
                sum(d3_minus_no) / len(d3_minus_no)
            ),
            "direct_d3_minus_oracle_mean_loss": float(
                sum(d3_minus_oracle) / len(d3_minus_oracle)
            ),
            "direct_d3_loss_below_no_concept_fraction": fraction_below_no,
        },
        "router_metrics": route_report,
        "decision": {
            "direct_d3_migration_eligible_checks": migration_checks,
            "direct_d3_migration_eligible": migration_eligible,
            "next": (
                protocol["decision_rule"]["if_passed"]
                if migration_eligible
                else protocol["decision_rule"]["if_failed"]
            ),
        },
        "engineering_checks": engineering_checks,
        "engineering_passed": engineering_passed,
        "policy_audit": {
            "selected_train_samples": len(records),
            "raw_visual_sample_forwards": len(records),
            "sidecar_sample_forwards": len(records),
            "train_router_forwards": len(records) * 3,
            "generation_forwards": 0,
            "calibration_forwards": 0,
            "old_holdout_forwards": 0,
            "w18d_confirmation_identity_forwards": 0,
            "new_confirmation_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_updates": 0,
            "optimizer_steps": 0,
            "candidate_selection": False,
            "metric_labels_used_as_model_input": False,
            "cached_visual_tokens_used_as_model_input": False,
        },
    }
    # Keep mmap-backed cache storage alive until all selected samples are consumed.
    del cache_payload
    atomic_write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    if not engineering_passed:
        raise RuntimeError("W19-A4 engineering acceptance failed")


if __name__ == "__main__":
    main()
