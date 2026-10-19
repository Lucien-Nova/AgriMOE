#!/usr/bin/env python3
"""Smoke-test reconstructed Qwen embeddings on four Train-only records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import evaluate_uft_r2s_w19a6_online_confirmation as base
from scripts import smoke_uft_r2s_w19a7_corrected_runner as previous_smoke
from scripts.evaluate_uft_r2s_w19a10_online_confirmation import (
    build_unified_model_compatible,
)
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    parameter_snapshot,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W19A9_RECONSTRUCTED_EMBEDDING_TRAIN_ONLY_SMOKE_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Reuse the audited model-input loader and add the Train cache audit."""

    previous_smoke.EXPECTED_STATUS = EXPECTED_STATUS
    protocol, model_protocol, audit = previous_smoke.load_smoke_protocol(args)
    cache_specification = protocol["runtime_inputs"]["uft_train_cache"]
    audit["runtime_inputs"]["uft_train_cache"] = verify_file(
        resolve_workspace_path(cache_specification["path"]),
        cache_specification["sha256"],
        "UFT Train cache",
    )
    return protocol, model_protocol, audit


def load_cached_samples(
    protocol: dict[str, Any], sample_ids: set[str]
) -> tuple[Any, dict[str, Any]]:
    """Load only the registered Train identities used as embedding references."""

    cache_path = resolve_workspace_path(
        protocol["runtime_inputs"]["uft_train_cache"]["path"]
    )
    payload = torch.load(
        cache_path, map_location="cpu", weights_only=False, mmap=True
    )
    selected: dict[str, Any] = {}
    for sample in payload["groups"]["PlantExpertVQA"]:
        sample_id = str(sample.stage2.sample_id)
        if sample_id in sample_ids:
            if sample_id in selected:
                raise ValueError(f"duplicate cached Train sample: {sample_id}")
            selected[sample_id] = sample
    if set(selected) != sample_ids:
        raise ValueError("registered Train smoke identities are missing from the cache")
    return payload, selected


def main() -> None:
    args = parse_args()
    protocol, model_protocol, artifact_audit = load_protocol(args)
    records = base.load_source_rows(model_protocol, protocol["samples"])
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(
            model_protocol["runtime_inputs"]["concept_vocabulary"]["path"]
        )
    )
    reconstructed_samples = [
        base.build_vlm_sample(record, vocabulary) for record in records
    ]
    registered_ids = {record["sample_id"] for record in protocol["samples"]}
    cache_payload, cached = load_cached_samples(protocol, registered_ids)

    model_seed = int(protocol["execution"]["model_seed"])
    torch.manual_seed(model_seed)
    torch.cuda.manual_seed_all(model_seed)
    device = torch.device("cuda")
    bridge, collator, model_audit = build_unified_model_compatible(
        model_protocol, device
    )
    visual, online_adapter, visual_audit = base.build_online_visual_path(
        model_protocol, device
    )
    lineage_audit = base.audit_d3_seed_metadata(model_protocol)
    sidecars, sidecar_audits = base.build_seed_sidecars(
        model_protocol, vocabulary, device
    )
    controller = base.attach_entity_conditioned_controller(bridge)
    adapters_exact = base.adapter_states_bit_exact(
        collator.rgb_adapter, online_adapter
    )
    modules = {
        "bridge": bridge,
        "visual": visual,
        "cached_adapter": collator.rgb_adapter,
        "online_adapter": online_adapter,
        **{f"sidecar_{seed}": sidecar for seed, sidecar in sidecars.items()},
    }
    before_parameters = parameter_snapshot(modules)

    language_batch = collator.base_collator(reconstructed_samples).to(device)
    cached_embeddings = torch.stack(
        [cached[record["sample_id"]].stage2.text_embedding for record in protocol["samples"]]
    )
    reconstructed_embeddings = language_batch.stage2.text_embeddings
    if reconstructed_embeddings is None:
        raise RuntimeError("reconstructed batch has no question embeddings")
    embedding_difference = (
        reconstructed_embeddings.detach().float().cpu() - cached_embeddings.float()
    ).abs()

    raw_records = [
        {
            "sample_id": sample.stage2.sample_id,
            "pair_id": sample.stage2.pair_id,
            "image_path": record["image_path"],
        }
        for sample, record in zip(reconstructed_samples, records)
    ]
    raw_images = base.build_raw_rgb_batch(raw_records, device)
    online_batch, _ = base.make_online_batch(
        language_batch, visual, online_adapter, raw_images
    )
    categories = tuple(record["question_category"] for record in records)
    questions = base.resolve_role_gated_questions(
        online_batch.questions, categories, vocabulary
    )
    entities = {}
    finite = True
    with torch.no_grad():
        for sidecar_seed, sidecar in sidecars.items():
            entity = sidecar(
                online_batch.stage2.visual_tokens,
                online_batch.stage2.visual_mask,
                online_batch.stage2.modality_ids,
                online_batch.stage2.token_type_ids,
                questions,
            )
            finite &= base.entity_outputs_finite(entity)
            entities[sidecar_seed] = entity

    reference = entities[min(entities)]
    zero_targets = torch.zeros_like(reference.concept_targets)
    zero_mask = torch.zeros_like(reference.concept_mask)
    oracle = base.run_route(bridge, controller, online_batch, None)
    no_concept = base.run_route(
        bridge, controller, online_batch, (zero_targets, zero_mask)
    )
    direct = {
        sidecar_seed: base.run_route(
            bridge,
            controller,
            online_batch,
            (entity.concept_targets, entity.concept_mask),
        )
        for sidecar_seed, entity in entities.items()
    }
    routes = [oracle, no_concept, *direct.values()]
    finite &= all(bool(torch.isfinite(route["losses"]).all()) for route in routes)
    finite &= all(
        bool(torch.isfinite(probabilities).all())
        for route in routes
        for probabilities in route["routes"]
    )
    stage2_exact = all(
        base.stage2_bit_exact(
            oracle["stage2_predictions"], route["stage2_predictions"]
        )
        for route in [no_concept, *direct.values()]
    )

    after_parameters = parameter_snapshot(modules)
    gradients_created = sum(
        parameter.grad is not None
        for module in modules.values()
        for parameter in module.parameters()
    )
    expected = protocol["acceptance"]
    checks = {
        "source_record_count": len(records) == int(expected["sample_count"]),
        "cached_reference_count": len(cached) == int(expected["sample_count"]),
        "reconstructed_embedding_shape": list(reconstructed_embeddings.shape)
        == expected["embedding_shape"],
        "reconstructed_embedding_bit_exact_to_cache": float(
            embedding_difference.max()
        )
        == float(expected["maximum_embedding_absolute_difference"]),
        "reconstructed_text_mask_all_true": bool(
            language_batch.stage2.text_mask.all()
        ),
        "online_text_embedding_preserved": torch.equal(
            language_batch.stage2.text_embeddings,
            online_batch.stage2.text_embeddings,
        ),
        "online_token_shape": list(online_batch.stage2.visual_tokens.shape)
        == expected["online_token_shape"],
        "d3_sidecar_count": len(sidecars) == int(expected["d3_sidecar_count"]),
        "d3_seed_lineage_exact": set(map(int, lineage_audit)) == set(sidecars),
        "five_router_paths_complete": len(routes) == 5,
        "all_stage2_predictions_bit_exact": stage2_exact,
        "all_losses_and_probabilities_finite": finite,
        "r3_adapter_states_bit_exact": adapters_exact,
        "parameter_storage_and_version_unchanged": before_parameters
        == after_parameters,
        "parameter_gradients_created": gradients_created
        == int(expected["parameter_gradients_created"]),
        "optimizer_steps": int(expected["optimizer_steps"]) == 0,
    }
    passed = all(checks.values())
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": (
            "W19A9_RECONSTRUCTED_EMBEDDING_TRAIN_ONLY_SMOKE_PASSED"
            if passed
            else "W19A9_RECONSTRUCTED_EMBEDDING_TRAIN_ONLY_SMOKE_FAILED"
        ),
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "model_audit": model_audit,
        "visual_load_audit": visual_audit,
        "d3_lineage_audit": lineage_audit,
        "sidecar_audits": sidecar_audits,
        "embedding_audit": {
            "shape": list(reconstructed_embeddings.shape),
            "maximum_absolute_difference_from_cache": float(
                embedding_difference.max()
            ),
            "mean_absolute_difference_from_cache": float(
                embedding_difference.mean()
            ),
        },
        "losses": {
            "oracle_annotated": oracle["losses"].tolist(),
            "no_concept": no_concept["losses"].tolist(),
            "direct_d3_by_seed": {
                str(sidecar_seed): route["losses"].tolist()
                for sidecar_seed, route in direct.items()
            },
        },
        "engineering_checks": checks,
        "engineering_passed": passed,
        "policy_audit": {
            "train_only_sample_forwards": len(records) * 5,
            "new_confirmation_forwards": 0,
            "calibration_forwards": 0,
            "old_holdout_forwards": 0,
            "w18d_confirmation_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_updates": 0,
            "optimizer_steps": 0,
        },
    }
    del cache_payload
    atomic_write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    if not passed:
        raise RuntimeError("W19-A9 reconstructed embedding smoke failed")


if __name__ == "__main__":
    main()
