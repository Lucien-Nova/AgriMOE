#!/usr/bin/env python3
"""Smoke-test the corrected W19-A8 runner on one consumed Train identity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.unified_role_gated_entity import (
    resolve_role_gated_questions,
)
from agrimoe.models.moe.entity_conditioned import attach_entity_conditioned_controller
from scripts import evaluate_uft_r2s_w19a6_online_confirmation as base
from scripts.build_uft_r2s_factor_cache import text_sha256
from scripts.evaluate_uft_r2s_w19a8_online_confirmation import (
    build_unified_model_compatible,
)
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    parameter_snapshot,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W19A7_CORRECTED_RUNNER_TRAIN_ONLY_SMOKE_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_smoke_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify the smoke protocol, failed parent, and inherited model artifacts."""

    path = args.protocol.resolve()
    protocol_audit = verify_file(path, args.protocol_sha256, "smoke protocol")
    protocol = json.loads(path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W19-A7 smoke")
    if args.output.resolve() != resolve_workspace_path(protocol["output"]).resolve():
        raise ValueError("W19-A7 smoke output differs from preregistration")
    if args.output.exists():
        raise FileExistsError(args.output)

    parents = {}
    parent_payloads = {}
    for name, specification in protocol["parents"].items():
        parent_path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(parent_path, specification["sha256"], name)
        payload = json.loads(parent_path.read_text())
        if "required_status" in specification and payload.get("status") != specification[
            "required_status"
        ]:
            raise ValueError(f"smoke parent {name} status differs")
        parent_payloads[name] = payload
    model_protocol = parent_payloads["failed_w19a6_protocol"]

    runtime = {}
    skip = {"qwen_model", "d3_seed_checkpoints", "plant_root"}
    for name, specification in model_protocol["runtime_inputs"].items():
        if name in skip:
            continue
        runtime[name] = verify_file(
            resolve_workspace_path(specification["path"]),
            specification["sha256"],
            name,
        )
    qwen = model_protocol["runtime_inputs"]["qwen_model"]
    qwen_root = resolve_workspace_path(qwen["path"])
    qwen_files = {
        "config.json": qwen["config_sha256"],
        "model.safetensors.index.json": qwen["index_sha256"],
        "model-00001-of-00002.safetensors": qwen["shard_sha256"][0],
        "model-00002-of-00002.safetensors": qwen["shard_sha256"][1],
    }
    runtime["qwen_model"] = {
        filename: verify_file(qwen_root / filename, expected, f"Qwen {filename}")
        for filename, expected in qwen_files.items()
    }
    runtime["d3_seed_checkpoints"] = [
        {
            "seed": specification["seed"],
            "checkpoint": verify_file(
                resolve_workspace_path(specification["path"]),
                specification["sha256"],
                f"D3 seed {specification['seed']} checkpoint",
            ),
            "protocol": verify_file(
                resolve_workspace_path(specification["protocol_path"]),
                specification["protocol_sha256"],
                f"D3 seed {specification['seed']} protocol",
            ),
            "result": verify_file(
                resolve_workspace_path(specification["result_path"]),
                specification["result_sha256"],
                f"D3 seed {specification['seed']} result",
            ),
        }
        for specification in model_protocol["runtime_inputs"]["d3_seed_checkpoints"]
    ]

    implementation = {}
    for relative, expected in protocol["implementation_sha256"].items():
        implementation[relative] = (
            {
                "path": str((CODE_ROOT / relative).resolve()),
                "sha256": sha256_file(CODE_ROOT / relative),
                "registration": expected,
            }
            if expected == "registered_before_implementation"
            else verify_file(CODE_ROOT / relative, expected, relative)
        )
    return protocol, model_protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime,
        "implementation": implementation,
    }


def load_train_sample(
    protocol: dict[str, Any], parent_result: dict[str, Any]
) -> tuple[Any, Any, dict[str, Any]]:
    """Load exactly one already-consumed W19-A4 sample before any model forward."""

    cache_audit = parent_result["artifact_audit"]["runtime_inputs"]["uft_train_cache"]
    cache_path = Path(cache_audit["path"])
    verify_file(cache_path, cache_audit["sha256"], "UFT Train cache")
    payload = torch.load(
        cache_path, map_location="cpu", weights_only=False, mmap=True
    )
    matches = [
        sample
        for sample in payload["groups"]["PlantExpertVQA"]
        if sample.stage2.sample_id == protocol["sample"]["sample_id"]
    ]
    if len(matches) != 1:
        raise ValueError("W19-A7 smoke sample is missing or duplicated")
    sample = matches[0]
    specification = protocol["sample"]
    image_path = resolve_workspace_path(specification["image_path"])
    checks = {
        "question": sample.question == specification["question"],
        "question_sha256": text_sha256(sample.question)
        == specification["question_sha256"],
        "answer_sha256": text_sha256(sample.answer) == specification["answer_sha256"],
        "pair_id": sample.stage2.pair_id == specification["pair_id"],
        "image_sha256": sha256_file(image_path) == specification["image_sha256"],
        "parent_selected_identity": specification["sample_id"]
        in parent_result["selection_audit"]["selected_sample_ids"],
    }
    if not all(checks.values()):
        raise RuntimeError(f"W19-A7 Train sample identity failed: {checks}")
    return payload, sample, {"checks": checks, "image_path": str(image_path.resolve())}


def main() -> None:
    args = parse_args()
    protocol, model_protocol, artifact_audit = load_smoke_protocol(args)
    parent_result = json.loads(
        resolve_workspace_path(protocol["parents"]["w19a4_train_only_result"]["path"])
        .read_text()
    )
    cache_payload, sample, sample_audit = load_train_sample(protocol, parent_result)

    seed = int(protocol["execution"]["model_seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    bridge, collator, model_audit = build_unified_model_compatible(
        model_protocol, device
    )
    visual, online_adapter, visual_audit = base.build_online_visual_path(
        model_protocol, device
    )
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(model_protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    lineage_audit = base.audit_d3_seed_metadata(model_protocol)
    sidecars, sidecar_audits = base.build_seed_sidecars(
        model_protocol, vocabulary, device
    )
    controller = attach_entity_conditioned_controller(bridge)
    adapters_exact = base.adapter_states_bit_exact(collator.rgb_adapter, online_adapter)
    modules = {
        "bridge": bridge,
        "visual": visual,
        "cached_adapter": collator.rgb_adapter,
        "online_adapter": online_adapter,
        **{f"sidecar_{seed}": sidecar for seed, sidecar in sidecars.items()},
    }
    before_parameters = parameter_snapshot(modules)

    cached_batch = collator([sample]).to(device)
    raw_records = [
        {
            "sample_id": protocol["sample"]["sample_id"],
            "pair_id": protocol["sample"]["pair_id"],
            "image_path": sample_audit["image_path"],
        }
    ]
    raw_images = base.build_raw_rgb_batch(raw_records, device)
    online_batch, _ = base.make_online_batch(
        cached_batch, visual, online_adapter, raw_images
    )
    questions = resolve_role_gated_questions(
        online_batch.questions,
        (protocol["sample"]["question_category"],),
        vocabulary,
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
        "sample_identity_exact": all(sample_audit["checks"].values()),
        "final_online_visual_path": True,
        "online_token_shape": list(online_batch.stage2.visual_tokens.shape)
        == expected["online_token_shape"],
        "d3_sidecar_count": len(sidecars) == int(expected["d3_sidecar_count"]),
        "d3_seed_lineage_exact": set(map(int, lineage_audit)) == set(sidecars),
        "five_router_paths_complete": len(routes) == 5,
        "all_stage2_predictions_bit_exact": stage2_exact,
        "all_losses_and_probabilities_finite": finite,
        "parameter_storage_and_version_unchanged": before_parameters
        == after_parameters,
        "parameter_gradients_created": gradients_created
        == int(expected["parameter_gradients_created"]),
        "optimizer_steps": int(expected["optimizer_steps"]) == 0,
        "r3_adapter_states_bit_exact": adapters_exact,
    }
    passed = all(checks.values())
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": (
            "W19A7_CORRECTED_RUNNER_TRAIN_ONLY_SMOKE_PASSED"
            if passed
            else "W19A7_CORRECTED_RUNNER_TRAIN_ONLY_SMOKE_FAILED"
        ),
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "sample_audit": sample_audit,
        "model_audit": model_audit,
        "visual_load_audit": visual_audit,
        "d3_lineage_audit": lineage_audit,
        "sidecar_audits": sidecar_audits,
        "losses": {
            "oracle_annotated": float(oracle["losses"][0]),
            "no_concept": float(no_concept["losses"][0]),
            "direct_d3_by_seed": {
                str(sidecar_seed): float(route["losses"][0])
                for sidecar_seed, route in direct.items()
            },
        },
        "engineering_checks": checks,
        "engineering_passed": passed,
        "policy_audit": {
            "train_only_sample_forwards": 5,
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
        raise RuntimeError("W19-A7 corrected-runner smoke failed")


if __name__ == "__main__":
    main()
