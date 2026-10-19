#!/usr/bin/env python3
"""Audit M0-M4 Stage 3 topology fairness on one real Revision 3 batch."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)

try:
    from scripts.train_stage3_moe_acceptance import (
        audit_revision3_adapter_overlay,
        build_bridge,
        load_moe_config,
    )
except ModuleNotFoundError:
    from train_stage3_moe_acceptance import (
        audit_revision3_adapter_overlay,
        build_bridge,
        load_moe_config,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage2-sha256", required=True)
    parser.add_argument("--stage2-cache", type=Path, required=True)
    parser.add_argument("--expected-cache-sha256", required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--model-configs", type=Path, nargs=5, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def module_subset_sha256(module: torch.nn.Module, prefixes: tuple[str, ...]) -> str:
    """Hash sparse trainable initialization independently of non-MoE parent weights."""

    digest = hashlib.sha256()
    selected = 0
    for name, tensor in sorted(module.state_dict().items()):
        if not any(prefix in name for prefix in prefixes):
            continue
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
        selected += 1
    if not selected:
        raise ValueError("no sparse tensors matched the requested prefixes")
    return digest.hexdigest()


def gradient_group_audit(
    model: torch.nn.Module,
    sparse: bool,
    semantic_conditions_enabled: bool,
) -> dict[str, Any]:
    """Require finite gradients in every trainable mechanism exercised by one real batch."""

    groups = {
        "query_bridge": [],
        "qwen_lora": [],
        "router": [],
        "condition_encoder": [],
        "specialists": [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.grad is None:
            continue
        if ".mlp.router." in name:
            group = "router"
        elif ".mlp.condition_encoder." in name:
            group = "condition_encoder"
        elif ".mlp.specialists." in name:
            group = "specialists"
        elif name.startswith("language_model"):
            group = "qwen_lora"
        else:
            group = "query_bridge"
        groups[group].append(parameter.grad.detach())
    audit = {
        name: {
            "tensor_count": len(gradients),
            "all_finite": all(bool(torch.isfinite(value).all()) for value in gradients),
            "nonzero_tensor_count": sum(bool(value.abs().max() > 0) for value in gradients),
        }
        for name, gradients in groups.items()
    }
    required = ("query_bridge", "qwen_lora") + (
        ("router", "specialists") if sparse else ()
    )
    if semantic_conditions_enabled:
        required += ("condition_encoder",)
    audit["required_groups_pass"] = all(
        audit[name]["tensor_count"] > 0
        and audit[name]["all_finite"]
        and audit[name]["nonzero_tensor_count"] > 0
        for name in required
    )
    return audit


def sparse_parameter_audit(model: torch.nn.Module) -> dict[str, Any]:
    controller = model.moe_controller
    if controller is None:
        return {
            "moe_layer_indices": [],
            "shared_dense_parameter_count": 0,
            "specialist_parameter_count": 0,
            "active_specialist_parameter_count_per_token": 0,
        }
    shared = sum(
        parameter.numel()
        for layer in controller.layers
        for parameter in layer.shared_expert.parameters()
    )
    specialist_per_layer = [
        [
            sum(parameter.numel() for parameter in expert.parameters())
            for expert in layer.specialists
        ]
        for layer in controller.layers
    ]
    if len({tuple(values) for values in specialist_per_layer}) != 1:
        raise ValueError("specialist parameter shapes differ across replaced layers")
    one_specialist = specialist_per_layer[0][0]
    if any(value != one_specialist for values in specialist_per_layer for value in values):
        raise ValueError("specialists do not share one fixed parameter budget")
    top_k = controller.layers[0].config.top_k
    return {
        "moe_layer_indices": list(controller.layer_indices),
        "shared_dense_parameter_count": shared,
        "specialist_parameter_count": sum(sum(values) for values in specialist_per_layer),
        "one_specialist_parameter_count_per_layer": one_specialist,
        "active_specialist_parameter_count_per_token": (
            len(controller.layers) * top_k * one_specialist
        ),
        "top_k": top_k,
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite architecture preflight: {args.output}")
    observed_cache_sha = sha256_file(args.stage2_cache)
    if observed_cache_sha != args.expected_cache_sha256:
        raise ValueError("Stage 3 architecture preflight cache SHA mismatch")
    checkpoint = load_revision3_checkpoint_state(
        args.stage2_checkpoint,
        expected_sha256=args.expected_stage2_sha256,
    )
    # The frozen Stage 3 builder expects these canonical transfer argument names.
    args.stage2_trainable_checkpoint = args.stage2_checkpoint
    args.stage2_checkpoint_format = "revision3"
    cache = torch.load(args.stage2_cache, map_location="cpu", weights_only=False)
    if len(cache.get("train", ())) != 24_000 or len(cache.get("val", ())) != 2_400:
        raise ValueError("architecture preflight requires the locked full Stage 2A cache")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    adapter = build_frozen_revision3_rgb_adapter(checkpoint, bottleneck_dim=128)
    collator = Revision3VisionLanguageCollator(vocabulary, adapter)
    sample = cache["train"][0]
    adapter_audit = audit_revision3_adapter_overlay(sample, vocabulary, collator)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("formal architecture preflight requires CUDA")
    batch = collator([sample]).to(device)

    records = []
    sparse_initialization_hashes = []
    for config_path in args.model_configs:
        config_document = json.loads(config_path.read_text())
        mode, moe_payload = load_moe_config(config_path, vocabulary.size)
        torch.manual_seed(args.seed)
        torch.cuda.reset_peak_memory_stats(device)
        bridge, transfer_audit = build_bridge(
            args,
            vocabulary,
            moe_payload,
            device,
            revision3_checkpoint=checkpoint,
        )
        sparse = bridge.moe_controller is not None
        sparse_hash = None
        if sparse:
            sparse_hash = module_subset_sha256(
                bridge,
                (".mlp.router.", ".mlp.condition_encoder.", ".mlp.specialists."),
            )
            sparse_initialization_hashes.append(sparse_hash)
        bridge.train()
        optimizer = torch.optim.SGD(
            [parameter for parameter in bridge.parameters() if parameter.requires_grad],
            lr=1e-3,
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            first_output = bridge(batch)
        first_output["loss"].backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        # Uniform zero Router logits intentionally delay condition-encoder gradients by one step.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            second_output = bridge(batch)
        second_output["loss"].backward()
        semantic_conditions_enabled = sparse and bool(
            moe_payload.get("use_task_condition")
            or moe_payload.get("use_concept_condition")
            or moe_payload.get("use_modality_condition")
        )
        gradient_audit = gradient_group_audit(
            bridge,
            sparse,
            semantic_conditions_enabled,
        )
        parameter_audit = sparse_parameter_audit(bridge)
        record = {
            "model_id": config_document["model_id"],
            "mode": mode,
            "config": str(config_path.resolve()),
            "config_sha256": sha256_file(config_path),
            "router_family": config_document.get("router_family", "dense"),
            "total_parameter_count": sum(parameter.numel() for parameter in bridge.parameters()),
            "trainable_parameter_count": sum(
                parameter.numel() for parameter in bridge.parameters() if parameter.requires_grad
            ),
            "first_forward_loss": float(first_output["loss"].detach()),
            "second_forward_loss": float(second_output["loss"].detach()),
            "forward_loss_finite": all(
                math.isfinite(float(output["loss"].detach()))
                for output in (first_output, second_output)
            ),
            "semantic_conditions_enabled": semantic_conditions_enabled,
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
            "sparse_initialization_sha256": sparse_hash,
            "gradient_audit": gradient_audit,
            "parameter_audit": parameter_audit,
            "stage2_transfer": transfer_audit,
        }
        records.append(record)
        del first_output, second_output, optimizer, bridge
        gc.collect()
        torch.cuda.empty_cache()

    by_id = {record["model_id"]: record for record in records}
    sparse_records = [by_id[model_id] for model_id in ("M1", "M2", "M3", "M4")]
    checks = {
        "all_models_executed": set(by_id) == {"M0", "M1", "M2", "M3", "M4"},
        "all_parent_transfers_exact": all(
            record["stage2_transfer"]["exact_trainable_tensor_set"] for record in records
        ),
        "all_forward_losses_finite": all(record["forward_loss_finite"] for record in records),
        "all_required_gradient_groups_pass": all(
            record["gradient_audit"]["required_groups_pass"] for record in records
        ),
        "all_sparse_topologies_replace_layers_24_to_35": all(
            record["parameter_audit"]["moe_layer_indices"] == list(range(24, 36))
            for record in sparse_records
        ),
        "m1_to_m4_total_parameters_equal": len(
            {record["total_parameter_count"] for record in sparse_records}
        )
        == 1,
        "m1_to_m4_trainable_parameters_equal": len(
            {record["trainable_parameter_count"] for record in sparse_records}
        )
        == 1,
        "m1_to_m4_sparse_initialization_equal": len(set(sparse_initialization_hashes)) == 1,
        "m2_to_m4_active_specialist_parameters_equal": len(
            {
                by_id[model_id]["parameter_audit"][
                    "active_specialist_parameter_count_per_token"
                ]
                for model_id in ("M2", "M3", "M4")
            }
        )
        == 1,
        "m1_uses_top1": by_id["M1"]["parameter_audit"]["top_k"] == 1,
        "m2_to_m4_use_top2": all(
            by_id[model_id]["parameter_audit"]["top_k"] == 2
            for model_id in ("M2", "M3", "M4")
        ),
        "rgb_overlay_and_spectral_bypass_pass": adapter_audit["rgb_changed"]
        and adapter_audit["synthetic_spectral_exact_identity"],
    }
    report = {
        "format_version": 1,
        "stage": "Stage 3 formal M0-M4 architecture preflight",
        "passed": all(checks.values()),
        "checks": checks,
        "seed": args.seed,
        "parent_checkpoint": checkpoint.audit,
        "cache": {"path": str(args.stage2_cache.resolve()), "sha256": observed_cache_sha},
        "rgb_adapter_audit": adapter_audit,
        "models": records,
        "sealed_test_consumed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise RuntimeError(f"Stage 3 formal architecture preflight failed: {checks}")


if __name__ == "__main__":
    main()
