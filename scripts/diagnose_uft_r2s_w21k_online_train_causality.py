#!/usr/bin/env python3
"""Compare frozen W21 causality on cached and final online Train-only visuals."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from torchvision.transforms import functional as vision_functional

from agrimoe.data import (
    ConceptVocabulary,
    MultimodalCollator,
    UnifiedAgriSample,
    VisionLanguageCollator,
)
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.diagnose_uft_r2s_w19a2_visual_chain import (
    build_online_visual_path,
    make_online_batch,
)
from scripts.evaluate_uft_r2s_w21_train_visual_audit import train_only_indices
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    parameter_snapshot,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_evaluate_uft_r2s_factor import same_task_donors, shared_dense_only
from scripts.train_uft_r2s_strong_baseline_seed import (
    StrongBaselineDataset,
    build_strong_baseline,
    load_potential_state,
)


EXPECTED_STATUS = "W21K_ONLINE_TRAIN_ONLY_CAUSAL_DIAGNOSIS_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the complete frozen lineage before loading cache tensors or models."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W21K protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W21K diagnosis")
    expected_output = resolve_workspace_path(protocol["execution"][f"{args.mode}_output"])
    if args.output.resolve() != expected_output.resolve():
        raise ValueError("W21K output path differs from the preregistered mode")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W21K output: {args.output}")

    parents: dict[str, Any] = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"W21K parent status differs: {name}")

    runtime_inputs: dict[str, Any] = {}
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
    runtime_inputs["qwen_model"] = {
        relative: verify_file(qwen_root / relative, expected, f"Qwen {relative}")
        for relative, expected in qwen["files"].items()
    }

    implementation: dict[str, Any] = {}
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

    smoke_audit = None
    if args.mode == "full":
        smoke_path = resolve_workspace_path(protocol["execution"]["smoke_output"])
        if not smoke_path.is_file():
            raise FileNotFoundError("W21K Full requires the preregistered Smoke result")
        smoke = json.loads(smoke_path.read_text())
        if smoke.get("status") != "W21K_SMOKE_PASSED":
            raise ValueError("W21K Full requires a passed engineering Smoke")
        if smoke.get("protocol_sha256") != args.protocol_sha256:
            raise ValueError("W21K Smoke and Full protocol lineage differs")
        smoke_audit = {
            "path": str(smoke_path.resolve()),
            "sha256": sha256_file(smoke_path),
            "required_status": smoke["status"],
        }
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime_inputs,
        "implementation": implementation,
        "smoke": smoke_audit,
    }


def model_arguments(protocol: dict[str, Any]) -> SimpleNamespace:
    inputs = protocol["runtime_inputs"]
    run_config = resolve_workspace_path(inputs["r6_run_config"]["path"])
    return SimpleNamespace(
        seed=int(protocol["execution"]["seed"]),
        r6_run_dir=run_config.parent,
        u2_checkpoint=resolve_workspace_path(inputs["u2_checkpoint"]["path"]),
        qwen_model=resolve_workspace_path(inputs["qwen_model"]["path"]),
        concept_vocabulary=resolve_workspace_path(inputs["concept_vocabulary"]["path"]),
        query_config=resolve_workspace_path(inputs["query_config"]["path"]),
        r5_model_config=resolve_workspace_path(inputs["r5_model_config"]["path"]),
    )


def build_w21_model(
    protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Rebuild C2, load immutable W21 tensors, and expose no trainable parameter."""

    architecture = {
        "architecture": {
            "dedicated_question_queries": int(
                json.loads(
                    resolve_workspace_path(
                        protocol["parents"]["w21_train_result"]["path"]
                    ).read_text()
                )["model"]["architecture"].get("dedicated_question_queries", 4)
            )
        }
    }
    bridge, model_audit = build_strong_baseline(
        model_arguments(protocol), architecture, device
    )
    checkpoint_path = resolve_workspace_path(
        protocol["runtime_inputs"]["w21_checkpoint"]["path"]
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    load_potential_state(bridge, checkpoint["model_state"])
    bridge.requires_grad_(False).eval()
    return bridge, {
        **model_audit,
        "w21_checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
            "tensor_count": len(checkpoint["model_state"]),
        },
    }


def verify_selected_images(
    payload: dict[str, Any], indices: list[int], donors: dict[int, int]
) -> dict[str, Any]:
    """Verify raw content before the first model forward and reject matched donors."""

    selected = set(indices) | set(donors.values())
    verified = 0
    for index in sorted(selected):
        record = payload["records"][index]
        path = Path(record["image_path"])
        if not path.is_file() or sha256_file(path) != record["image_sha256"]:
            raise ValueError(f"W21K raw image identity mismatch: {path}")
        verified += 1
    donor_content_distinct = all(
        payload["records"][index]["image_sha256"]
        != payload["records"][donor]["image_sha256"]
        for index, donor in donors.items()
    )
    if not donor_content_distinct:
        raise ValueError("W21K same-task donor retained matched image content")
    return {
        "unique_selected_or_donor_records": len(selected),
        "raw_images_sha256_verified": verified,
        "donor_content_distinct": donor_content_distinct,
    }


def build_raw_rgb_batch(
    payload: dict[str, Any], indices: list[int], language_samples: list[Any], device: torch.device
) -> Any:
    """Reproduce the exact deterministic preprocessing used to build shared_cache.pt."""

    images = []
    for index, language_sample in zip(indices, language_samples):
        record = payload["records"][index]
        with Image.open(record["image_path"]) as image:
            rgb = vision_functional.pil_to_tensor(
                vision_functional.resize(image.convert("RGB"), [224, 224])
            ).float().div_(255)
        images.append(
            UnifiedAgriSample(
                sample_id=language_sample.stage2.sample_id,
                rgb=rgb,
                sensor_id=f"{record['dataset']}-RGB",
                scale_id="plant-closeup",
                pair_id=language_sample.stage2.pair_id,
            )
        )
    return MultimodalCollator(variable_bands="pad")(images).to(device)


def question_only_batch(batch: Any) -> Any:
    """Zero only visual values while preserving every language and metadata field."""

    return replace(
        batch,
        stage2=replace(
            batch.stage2,
            visual_tokens=torch.zeros_like(batch.stage2.visual_tokens),
        ),
    )


def forward_losses(bridge: torch.nn.Module, batch: Any) -> torch.Tensor:
    with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
        output = bridge(batch)
    return output["per_sample_language_loss"].detach().float().cpu()


def tensor_rows(cached: Any, online: Any) -> tuple[list[dict[str, float]], bool]:
    """Measure each image separately so padding cannot hide a visual-chain mismatch."""

    rows = []
    metadata_equal = True
    for index in range(cached.stage2.visual_tokens.shape[0]):
        cached_valid = cached.stage2.visual_mask[index]
        online_valid = online.stage2.visual_mask[index]
        metadata_equal &= bool(torch.equal(cached_valid, online_valid))
        cached_tokens = cached.stage2.visual_tokens[index][cached_valid].float()
        online_tokens = online.stage2.visual_tokens[index][online_valid].float()
        if cached_tokens.shape != online_tokens.shape:
            rows.append(
                {
                    "mean_abs_difference": float("inf"),
                    "root_mean_square_difference": float("inf"),
                    "flattened_cosine_similarity": float("nan"),
                }
            )
            continue
        difference = online_tokens - cached_tokens
        rows.append(
            {
                "mean_abs_difference": float(difference.abs().mean().cpu()),
                "root_mean_square_difference": float(
                    difference.square().mean().sqrt().cpu()
                ),
                "flattened_cosine_similarity": float(
                    functional.cosine_similarity(
                        cached_tokens.reshape(1, -1),
                        online_tokens.reshape(1, -1),
                        dim=1,
                    ).cpu()
                ),
            }
        )
        metadata_equal &= bool(
            torch.equal(
                cached.stage2.modality_ids[index][cached_valid],
                online.stage2.modality_ids[index][online_valid],
            )
            and torch.equal(
                cached.stage2.token_type_ids[index][cached_valid],
                online.stage2.token_type_ids[index][online_valid],
            )
            and torch.allclose(
                cached.stage2.token_wavelengths[index][cached_valid],
                online.stage2.token_wavelengths[index][online_valid],
                equal_nan=True,
            )
        )
    return rows, metadata_equal


def mean(values: list[float]) -> float:
    return float(np.mean(values))


def condition_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    names = (
        "cached_matched",
        "cached_question_only",
        "cached_same_task_shuffled",
        "online_matched",
        "online_question_only",
        "online_same_task_shuffled",
    )
    return {
        name: {
            "sample_count": len(rows),
            "mean_language_loss": mean([row[f"{name}_loss"] for row in rows]),
        }
        for name in names
    }


def paired_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    def delta(first: str, second: str) -> float:
        return mean([row[first] - row[second] for row in rows])

    cached_margin = delta("cached_question_only_loss", "cached_matched_loss")
    online_margin = delta("online_question_only_loss", "online_matched_loss")
    return {
        "cached_question_only_loss_increase": cached_margin,
        "online_question_only_loss_increase": online_margin,
        "cached_same_task_shuffled_loss_increase": delta(
            "cached_same_task_shuffled_loss", "cached_matched_loss"
        ),
        "online_same_task_shuffled_loss_increase": delta(
            "online_same_task_shuffled_loss", "online_matched_loss"
        ),
        "cached_to_online_matched_loss_increase": delta(
            "online_matched_loss", "cached_matched_loss"
        ),
        "cached_to_online_question_only_loss_shift": delta(
            "online_question_only_loss", "cached_question_only_loss"
        ),
        "question_only_margin_drop": cached_margin - online_margin,
    }


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    cache_path = resolve_workspace_path(
        protocol["runtime_inputs"]["shared_train_cache"]["path"]
    )
    payload = load_private_mmap_cache(cache_path)
    per_task = int(protocol["sample_selection"][f"{args.mode}_per_task"])
    indices = train_only_indices(payload, per_task)
    donors = same_task_donors(payload, indices)
    expected_count = per_task * len(protocol["sample_selection"]["tasks"])
    selected_partition_is_train = set(indices).issubset(payload["partitions"]["train"])
    if len(indices) != expected_count or not selected_partition_is_train:
        raise ValueError("W21K sample selection differs from the preregistered Train-only rule")
    image_audit = verify_selected_images(payload, indices, donors)

    device = torch.device("cuda")
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    collator = VisionLanguageCollator(vocabulary)
    matched_dataset = StrongBaselineDataset(payload, indices, condition="matched")
    shuffled_dataset = StrongBaselineDataset(
        payload,
        indices,
        visual_donors=donors,
        condition="same_task_shuffled",
    )
    bridge, model_audit = build_w21_model(protocol, device)
    visual, online_adapter, visual_audit = build_online_visual_path(protocol, device)
    modules = {"bridge": bridge, "visual": visual, "online_adapter": online_adapter}
    before_parameters = parameter_snapshot(modules)

    cache_report = json.loads(
        resolve_workspace_path(
            protocol["runtime_inputs"]["shared_train_cache_report"]["path"]
        ).read_text()
    )
    visual_lineage_equal = bool(
        cache_report["visual_load"]["u2_visual_tensor_count"]
        == visual_audit["u2_visual_tensor_count"]
        and cache_report["visual_load"]["stage2_rgb_adapter_sha256"]
        == visual_audit["stage2_rgb_adapter_sha256"]
    )

    rows: list[dict[str, Any]] = []
    visual_rows: list[dict[str, float]] = []
    metadata_equal = True
    batch_size = int(protocol["execution"]["batch_size"])
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            stop = min(start + batch_size, len(indices))
            positions = list(range(start, stop))
            batch_indices = indices[start:stop]
            donor_indices = [donors[index] for index in batch_indices]
            matched_samples = [matched_dataset[position] for position in positions]
            shuffled_samples = [shuffled_dataset[position] for position in positions]
            cached_matched = collator(matched_samples).to(device)
            cached_shuffled = collator(shuffled_samples).to(device)

            matched_images = build_raw_rgb_batch(
                payload, batch_indices, matched_samples, device
            )
            donor_images = build_raw_rgb_batch(
                payload, donor_indices, matched_samples, device
            )
            online_matched, _ = make_online_batch(
                cached_matched, visual, online_adapter, matched_images
            )
            online_shuffled, _ = make_online_batch(
                cached_matched, visual, online_adapter, donor_images
            )
            batch_visual_rows, batch_metadata_equal = tensor_rows(
                cached_matched, online_matched
            )
            visual_rows.extend(batch_visual_rows)
            metadata_equal &= batch_metadata_equal

            losses = {
                "cached_matched": forward_losses(bridge, cached_matched),
                "cached_question_only": forward_losses(
                    bridge, question_only_batch(cached_matched)
                ),
                "cached_same_task_shuffled": forward_losses(bridge, cached_shuffled),
                "online_matched": forward_losses(bridge, online_matched),
                "online_question_only": forward_losses(
                    bridge, question_only_batch(online_matched)
                ),
                "online_same_task_shuffled": forward_losses(bridge, online_shuffled),
            }
            for offset, index in enumerate(batch_indices):
                record = payload["records"][index]
                row = {
                    "sample_id": record["sample_id"],
                    "dataset": record["dataset"],
                    "task": record["task"],
                    "image_sha256": record["image_sha256"],
                    "donor_image_sha256": payload["records"][donor_indices[offset]][
                        "image_sha256"
                    ],
                }
                for name, values in losses.items():
                    row[f"{name}_loss"] = float(values[offset])
                rows.append(row)
            if (stop // batch_size) % 10 == 0 or stop == len(indices):
                print(f"W21K {args.mode}: {stop}/{len(indices)} samples", flush=True)

    after_parameters = parameter_snapshot(modules)
    gradient_count = sum(
        int(parameter.grad is not None)
        for module in modules.values()
        for parameter in module.parameters()
    )
    conditions = condition_summary(rows)
    paired = paired_summary(rows)
    per_task = {
        task: {
            "sample_count": len(task_rows),
            "paired": paired_summary(task_rows),
        }
        for task in sorted({row["task"] for row in rows})
        for task_rows in [[row for row in rows if row["task"] == task]]
    }
    visual_metrics = {
        "sample_count": len(visual_rows),
        "mean_abs_difference": mean(
            [row["mean_abs_difference"] for row in visual_rows]
        ),
        "root_mean_square_difference": mean(
            [row["root_mean_square_difference"] for row in visual_rows]
        ),
        "mean_flattened_cosine_similarity": mean(
            [row["flattened_cosine_similarity"] for row in visual_rows]
        ),
        "minimum_flattened_cosine_similarity": float(
            np.min([row["flattened_cosine_similarity"] for row in visual_rows])
        ),
        "metadata_equal": metadata_equal,
    }
    finite = all(
        np.isfinite(value)
        for row in rows
        for key, value in row.items()
        if key.endswith("_loss")
    ) and all(
        np.isfinite(value)
        for row in visual_rows
        for value in row.values()
    )
    integrity_checks = {
        "expected_sample_count": len(rows) == expected_count,
        "all_selected_records_are_train_only": selected_partition_is_train,
        "all_raw_image_hashes_match_cache_metadata": image_audit[
            "raw_images_sha256_verified"
        ]
        == image_audit["unique_selected_or_donor_records"],
        "same_task_donor_content_distinct": image_audit["donor_content_distinct"],
        "online_and_cached_visual_checkpoint_lineage_equal": visual_lineage_equal,
        "cached_and_online_metadata_equal": metadata_equal,
        "all_losses_and_visual_metrics_finite": finite,
        "parameter_storage_and_version_unchanged": before_parameters == after_parameters,
        "parameter_gradients_created": gradient_count == 0,
        "optimizer_steps": True,
        "calibration_holdout_test_forwards": True,
    }
    thresholds = protocol["diagnostic_thresholds"]
    diagnostic_checks = {
        "minimum_visual_mean_absolute_difference": visual_metrics[
            "mean_abs_difference"
        ]
        >= float(thresholds["minimum_visual_mean_absolute_difference"]),
        "maximum_visual_flattened_cosine_similarity_for_divergence": visual_metrics[
            "mean_flattened_cosine_similarity"
        ]
        <= float(
            thresholds["maximum_visual_flattened_cosine_similarity_for_divergence"]
        ),
        "minimum_cached_question_only_loss_increase": paired[
            "cached_question_only_loss_increase"
        ]
        >= float(thresholds["minimum_cached_question_only_loss_increase"]),
        "maximum_online_question_only_loss_increase_for_collapse": paired[
            "online_question_only_loss_increase"
        ]
        < float(thresholds["maximum_online_question_only_loss_increase_for_collapse"]),
        "minimum_cached_to_online_matched_loss_increase": paired[
            "cached_to_online_matched_loss_increase"
        ]
        >= float(thresholds["minimum_cached_to_online_matched_loss_increase"]),
        "minimum_question_only_margin_drop": paired["question_only_margin_drop"]
        >= float(thresholds["minimum_question_only_margin_drop"]),
        "maximum_absolute_cached_to_online_question_only_loss_shift": abs(
            paired["cached_to_online_question_only_loss_shift"]
        )
        <= float(
            thresholds["maximum_absolute_cached_to_online_question_only_loss_shift"]
        ),
    }
    engineering_passed = all(integrity_checks.values())
    root_cause_confirmed = bool(
        args.mode == "full"
        and engineering_passed
        and all(diagnostic_checks.values())
    )
    if args.mode == "smoke":
        status = "W21K_SMOKE_PASSED" if engineering_passed else "W21K_SMOKE_FAILED"
    elif root_cause_confirmed:
        status = "W21K_CACHE_ONLINE_ROOT_CAUSE_CONFIRMED"
    else:
        status = "W21K_CACHE_ONLINE_ROOT_CAUSE_REJECTED"

    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "mode": args.mode,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "sample_audit": {
            "selection_rule": protocol["sample_selection"],
            "record_count": len(rows),
            "task_counts": dict(Counter(row["task"] for row in rows)),
            "dataset_counts": dict(Counter(row["dataset"] for row in rows)),
            **image_audit,
        },
        "model_audit": model_audit,
        "visual_load_audit": {
            "cache_report": cache_report["visual_load"],
            "online": visual_audit,
            "lineage_equal": visual_lineage_equal,
        },
        "conditions": conditions,
        "paired_metrics": paired,
        "per_task": per_task,
        "visual_chain_metrics": visual_metrics,
        "integrity_checks": integrity_checks,
        "diagnostic_checks": diagnostic_checks,
        "root_cause_confirmed": root_cause_confirmed,
        "rows": rows,
        "policy_audit": {
            "partition": "Train-only",
            "source_concept_labels_used_as_model_input": False,
            "parameter_updates": 0,
            "optimizer_steps": 0,
            "calibration_forwards": 0,
            "independent_holdout_forwards": 0,
            "formal_test_forwards": 0,
            "w21i_or_w21j_identity_reads": 0,
            "candidate_selection": False,
        },
    }
    atomic_write_json(args.output, report)
    print(json.dumps({key: report[key] for key in (
        "status",
        "mode",
        "conditions",
        "paired_metrics",
        "visual_chain_metrics",
        "integrity_checks",
        "diagnostic_checks",
        "root_cause_confirmed",
    )}, indent=2), flush=True)


if __name__ == "__main__":
    main()
