#!/usr/bin/env python3
"""Locate where wrong-image differences disappear in the frozen W22G bridge."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as functional

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_uft_r2s_strong_baseline_seed import (
    category_slices,
    load_potential_state,
)


EXPECTED_STATUS = "W22I_REPRESENTATION_CHAIN_AUDIT_PREREGISTERED"
REPRESENTATIONS = (
    "raw_visual_pooled",
    "visual_anchor",
    "pooled_query",
    "projected_query_pooled",
    "language_prefix_pooled",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify W22I and load its locked W22H construction contract."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22I protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22I")
    expected_output = resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output.resolve():
        raise ValueError("W22I output differs from preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W22I output: {args.output}")

    parents = {}
    parent_payloads = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        if path.suffix == ".json":
            payload = json.loads(path.read_text())
            parent_payloads[name] = payload
            required_status = specification.get("required_status")
            if required_status is not None and payload.get("status") != required_status:
                raise ValueError(f"W22I parent status differs: {name}")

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
    return protocol, parent_payloads["w22h_protocol"], {
        "protocol": protocol_audit,
        "parents": parents,
        "implementation": implementation,
    }


def verify_inherited_inputs(parent_protocol: dict[str, Any]) -> dict[str, Any]:
    """Recheck every model/data input inherited from the locked W22H protocol."""

    audit = {}
    for name, specification in parent_protocol["runtime_inputs"].items():
        if name == "qwen_model":
            qwen_root = resolve_workspace_path(specification["path"])
            audit[name] = {
                relative: verify_file(qwen_root / relative, expected, f"Qwen {relative}")
                for relative, expected in specification["files"].items()
            }
        else:
            audit[name] = verify_file(
                resolve_workspace_path(specification["path"]),
                specification["sha256"],
                name,
            )
    return audit


def build_candidate(
    protocol: dict[str, Any],
    parent_protocol: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Reconstruct C2 and overlay the exact W22G Train-only checkpoint."""

    model_protocol = {
        **parent_protocol,
        "execution": {"seed": int(protocol["execution"]["seed"])},
        "architecture": {
            **parent_protocol["architecture"],
            "dedicated_question_queries": 4,
        },
    }
    bridge, model_audit = source.build_model(model_protocol, device)
    checkpoint_path = resolve_workspace_path(protocol["parents"]["w22g_checkpoint"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    load_potential_state(bridge, checkpoint["model_state"])
    bridge.requires_grad_(False).eval()
    return bridge, {
        **model_audit,
        "w22g_checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
            "tensor_count": len(checkpoint["model_state"]),
        },
    }


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Pool a variable-length token sequence without using padded positions."""

    weights = mask.to(values.dtype)[:, :, None]
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


def representations(
    bridge: torch.nn.Module,
    batch: Any,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Extract every preregistered stage before the frozen Qwen decoder."""

    stage2_output = bridge.stage2_model(batch.stage2)
    predictions = stage2_output["predictions"]
    language_prefix, prefix_mask = bridge._prepare_visual_prefix(predictions)
    values = {
        "raw_visual_pooled": masked_mean(
            batch.stage2.visual_tokens.float(), batch.stage2.visual_mask
        ),
        "visual_anchor": predictions["visual_anchor"].float(),
        "pooled_query": predictions["pooled_query"].float(),
        "projected_query_pooled": masked_mean(
            predictions["projected_queries"].float(), predictions["query_mask"]
        ),
        "language_prefix_pooled": masked_mean(
            language_prefix.float(), prefix_mask
        ),
    }
    return values, predictions["concept_logits"].float()


def paired_metrics(matched: torch.Tensor, wrong: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Return per-sample cosine similarity and scale-normalized L2 distance."""

    cosine = functional.cosine_similarity(matched, wrong, dim=-1)
    scale = 0.5 * (matched.norm(dim=-1) + wrong.norm(dim=-1))
    relative_l2 = (matched - wrong).norm(dim=-1) / scale.clamp_min(1e-8)
    return cosine.cpu().numpy(), relative_l2.cpu().numpy()


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate representation and concept-change statistics for one group."""

    report = {"sample_count": len(rows), "representations": {}}
    for name in REPRESENTATIONS:
        report["representations"][name] = {
            "mean_cosine": float(np.mean([row[f"{name}_cosine"] for row in rows])),
            "median_cosine": float(np.median([row[f"{name}_cosine"] for row in rows])),
            "mean_relative_l2": float(
                np.mean([row[f"{name}_relative_l2"] for row in rows])
            ),
            "median_relative_l2": float(
                np.median([row[f"{name}_relative_l2"] for row in rows])
            ),
        }
    report["crop_argmax_change_fraction"] = float(
        np.mean([row["crop_argmax_changed"] for row in rows])
    )
    report["disease_argmax_change_fraction"] = float(
        np.mean([row["disease_argmax_changed"] for row in rows])
    )
    return report


def diagnostic_flags(
    detailed: dict[str, Any], parent_protocol: dict[str, Any]
) -> dict[str, Any]:
    """Apply only the bottleneck thresholds frozen in the W22I protocol."""

    representations_report = detailed["representations"]

    def separated(name: str) -> bool:
        values = representations_report[name]
        return values["mean_cosine"] < 0.95 or values["mean_relative_l2"] > 0.10

    def collapsed(name: str) -> bool:
        values = representations_report[name]
        return values["mean_cosine"] >= 0.99 and values["mean_relative_l2"] <= 0.05

    concept_changes = (
        detailed["crop_argmax_change_fraction"] >= 0.20
        or detailed["disease_argmax_change_fraction"] >= 0.20
    )
    w22g_detailed_margin = float(
        parent_protocol["diagnosis"]["w22g_failed_gates"]
        ["detailed_verification_wrong_image"]
    )
    flags = {
        "raw_visual_separated": separated("raw_visual_pooled"),
        "visual_anchor_separated": separated("visual_anchor"),
        "pooled_query_collapsed": collapsed("pooled_query"),
        "projected_query_collapsed": collapsed("projected_query_pooled"),
        "language_prefix_separated": separated("language_prefix_pooled"),
        "language_prefix_collapsed": collapsed("language_prefix_pooled"),
        "concept_changes_materially": concept_changes,
        "w22g_detailed_verification_wrong_margin": w22g_detailed_margin,
    }
    bottlenecks = []
    if collapsed("raw_visual_pooled") and collapsed("visual_anchor"):
        bottlenecks.append("vision_bottleneck")
    if separated("visual_anchor") and (
        collapsed("pooled_query") or collapsed("projected_query_pooled")
    ):
        bottlenecks.append("query_bottleneck")
    if separated("projected_query_pooled") and collapsed("language_prefix_pooled"):
        bottlenecks.append("language_projection_bottleneck")
    if concept_changes and collapsed("language_prefix_pooled"):
        bottlenecks.append("concept_language_disconnect")
    if separated("language_prefix_pooled") and w22g_detailed_margin < 0.005:
        bottlenecks.append("decoder_conditioning_bottleneck")
    flags["bottlenecks"] = bottlenecks
    return flags


def main() -> None:
    args = parse_args()
    protocol, parent_protocol, artifact_audit = load_protocol(args)
    inherited_inputs = verify_inherited_inputs(parent_protocol)
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    payload = load_private_mmap_cache(
        resolve_workspace_path(parent_protocol["runtime_inputs"]["expanded_cache"]["path"])
    )
    cache_audit = source.validate_cache(payload, parent_protocol)
    categories, category_audit = source.source_categories(
        payload,
        resolve_workspace_path(
            parent_protocol["runtime_inputs"]["plant_train_parquet"]["path"]
        ),
    )
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(
            parent_protocol["runtime_inputs"]["concept_vocabulary"]["path"]
        )
    )
    indices = list(payload["partitions"]["internal_validation"])
    matched_loader, _, wrong_loader, donors = source.build_training_streams(
        payload,
        indices,
        categories,
        vocabulary,
        int(protocol["audit"]["micro_batch_size"]),
    )
    device = torch.device("cuda")
    bridge, model_audit = build_candidate(protocol, parent_protocol, device)
    slices = category_slices(vocabulary)
    records = {record["sample_id"]: record for record in payload["records"]}
    rows = []
    with torch.no_grad():
        for matched_batch, wrong_batch in zip(matched_loader, wrong_loader):
            sample_ids = source.raw_ids(matched_batch)
            if sample_ids != source.raw_ids(wrong_batch):
                raise ValueError("W22I intervention batches lost sample alignment")
            matched_batch = matched_batch.to(device)
            wrong_batch = wrong_batch.to(device)
            matched_representations, matched_logits = representations(bridge, matched_batch)
            wrong_representations, wrong_logits = representations(bridge, wrong_batch)
            per_representation = {
                name: paired_metrics(
                    matched_representations[name], wrong_representations[name]
                )
                for name in REPRESENTATIONS
            }
            matched_crop = matched_logits[:, slices["crop"]].argmax(dim=-1)
            wrong_crop = wrong_logits[:, slices["crop"]].argmax(dim=-1)
            matched_disease = matched_logits[:, slices["disease"]].argmax(dim=-1)
            wrong_disease = wrong_logits[:, slices["disease"]].argmax(dim=-1)
            for position, sample_id in enumerate(sample_ids):
                record = records[sample_id]
                row = {
                    "sample_id": sample_id,
                    "dataset": record["dataset"],
                    "task": record["task"],
                    "source_category": categories[sample_id],
                    "crop_argmax_changed": bool(
                        matched_crop[position] != wrong_crop[position]
                    ),
                    "disease_argmax_changed": bool(
                        matched_disease[position] != wrong_disease[position]
                    ),
                }
                for name, (cosines, relative_l2) in per_representation.items():
                    row[f"{name}_cosine"] = float(cosines[position])
                    row[f"{name}_relative_l2"] = float(relative_l2[position])
                rows.append(row)

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source_category"]].append(row)
    by_source_category = {
        name: summarize(selected) for name, selected in sorted(grouped.items())
    }
    overall = summarize(rows)
    detailed = by_source_category[source.DETAILED_VERIFICATION]
    flags = diagnostic_flags(detailed, parent_protocol)
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W22I_REPRESENTATION_CHAIN_AUDIT_COMPLETE",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": {**artifact_audit, "inherited_runtime_inputs": inherited_inputs},
        "cache_audit": cache_audit,
        "category_audit": category_audit,
        "model_audit": model_audit,
        "donor_audit": {
            "pair_count": len(donors),
            "content_distinct": all(
                payload["records"][index]["image_sha256"]
                != payload["records"][donor]["image_sha256"]
                for index, donor in donors.items()
            ),
        },
        "overall": overall,
        "by_source_category": by_source_category,
        "detailed_verification_diagnosis": flags,
        "rows": rows,
        "policy_audit": {
            "safe_train_source_only": True,
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "language_decoder_forwards": 0,
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "new_confirmation_identity_access": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(args.output, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "overall": overall,
                "detailed_verification": detailed,
                "diagnosis": flags,
                "output": str(args.output.resolve()),
                "sha256": sha256_file(args.output),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
