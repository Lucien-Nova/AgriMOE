#!/usr/bin/env python3
"""Audit shared versus identity-specific W22O visual features by task."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as functional

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import audit_uft_r2s_w22i_representation_chain as w22i
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts import train_uft_r2s_w22m_decoder_visual_residual as w22m
from scripts import train_uft_r2s_w22o_multiplicative_visual_residual as w22o
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W22Q_TASK_CENTERED_VISUAL_FEATURE_AUDIT_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify the read-only audit and all immutable parents before model load."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22Q protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22Q")
    expected_output = resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output.resolve():
        raise ValueError("W22Q output differs from preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W22Q output: {args.output}")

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
                raise ValueError(f"W22Q parent status differs: {name}")

    implementation = {
        relative: verify_file(CODE_ROOT / relative, expected, relative)
        for relative, expected in protocol["implementation_sha256"].items()
    }
    return protocol, parent_payloads, {
        "protocol": protocol_audit,
        "parents": parents,
        "implementation": implementation,
    }


def verify_inherited_runtime(w22o_protocol: dict[str, Any]) -> dict[str, Any]:
    """Recheck every data/model file inherited from W22O."""

    audit = {}
    for name, specification in w22o_protocol["runtime_inputs"].items():
        if name == "qwen_model":
            root = resolve_workspace_path(specification["path"])
            audit[name] = {
                relative: verify_file(root / relative, expected, f"Qwen {relative}")
                for relative, expected in specification["files"].items()
            }
        else:
            audit[name] = verify_file(
                resolve_workspace_path(specification["path"]),
                specification["sha256"],
                name,
            )
    return audit


def common_difference_ratio(matched: torch.Tensor, wrong: torch.Tensor) -> np.ndarray:
    """Measure identity-specific difference energy relative to the shared component."""

    common = 0.5 * (matched + wrong)
    difference = 0.5 * (matched - wrong)
    ratio = difference.norm(dim=-1) / common.norm(dim=-1).clamp_min(1e-8)
    return ratio.float().cpu().numpy()


def conditioned_visual_features(
    wrapper: torch.nn.Module,
    visual_summary: torch.Tensor,
    task_ids: torch.Tensor,
    task_mask: torch.Tensor,
) -> torch.Tensor:
    """Reproduce the exact visual×task factor consumed by one W22O residual layer."""

    parameter_dtype = wrapper.output_projection.weight.dtype
    visual = torch.tanh(
        wrapper.visual_projection(wrapper.visual_norm(visual_summary.to(parameter_dtype)))
    )
    task = torch.sigmoid(
        wrapper.task_gate(task_ids.clamp(min=0, max=wrapper.task_gate.num_embeddings - 1))
    )
    task = task * task_mask[:, None].to(task.dtype)
    return (visual * task).float()


def summarize(rows: list[dict[str, Any]], layer_count: int) -> dict[str, Any]:
    """Aggregate original and learned paired-feature statistics for one semantic group."""

    report = {
        "sample_count": len(rows),
        "raw_pooled": {
            "mean_cosine": float(np.mean([row["raw_cosine"] for row in rows])),
            "mean_relative_l2": float(np.mean([row["raw_relative_l2"] for row in rows])),
            "mean_difference_to_common_ratio": float(
                np.mean([row["raw_difference_to_common_ratio"] for row in rows])
            ),
        },
        "conditioned_visual": {},
    }
    per_layer = []
    for layer in range(layer_count):
        layer_report = {
            "decoder_layer_position": layer,
            "mean_cosine": float(
                np.mean([row["layer_cosine"][layer] for row in rows])
            ),
            "mean_relative_l2": float(
                np.mean([row["layer_relative_l2"][layer] for row in rows])
            ),
            "mean_difference_to_common_ratio": float(
                np.mean([row["layer_difference_to_common_ratio"][layer] for row in rows])
            ),
        }
        per_layer.append(layer_report)
    report["conditioned_visual"] = {
        "mean_cosine_across_layers": float(
            np.mean([value["mean_cosine"] for value in per_layer])
        ),
        "mean_relative_l2_across_layers": float(
            np.mean([value["mean_relative_l2"] for value in per_layer])
        ),
        "mean_difference_to_common_ratio_across_layers": float(
            np.mean(
                [value["mean_difference_to_common_ratio"] for value in per_layer]
            )
        ),
        "per_layer": per_layer,
    }
    return report


def main() -> None:
    args = parse_args()
    protocol, parents, artifact_audit = load_protocol(args)
    w22o_protocol = parents["w22o_protocol"]
    inherited_runtime_audit = verify_inherited_runtime(w22o_protocol)

    device = torch.device("cuda")
    bridge, model_audit = w22m.initialize_parent(w22o_protocol, device)
    wrappers = w22o.install_decoder_residuals(bridge, w22o_protocol, device)
    checkpoint_path = resolve_workspace_path(protocol["parents"]["w22o_checkpoint"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    w22m.load_adapter_state(wrappers, checkpoint["adapter_state"])
    bridge.requires_grad_(False).eval()

    cache_path = resolve_workspace_path(w22o_protocol["runtime_inputs"]["expanded_cache"]["path"])
    payload = load_private_mmap_cache(cache_path)
    indices = list(payload["partitions"]["internal_validation"])
    if len(indices) != int(protocol["audit"]["records"]):
        raise ValueError("W22Q internal-validation count differs")
    categories, category_audit = source.source_categories(
        payload,
        resolve_workspace_path(w22o_protocol["runtime_inputs"]["plant_train_parquet"]["path"]),
    )
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(w22o_protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    matched_loader, _, wrong_loader, _ = source.build_training_streams(
        payload,
        indices,
        categories,
        vocabulary,
        int(protocol["audit"]["micro_batch_size"]),
    )
    records = {record["sample_id"]: record for record in payload["records"]}

    rows = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for matched_batch, wrong_batch in zip(matched_loader, wrong_loader):
            sample_ids = source.raw_ids(matched_batch)
            if sample_ids != source.raw_ids(wrong_batch):
                raise ValueError("W22Q paired batches lost identity alignment")
            matched_batch = matched_batch.to(device)
            wrong_batch = wrong_batch.to(device)
            matched_predictions = bridge.stage2_model(matched_batch.stage2)["predictions"]
            wrong_predictions = bridge.stage2_model(wrong_batch.stage2)["predictions"]
            matched_summary = matched_predictions["pooled_query"].float()
            wrong_summary = wrong_predictions["pooled_query"].float()
            raw_cosine, raw_relative_l2 = w22i.paired_metrics(
                matched_summary, wrong_summary
            )
            raw_ratio = common_difference_ratio(matched_summary, wrong_summary)

            layer_metrics = []
            for wrapper in wrappers:
                matched_features = conditioned_visual_features(
                    wrapper,
                    matched_summary,
                    matched_batch.stage2.task_ids,
                    matched_batch.stage2.task_mask,
                )
                wrong_features = conditioned_visual_features(
                    wrapper,
                    wrong_summary,
                    wrong_batch.stage2.task_ids,
                    wrong_batch.stage2.task_mask,
                )
                cosine, relative_l2 = w22i.paired_metrics(
                    matched_features, wrong_features
                )
                layer_metrics.append(
                    (
                        cosine,
                        relative_l2,
                        common_difference_ratio(matched_features, wrong_features),
                    )
                )

            for position, sample_id in enumerate(sample_ids):
                record = records[sample_id]
                rows.append(
                    {
                        "sample_id": sample_id,
                        "task": record["task"],
                        "task_id": int(matched_batch.stage2.task_ids[position].cpu()),
                        "source_category": categories[sample_id],
                        "raw_cosine": float(raw_cosine[position]),
                        "raw_relative_l2": float(raw_relative_l2[position]),
                        "raw_difference_to_common_ratio": float(raw_ratio[position]),
                        "layer_cosine": [
                            float(values[0][position]) for values in layer_metrics
                        ],
                        "layer_relative_l2": [
                            float(values[1][position]) for values in layer_metrics
                        ],
                        "layer_difference_to_common_ratio": [
                            float(values[2][position]) for values in layer_metrics
                        ],
                    }
                )

    by_task_rows = defaultdict(list)
    by_category_rows = defaultdict(list)
    for row in rows:
        by_task_rows[row["task"]].append(row)
        by_category_rows[row["source_category"]].append(row)
    layer_count = len(wrappers)
    overall = summarize(rows, layer_count)
    by_task = {
        key: summarize(values, layer_count) for key, values in sorted(by_task_rows.items())
    }
    by_category = {
        key: summarize(values, layer_count)
        for key, values in sorted(by_category_rows.items())
    }

    detailed = by_category[source.DETAILED_VERIFICATION]
    detailed_features = detailed["conditioned_visual"]
    thresholds = protocol["decision_thresholds"]
    identity_signal_present = (
        detailed["raw_pooled"]["mean_relative_l2"]
        >= float(thresholds["minimum_raw_relative_l2"])
    )
    learned_projection_preserves_identity = (
        detailed_features["mean_relative_l2_across_layers"]
        >= float(thresholds["minimum_conditioned_relative_l2"])
    )
    common_component_dominated = (
        detailed_features["mean_difference_to_common_ratio_across_layers"]
        <= float(thresholds["maximum_difference_to_common_ratio"])
    )
    gain_result = parents["w22p_result"]["gain_validations"]
    gain_conflict = (
        gain_result["gain_1"]["gate_values"]["diagnostic_reasoning_wrong_image"]
        >= float(thresholds["causal_gate"])
        and gain_result["gain_4"]["gate_values"]["diagnostic_reasoning_wrong_image"]
        < float(thresholds["causal_gate"])
        and gain_result["gain_4"]["gate_values"]["detailed_verification_wrong_image"]
        >= float(thresholds["causal_gate"])
    )
    task_selective_gain_authorized = all(
        (
            identity_signal_present,
            learned_projection_preserves_identity,
            common_component_dominated,
            gain_conflict,
        )
    )

    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W22Q_TASK_CENTERED_VISUAL_FEATURE_AUDIT_COMPLETE",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256_file(args.protocol),
        "artifact_audit": artifact_audit,
        "inherited_runtime_audit": inherited_runtime_audit,
        "model_audit": model_audit,
        "category_audit": category_audit,
        "overall": overall,
        "by_task": by_task,
        "by_source_category": by_category,
        "decision": {
            "identity_signal_present": identity_signal_present,
            "learned_projection_preserves_identity": learned_projection_preserves_identity,
            "common_component_dominated": common_component_dominated,
            "global_gain_task_conflict_confirmed": gain_conflict,
            "task_selective_gain_candidate_authorized": task_selective_gain_authorized,
            "next_action": (
                "Evaluate a deterministic task-4 gain 4 and all-other-task gain 1 transform."
                if task_selective_gain_authorized
                else "Do not build a gain candidate; train a task-centered identity-high-pass projection."
            ),
        },
        "rows": rows,
        "policy_audit": {
            "safe_internal_validation_only": True,
            "qwen_decoder_forwards": 0,
            "optimizer_steps": 0,
            "gradient_updates": 0,
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "new_confirmation_identity_access": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(args.output, result)
    print(json.dumps({"status": result["status"], "decision": result["decision"]}, indent=2))


if __name__ == "__main__":
    main()
