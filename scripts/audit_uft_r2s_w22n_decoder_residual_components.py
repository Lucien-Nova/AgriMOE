#!/usr/bin/env python3
"""Audit whether W22M uses visual summaries or decoder/task shortcuts."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Iterator

import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts import train_uft_r2s_w22m_decoder_visual_residual as w22m
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W22N_DECODER_VISUAL_RESIDUAL_COMPONENT_AUDIT_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify the audit and immutable W22M artifacts before model construction."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22N protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22N")
    expected_output = resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output.resolve():
        raise ValueError("W22N output differs from the preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W22N output: {args.output}")

    parents = {}
    parent_payloads = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        if path.suffix == ".json":
            payload = json.loads(path.read_text())
            parent_payloads[name] = payload
            required = specification.get("required_status")
            if required is not None and payload.get("status") != required:
                raise ValueError(f"W22N parent status differs: {name}")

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
    return protocol, parent_payloads, {
        "protocol": protocol_audit,
        "parents": parents,
        "implementation": implementation,
    }


@contextmanager
def disabled_adapter_output(wrappers: list[torch.nn.Module]) -> Iterator[None]:
    """Temporarily recover the exact W22G FFN output without changing the checkpoint."""

    original = [wrapper.output_projection.weight.detach().clone() for wrapper in wrappers]
    with torch.no_grad():
        for wrapper in wrappers:
            wrapper.output_projection.weight.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for wrapper, weight in zip(wrappers, original):
                wrapper.output_projection.weight.copy_(weight)


def condition_report(
    matched_rows: list[dict[str, Any]],
    wrong_rows: list[dict[str, Any]],
    categories: dict[str, str],
) -> dict[str, Any]:
    """Aggregate overall and source-category paired wrong-image margins."""

    if [row["sample_id"] for row in matched_rows] != [
        row["sample_id"] for row in wrong_rows
    ]:
        raise ValueError("W22N matched and wrong-image identities differ")
    rows = []
    for matched, wrong in zip(matched_rows, wrong_rows):
        rows.append(
            {
                "sample_id": matched["sample_id"],
                "dataset": matched["dataset"],
                "task": matched["task"],
                "source_category": categories[matched["sample_id"]],
                "matched_loss": matched["loss"],
                "question_only_loss": matched["loss"],
                "same_task_shuffled_loss": wrong["loss"],
            }
        )
    overall = source.metric_report(rows)
    by_category = source.grouped_reports(rows, lambda row: row["source_category"])
    return {
        "overall": overall,
        "detailed_verification": by_category[source.DETAILED_VERIFICATION],
        "visual_attribute_grounding": by_category[source.VISUAL_ATTRIBUTE],
    }


def main() -> None:
    args = parse_args()
    protocol, parents, artifact_audit = load_protocol(args)
    w22m_protocol = parents["w22m_protocol"]
    device = torch.device("cuda")
    bridge, model_audit = w22m.initialize_parent(w22m_protocol, device)
    wrappers = w22m.install_decoder_residuals(bridge, w22m_protocol, device)
    checkpoint = torch.load(
        resolve_workspace_path(protocol["parents"]["w22m_checkpoint"]["path"]),
        map_location="cpu",
        weights_only=False,
    )
    w22m.load_adapter_state(wrappers, checkpoint["adapter_state"])
    bridge.requires_grad_(False).eval()

    cache_path = resolve_workspace_path(w22m_protocol["runtime_inputs"]["expanded_cache"]["path"])
    payload = load_private_mmap_cache(cache_path)
    indices = list(payload["partitions"]["internal_validation"])
    if len(indices) != int(protocol["evaluation"]["records"]):
        raise ValueError("W22N internal-validation count differs")
    categories, category_audit = source.source_categories(
        payload,
        resolve_workspace_path(w22m_protocol["runtime_inputs"]["plant_train_parquet"]["path"]),
    )
    donors = source.donor_groups(payload, indices, categories)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(w22m_protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    batch_size = int(protocol["evaluation"]["micro_batch_size"])

    reports = {}
    contexts = {
        "full_adapter": nullcontext(),
        "adapter_visual_suppressed": w22m.without_adapter_visual_condition(wrappers),
        "adapter_disabled": disabled_adapter_output(wrappers),
    }
    for name, intervention in contexts.items():
        with intervention:
            matched = w22m.loss_rows(
                bridge,
                payload,
                indices,
                donors,
                vocabulary,
                batch_size,
                device,
                "matched",
                wrappers,
            )
            wrong = w22m.loss_rows(
                bridge,
                payload,
                indices,
                donors,
                vocabulary,
                batch_size,
                device,
                "wrong_image",
                wrappers,
            )
        reports[name] = condition_report(matched, wrong, categories)
        print(f"W22N completed {name}", flush=True)

    full_loss = reports["full_adapter"]["overall"]["mean_matched_loss"]
    suppressed_loss = reports["adapter_visual_suppressed"]["overall"]["mean_matched_loss"]
    disabled_loss = reports["adapter_disabled"]["overall"]["mean_matched_loss"]
    total_improvement = max(disabled_loss - full_loss, 1e-12)
    retained_improvement = (disabled_loss - suppressed_loss) / total_improvement
    full_wrong = reports["full_adapter"]["detailed_verification"][
        "same_task_shuffled_loss_increase"
    ]
    suppressed_wrong = reports["adapter_visual_suppressed"]["detailed_verification"][
        "same_task_shuffled_loss_increase"
    ]
    wrong_retention = suppressed_wrong / full_wrong if abs(full_wrong) > 1e-12 else 0.0
    thresholds = protocol["decision_thresholds"]
    shortcut_confirmed = retained_improvement >= float(
        thresholds["minimum_nonvisual_retained_matched_improvement_fraction"]
    )
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W22N_DECODER_VISUAL_RESIDUAL_COMPONENT_AUDIT_COMPLETE",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256_file(args.protocol),
        "artifact_audit": artifact_audit,
        "model_audit": model_audit,
        "category_audit": category_audit,
        "conditions": reports,
        "derived": {
            "adapter_disabled_to_full_matched_improvement": total_improvement,
            "nonvisual_retained_matched_improvement_fraction": retained_improvement,
            "detailed_wrong_margin_retention_under_visual_suppression": wrong_retention,
        },
        "decision": {
            "nonvisual_shortcut_confirmed": shortcut_confirmed,
            "next_candidate": (
                "Replace additive conditioning with a multiplicative visual gate whose "
                "residual is exactly zero when visual summary is absent."
                if shortcut_confirmed
                else "Retain the additive residual and investigate donor/evaluation mismatch."
            ),
        },
        "policy_audit": {
            "safe_internal_validation_only": True,
            "model_parameter_updates": 0,
            "optimizer_steps": 0,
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
