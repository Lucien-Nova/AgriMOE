#!/usr/bin/env python3
"""Audit W24 v7 supervised-transfer and zero-shot claim boundaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1


RESULT_STATUS = "W24_V7_CLAIM_BOUNDARIES_AUDITED"
EXPECTED_TRAINING_DATASETS = {
    "CDDM",
    "PlantExpertVQA",
    "EarthVQA",
    "AgroInstruct",
    "BigEarthNet-S2",
    "SICKLE",
    "WHU-Hi-HongHu",
}
ARTIFACTS = {
    "training_protocol": {
        "path": "实验方案/AgriMoE_UFT-R2-S_W24_v5结构化输出校准工程重试预注册协议_v1_1.json",
        "sha256": "8c515cf9c6e4b431be26ad8ba422752956b460c5c3e610cf28562c7f3f22f274",
    },
    "remaining_registry": {
        "path": "实验方案/AgriMoE_UFT-R2-S_W24_v7剩余未消费正式集合冻结注册表_v1.json",
        "sha256": "5beb29de4a796c4e9ca2972500439d7ffdeb56359eda27700bda188eef520fe7",
    },
    "cddm_manifest": {
        "path": "AgriMoE/outputs/formal_suite_v1/retained/cddm_test_diagnosis_retained.json",
        "sha256": "6d0766dd7e488d70939a90f6a632d4d6dce5018b6ee7a5bf448457dcf287feae",
    },
    "agmmu_manifest": {
        "path": "AgriMoE/outputs/uft_r2s_w24_overlap_excluded_formal_manifests_v1/agmmu_filtered_eval_retained.json",
        "sha256": "cc3f27149ce68b55c3d533a9a9dfde01d193c818a707047d7a8ecc2f72fdd9ae",
    },
    "cddm_consumption": {
        "path": "AgriMoE/outputs/uft_r2s_w24_full_semantic_formal_v1/cddm.consumed.json",
        "sha256": "b2a51bb8d70d82f493af7e7021be5d025dba9f22fd3a3af5ecf8d60d9259c236",
    },
    "agmmu_consumption": {
        "path": "AgriMoE/outputs/uft_r2s_w24_full_semantic_formal_v2/agmmu.consumed.json",
        "sha256": "4fa0f12ef9eb79a67bdd8e1971e46075f1d78b75678d8edc75885d01a19041c7",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def verify_artifact(specification: dict[str, str], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def claim_boundary(
    dataset: str, training_datasets: set[str], *, overlap_excluded: bool
) -> dict[str, Any]:
    if dataset in training_datasets:
        return {
            "training_dataset_seen": True,
            "classification": "domain_trained_supervised_held_out",
            "zero_shot_allowed": False,
            "paper_label": "Domain-trained supervised held-out",
            "required_disclosure": "The target dataset contributed Train/Development data.",
        }
    if overlap_excluded:
        return {
            "training_dataset_seen": False,
            "classification": "cross_dataset_zero_shot_after_domain_training",
            "zero_shot_allowed": True,
            "paper_label": "Cross-dataset zero-shot after domain training",
            "required_disclosure": (
                "The model used other agricultural training data; the claim is valid "
                "only on the frozen overlap-excluded retained manifest."
            ),
        }
    return {
        "training_dataset_seen": False,
        "classification": "claim_unavailable_without_overlap_audit",
        "zero_shot_allowed": False,
        "paper_label": "Unavailable",
        "required_disclosure": "No zero-shot claim is permitted without a frozen overlap audit.",
    }


def prior_consumption_audit(
    marker: dict[str, Any], *, current_checkpoint_sha256: str
) -> dict[str, Any]:
    consumed_checkpoint = str(marker["checkpoint_sha256"])
    consumed = marker.get("consumed") is True
    differs = consumed_checkpoint != current_checkpoint_sha256
    return {
        "consumed": consumed,
        "consumed_checkpoint_sha256": consumed_checkpoint,
        "current_v7_checkpoint_sha256": current_checkpoint_sha256,
        "checkpoint_differs_from_v7": differs,
        "prior_metric_transferable_to_v7": False,
        "v7_repeat_authorized": False,
        "reason": (
            "The one-time formal set was consumed by a different checkpoint; its metric "
            "must remain attributed to that checkpoint and cannot be reused as W24 v7."
        ),
    }


def build_audit(
    training_protocol: dict[str, Any],
    remaining_registry: dict[str, Any],
    cddm_consumption: dict[str, Any],
    agmmu_consumption: dict[str, Any],
) -> dict[str, Any]:
    training_datasets = set(training_protocol["training"]["datasets"])
    if training_datasets != EXPECTED_TRAINING_DATASETS:
        raise ValueError("W24 v7 training dataset boundary changed")
    if remaining_registry.get("status") != "W24_V7_REMAINING_FORMAL_DATASETS_FROZEN":
        raise ValueError("W24 v7 remaining formal registry is not frozen")
    current_checkpoint = str(remaining_registry["shared"]["checkpoint_sha256"])
    registered = remaining_registry["datasets"]
    if set(registered) != {
        "plantexpertvqa",
        "earthvqa_val",
        "agromind_as",
        "agromind_co",
        "agromind_oc",
        "agromind_pdd",
        "agromind_pl",
    }:
        raise ValueError("W24 v7 remaining formal dataset set changed")

    benchmarks = {
        "cddm_retained_test": {
            **claim_boundary("CDDM", training_datasets, overlap_excluded=False),
            "split": "test_diagnosis",
            "manifest": ARTIFACTS["cddm_manifest"],
            "current_v7_formal": prior_consumption_audit(
                cddm_consumption, current_checkpoint_sha256=current_checkpoint
            ),
        },
        "plantexpertvqa_retained_test": {
            **claim_boundary(
                "PlantExpertVQA", training_datasets, overlap_excluded=False
            ),
            "split": "test",
            "manifest": registered["plantexpertvqa"]["manifest"],
            "current_v7_formal": {
                "authorized": True,
                "role": registered["plantexpertvqa"]["role"],
            },
        },
        "earthvqa_official_val": {
            **claim_boundary("EarthVQA", training_datasets, overlap_excluded=False),
            "split": "val",
            "manifest": registered["earthvqa_val"]["manifest"],
            "current_v7_formal": {
                "authorized": True,
                "role": registered["earthvqa_val"]["role"],
                "restriction": "Official Val, not official Test.",
            },
        },
        "agmmu_filtered_eval": {
            **claim_boundary("AgMMU", training_datasets, overlap_excluded=True),
            "split": "filtered_eval",
            "manifest": ARTIFACTS["agmmu_manifest"],
            "current_v7_formal": prior_consumption_audit(
                agmmu_consumption, current_checkpoint_sha256=current_checkpoint
            ),
        },
        "agromind_frozen_subsets": {
            **claim_boundary("AgroMind", training_datasets, overlap_excluded=True),
            "splits": ["VPR", "AS", "CO", "OC", "PDD", "PL"],
            "current_v7_registered_manifests": {
                key: value["manifest"]
                for key, value in registered.items()
                if key.startswith("agromind_")
            },
            "claim_restriction": (
                "Bounded W24 dataset-held-out claim on each registered overlap-excluded "
                "subset; do not claim a full unfiltered AgroMind benchmark result."
            ),
        },
    }
    checks = {
        "training_dataset_set_exact": training_datasets == EXPECTED_TRAINING_DATASETS,
        "supervised_targets_not_zero_shot": all(
            not benchmarks[key]["zero_shot_allowed"]
            for key in (
                "cddm_retained_test",
                "plantexpertvqa_retained_test",
                "earthvqa_official_val",
            )
        ),
        "cross_dataset_claims_overlap_excluded": all(
            benchmarks[key]["zero_shot_allowed"]
            for key in ("agmmu_filtered_eval", "agromind_frozen_subsets")
        ),
        "earth_is_val_not_test": benchmarks["earthvqa_official_val"]["split"]
        == "val",
        "prior_cddm_not_transferable_to_v7": not benchmarks[
            "cddm_retained_test"
        ]["current_v7_formal"]["prior_metric_transferable_to_v7"],
        "prior_agmmu_not_transferable_to_v7": not benchmarks[
            "agmmu_filtered_eval"
        ]["current_v7_formal"]["prior_metric_transferable_to_v7"],
    }
    return {
        "format_version": 1,
        "scope": "W24 v7 benchmark training-exposure and zero-shot claim audit",
        "status": RESULT_STATUS if all(checks.values()) else "W24_V7_CLAIM_BOUNDARIES_FAILED",
        "current_v7_checkpoint_sha256": current_checkpoint,
        "training_datasets": sorted(training_datasets),
        "benchmarks": benchmarks,
        "checks": checks,
        "policy": {
            "test_results_used_for_selection": False,
            "old_checkpoint_metrics_relabelled_as_v7": False,
            "missing_v7_metrics_filled_with_zero": False,
        },
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite claim audit: {output}")
    audit = {
        name: verify_artifact(specification, name)
        for name, specification in ARTIFACTS.items()
    }
    documents = {
        name: json.loads(Path(audit[name]["path"]).read_text())
        for name in (
            "training_protocol",
            "remaining_registry",
            "cddm_consumption",
            "agmmu_consumption",
        )
    }
    result = build_audit(**documents)
    if not all(result["checks"].values()):
        raise RuntimeError(f"W24 v7 claim boundary checks failed: {result['checks']}")
    result["audit"] = {
        "artifacts": audit,
        "implementation": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "optimizer_steps": 0,
        "model_forwards": 0,
        "formal_or_test_forwards": 0,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
