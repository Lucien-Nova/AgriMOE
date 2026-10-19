#!/usr/bin/env python3
"""Replicate the frozen W18-B-D3 recipe on authorized Train-only seeds."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.plant_expert import PLANT_EXPERT_TASKS
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.role_gated_hierarchical_entity_probe import (
    RoleGatedConditionalDiseaseResidual,
)
from scripts.train_select_uft_r2s_hierarchical_w18bd import (
    DISEASE_IDENTIFICATION_TASK_ID,
    build_partitions,
    compare,
    ranking,
    score_logits,
    teacher_forcing_ratio,
    verify_parent_decisions,
)
from scripts.train_select_uft_r2s_prototype_w13 import replay_weights
from scripts.train_select_uft_r2s_role_gated_hierarchy_w18bd3 import (
    CANDIDATE,
    frozen_control_logits,
    frozen_identity_checks,
    score_candidate,
    train_epoch,
    verify_parent_failures,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--parent-protocol", type=Path, required=True)
    parser.add_argument("--confirmation-result", type=Path, required=True)
    parser.add_argument("--w17-protocol", type=Path, required=True)
    parser.add_argument("--w17-result", type=Path, required=True)
    parser.add_argument("--w17-checkpoint", type=Path, required=True)
    parser.add_argument("--w18a-result", type=Path, required=True)
    parser.add_argument("--w18bd-result", type=Path, required=True)
    parser.add_argument("--w18bd2-result", type=Path, required=True)
    parser.add_argument("--r2-train-manifest", type=Path, required=True)
    parser.add_argument("--plant-parquet", type=Path, required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--expansion-cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the confirmation authorization and derive one seed-specific D3 recipe."""

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W18-D replication: {args.output_dir}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W18-D multi-seed protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "W18D_FROZEN_D3_MULTISEED_REPLICATION":
        raise ValueError("protocol does not authorize W18-D multi-seed replication")
    if args.seed not in protocol["new_seeds"]:
        raise ValueError(f"seed {args.seed} is not authorized for a new replication")
    locked = {
        "parent_protocol": args.parent_protocol,
        "confirmation_result": args.confirmation_result,
        "w17_protocol": args.w17_protocol,
        "w17_result": args.w17_result,
        "w17_checkpoint": args.w17_checkpoint,
        "w18a_result": args.w18a_result,
        "w18bd_result": args.w18bd_result,
        "w18bd2_result": args.w18bd2_result,
        "r2_train_manifest": args.r2_train_manifest,
        "plant_parquet": args.plant_parquet,
        "local_cache": args.local_cache,
        "expansion_cache": args.expansion_cache,
        "concept_vocabulary": args.concept_vocabulary,
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the W18-D multi-seed protocol")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"W18-D replication implementation changed: {relative}")

    confirmation = json.loads(args.confirmation_result.read_text())
    if confirmation["status"] != "W18D_INDEPENDENT_CONFIRMATION_PASSED":
        raise ValueError("multi-seed replication requires a passed W18-D confirmation")
    if not confirmation["policy"]["multi_seed_authorized"]:
        raise ValueError("W18-D confirmation did not authorize multi-seed replication")

    parent = json.loads(args.parent_protocol.read_text())
    if parent.get("status") != "W18BD3_TRAIN_ONLY_ROLE_GATED_RESIDUAL_SCREEN":
        raise ValueError("multi-seed parent is not the frozen W18-B-D3 protocol")
    if parent["seed"] != protocol["existing_seed"]:
        raise ValueError("existing D3 seed differs from the multi-seed protocol")
    if parent["selection"] != protocol["frozen_recipe"]["selection"]:
        raise ValueError("D3 selection thresholds changed for multi-seed replication")
    if parent["training"] != protocol["frozen_recipe"]["training"]:
        raise ValueError("D3 training recipe changed for multi-seed replication")
    if parent["model"] != protocol["frozen_recipe"]["model"]:
        raise ValueError("D3 model recipe changed for multi-seed replication")

    # Only the random seed and its deterministic split-support audit may differ from D3.
    seed_audit = protocol["per_seed"][str(args.seed)]
    derived = copy.deepcopy(parent)
    derived["seed"] = args.seed
    derived["split"]["expected_counts"] = seed_audit["expected_counts"]
    derived["split"]["trainable_role_support"] = seed_audit[
        "trainable_role_support"
    ]
    derived["split"]["implicit_disease_identification_counts"] = seed_audit[
        "implicit_disease_identification_counts"
    ]
    return protocol, derived


def validate_seed_support(
    partition: dict[str, Any],
    old_fit: torch.Tensor,
    old_validation: torch.Tensor,
    new_fit: torch.Tensor,
    new_validation: torch.Tensor,
    protocol: dict[str, Any],
    seed: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Recompute every seed-specific support count before the first model forward."""

    replay = replay_weights(partition["count"], old_fit, new_fit)
    absent = (
        partition["disease_role_ids"]
        == RoleGatedConditionalDiseaseResidual.ABSENT_ROLE
    )
    target = (
        partition["disease_role_ids"]
        == RoleGatedConditionalDiseaseResidual.TARGET_ROLE
    )
    trainable = absent | target
    weights = replay * trainable.float()
    observed_support = {
        "implicit_absent": int(((weights > 0) & absent).sum()),
        "explicit_target": int(((weights > 0) & target).sum()),
        "unsafe_excluded": int(((replay > 0) & (partition["disease_role_ids"] >= 2)).sum()),
    }
    observed_implicit = {
        "old_validation": int(
            (
                (partition["task_ids"][old_validation] == DISEASE_IDENTIFICATION_TASK_ID)
                & absent[old_validation]
            ).sum()
        ),
        "new_validation": int(
            (
                (partition["task_ids"][new_validation] == DISEASE_IDENTIFICATION_TASK_ID)
                & absent[new_validation]
            ).sum()
        ),
    }
    expected = protocol["per_seed"][str(seed)]
    if observed_support != expected["trainable_role_support"]:
        raise ValueError(f"seed {seed} role support differs: {observed_support}")
    if observed_implicit != expected["implicit_disease_identification_counts"]:
        raise ValueError(f"seed {seed} implicit support differs: {observed_implicit}")
    if not bool(weights.sum() > 0):
        raise ValueError(f"seed {seed} has no trainable role support")
    return weights, {
        "trainable_role_support": observed_support,
        "implicit_disease_identification_counts": observed_implicit,
    }


def main() -> None:
    args = parse_args()
    protocol, recipe = load_protocol(args)
    w17_result, w18a_result = verify_parent_decisions(args, recipe)
    w18bd_result, w18bd2_result = verify_parent_failures(args, recipe)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    (
        partition,
        old_fit,
        old_validation,
        new_fit,
        new_validation,
        data_audit,
    ) = build_partitions(args, recipe, vocabulary)
    weights, seed_support = validate_seed_support(
        partition,
        old_fit,
        old_validation,
        new_fit,
        new_validation,
        protocol,
        args.seed,
    )
    data_audit.update(seed_support)

    device = torch.device("cuda")
    base_crop_logits, base_disease_logits, _ = frozen_control_logits(
        args, recipe, partition, vocabulary, device
    )
    control = {
        "old": score_logits(
            base_crop_logits[old_validation],
            base_disease_logits[old_validation],
            partition,
            old_validation,
        ),
        "new": score_logits(
            base_crop_logits[new_validation],
            base_disease_logits[new_validation],
            partition,
            new_validation,
        ),
    }

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    candidate = RoleGatedConditionalDiseaseResidual(
        token_dim=int(partition["token_dim"]),
        crop_classes=len(vocabulary.categories["crop"]),
        disease_classes=len(vocabulary.categories["disease"]),
        question_task_classes=len(PLANT_EXPERT_TASKS),
        hidden_dim=int(recipe["model"]["hidden_dim"]),
        context_dim=int(recipe["model"]["question_context_dim"]),
        crop_adapter_rank=int(recipe["model"]["crop_adapter_rank"]),
        dropout=float(recipe["model"]["dropout"]),
        maximum_residual=float(recipe["model"]["maximum_residual"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        candidate.parameters(),
        lr=float(recipe["training"]["learning_rate"]),
        weight_decay=float(recipe["training"]["weight_decay"]),
    )
    epochs = int(recipe["training"]["epochs"])
    best = None
    best_state = None
    losses = []
    for epoch in range(epochs):
        ratio = teacher_forcing_ratio(epoch, epochs, recipe)
        losses.extend(
            train_epoch(
                candidate,
                partition,
                base_crop_logits,
                base_disease_logits,
                weights,
                optimizer,
                recipe,
                device,
                args.seed + epoch * 10_003,
                ratio,
                smoke=False,
            )
        )
        old_score = score_candidate(
            candidate,
            partition,
            old_validation,
            base_crop_logits,
            base_disease_logits,
            recipe,
            device,
        )
        new_score = score_candidate(
            candidate,
            partition,
            new_validation,
            base_crop_logits,
            base_disease_logits,
            recipe,
            device,
        )
        observed = {
            "epoch": epoch + 1,
            "teacher_forcing_ratio": ratio,
            "old": old_score,
            "new": new_score,
        }
        rank = ranking(old_score, new_score, epoch + 1)
        if best is None or rank < best[0]:
            best = (rank, observed)
            best_state = {
                name: value.detach().cpu() for name, value in candidate.state_dict().items()
            }
        print(
            f"seed={args.seed} epoch={epoch + 1}/{epochs} teacher={ratio:.3f} "
            f"old_implicit={old_score['implicit_disease_identification']['disease_top1']:.6f} "
            f"new_implicit={new_score['implicit_disease_identification']['disease_top1']:.6f}",
            flush=True,
        )
    if best is None or best_state is None:
        raise RuntimeError(f"seed {args.seed} produced no D3 checkpoint")

    candidate_metrics = {"old": best[1]["old"], "new": best[1]["new"]}
    comparison = compare(control, candidate_metrics, recipe, smoke=False)
    comparison["checks"].update(
        frozen_identity_checks(
            candidate,
            partition,
            (old_validation, new_validation),
            base_crop_logits,
            base_disease_logits,
            recipe,
            device,
        )
    )
    comparison["passed"] = all(comparison["checks"].values())
    args.output_dir.mkdir(parents=True)
    checkpoint_path = args.output_dir / "candidate.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": "W18-D frozen D3 multi-seed replication candidate",
            "protocol_sha256": args.protocol_sha256,
            "parent_protocol_sha256": sha256_file(args.parent_protocol),
            "candidate": CANDIDATE,
            "seed": args.seed,
            "model_state": best_state,
            "best_epoch": best[1]["epoch"],
            "frozen_parent": {"w17_checkpoint_sha256": sha256_file(args.w17_checkpoint)},
        },
    )
    status = (
        "W18D_D3_MULTISEED_REPLICATION_PASSED"
        if comparison["passed"]
        else "W18D_D3_MULTISEED_REPLICATION_FAILED"
    )
    result = {
        "format_version": 1,
        "scope": "W18-D frozen D3 Train-only multi-seed replication",
        "status": status,
        "protocol_sha256": args.protocol_sha256,
        "parent_protocol_sha256": sha256_file(args.parent_protocol),
        "candidate": CANDIDATE,
        "seed": args.seed,
        "parents": {
            "w17_status": w17_result["status"],
            "w18a_status": w18a_result["status"],
            "w18bd_status": w18bd_result["status"],
            "w18bd2_status": w18bd2_result["status"],
            "w18d_confirmation_status": "W18D_INDEPENDENT_CONFIRMATION_PASSED",
        },
        "data_audit": data_audit,
        "control": control,
        "candidate_result": {
            "best": best[1],
            "optimizer_steps": epochs * int(recipe["training"]["steps_per_epoch"]),
            "mean_loss": float(np.mean(losses)),
            "finite": bool(np.isfinite(losses).all()),
        },
        "comparison": comparison,
        "winner": CANDIDATE if comparison["passed"] else "w170_replay_ce",
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "policy": {
            "frozen_recipe": True,
            "w18d_confirmation_identity_forwards": 0,
            "calibration_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
            "vision_or_llm_parameter_updates": 0,
        },
    }
    result_path = args.output_dir / "result.json"
    atomic_write_json(result_path, result)
    print(
        json.dumps(
            {
                "status": status,
                "seed": args.seed,
                "best_epoch": best[1]["epoch"],
                "comparison": comparison,
                "result": str(result_path.resolve()),
                "sha256": sha256_file(result_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
