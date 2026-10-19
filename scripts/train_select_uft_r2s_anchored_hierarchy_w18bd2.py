#!/usr/bin/env python3
"""Screen W18-B-D2 bounded hierarchy residual over frozen W17 logits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agrimoe.data import ConceptVocabulary
from agrimoe.data.plant_expert import PLANT_EXPERT_TASKS
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.anchored_hierarchical_entity_probe import (
    AnchoredConditionalDiseaseResidual,
)
from scripts.train_select_uft_r2s_hierarchical_w18bd import (
    build_partitions,
    compare,
    ranking,
    score_logits,
    teacher_forcing_ratio,
    verify_parent_decisions,
)
from scripts.train_select_uft_r2s_local_entity_probes import (
    fused_logits,
    make_model,
    predict,
)
from scripts.train_select_uft_r2s_plant_expansion import MODEL_SETTINGS
from scripts.train_select_uft_r2s_prototype_w13 import replay_weights

CANDIDATE = "w18bd2_anchored_conditional_disease_residual"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--w17-protocol", type=Path, required=True)
    parser.add_argument("--w17-result", type=Path, required=True)
    parser.add_argument("--w17-checkpoint", type=Path, required=True)
    parser.add_argument("--w18a-result", type=Path, required=True)
    parser.add_argument("--w18bd-result", type=Path, required=True)
    parser.add_argument("--r2-train-manifest", type=Path, required=True)
    parser.add_argument("--plant-parquet", type=Path, required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--expansion-cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    """Lock the failed D1 result and every unchanged Train-only input."""

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W18-B-D2 output: {args.output_dir}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W18-B-D2 protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "W18BD2_TRAIN_ONLY_ANCHORED_RESIDUAL_SCREEN":
        raise ValueError("protocol does not authorize W18-B-D2 screening")
    if args.seed != int(protocol["seed"]):
        raise ValueError("W18-B-D2 seed differs from protocol")
    locked = {
        "w17_protocol": args.w17_protocol,
        "w17_result": args.w17_result,
        "w17_checkpoint": args.w17_checkpoint,
        "w18a_result": args.w18a_result,
        "w18bd_result": args.w18bd_result,
        "r2_train_manifest": args.r2_train_manifest,
        "plant_parquet": args.plant_parquet,
        "local_cache": args.local_cache,
        "expansion_cache": args.expansion_cache,
        "concept_vocabulary": args.concept_vocabulary,
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the frozen W18-B-D2 protocol")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"implementation changed after W18-B-D2 freeze: {relative}")
    return protocol


def verify_d1_failure(args: argparse.Namespace, protocol: dict[str, Any]) -> dict[str, Any]:
    """Require the exact D1 failure pattern that motivates baseline anchoring."""

    result = json.loads(args.w18bd_result.read_text())
    if result["status"] != "W18BD_TRAIN_SCREEN_FAILED":
        raise ValueError("W18-B-D2 requires the preserved failed D1 screen")
    if result["protocol_sha256"] != protocol["parent_decisions"]["w18bd_protocol_sha256"]:
        raise ValueError("W18-B-D parent protocol identity changed")
    expected = protocol["parent_decisions"]["required_w18bd_failure_checks"]
    checks = result["comparison"]["checks"]
    if any(bool(checks[name]) != bool(value) for name, value in expected.items()):
        raise ValueError("W18-B-D failure pattern differs from D2 preregistration")
    return result


def frozen_control_logits(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    partition: dict[str, Any],
    vocabulary: ConceptVocabulary,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, tuple[tuple[int, int], ...]]:
    """Evaluate W17 once over Train-only features and freeze its fused logits."""

    checkpoint = torch.load(args.w17_checkpoint, map_location="cpu", weights_only=False)
    pairs = tuple(tuple(pair) for pair in checkpoint["pairs"])
    control = make_model(
        MODEL_SETTINGS, partition, vocabulary, len(pairs), protocol, device
    )
    control.load_state_dict(checkpoint["model_state"], strict=True)
    indices = torch.arange(partition["count"])
    output = predict(
        control,
        partition,
        indices,
        int(protocol["evaluation"]["batch_size"]),
        device,
    )
    crop_logits, disease_logits = fused_logits(
        output, pairs, float(protocol["control"]["joint_inference_strength"])
    )
    del control
    return crop_logits, disease_logits, pairs


def train_epoch(
    model: AnchoredConditionalDiseaseResidual,
    partition: dict[str, Any],
    base_crop_logits: torch.Tensor,
    base_disease_logits: torch.Tensor,
    weights: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    protocol: dict[str, Any],
    device: torch.device,
    epoch_seed: int,
    teacher_ratio: float,
    *,
    smoke: bool,
) -> list[float]:
    """Train only bounded residuals while distilling no-target rows to W17."""

    model.train()
    batch_size = int(protocol["training"]["batch_size"])
    steps = 2 if smoke else int(protocol["training"]["steps_per_epoch"])
    order = torch.multinomial(
        weights,
        batch_size * steps,
        replacement=True,
        generator=torch.Generator().manual_seed(epoch_seed),
    )
    losses = []
    for step in range(steps):
        selected = order[step * batch_size : (step + 1) * batch_size]
        crop = partition["crop_targets"][selected].to(device)
        disease = partition["disease_targets"][selected].to(device)
        original_evidence = partition["disease_evidence"][selected].to(device)
        evidence = original_evidence.clone()
        evidence_dropout = float(protocol["training"]["disease_evidence_dropout"])
        if evidence_dropout:
            drop = torch.rand(len(evidence), device=device) < evidence_dropout
            evidence[drop] = -1

        base_crop = base_crop_logits[selected].to(device)
        base_disease = base_disease_logits[selected].to(device)
        predicted_crop = base_crop.softmax(dim=-1)
        true_crop = F.one_hot(crop, num_classes=model.crop_classes).float()
        mixed_crop = teacher_ratio * true_crop + (1.0 - teacher_ratio) * predicted_crop
        output = model(
            partition["projected_visual"][selected].float().to(device),
            partition["visual_mask"][selected].to(device),
            partition["question_task_ids"][selected].to(device),
            evidence,
            base_disease,
            mixed_crop,
        )
        true_conditional = output["conditional_disease_logits"][
            torch.arange(len(crop), device=device), crop
        ]
        loss = float(protocol["training"]["conditional_disease_weight"]) * (
            F.cross_entropy(true_conditional, disease)
        )
        loss = loss + float(protocol["training"]["marginal_disease_weight"]) * (
            F.nll_loss(output["disease_log_probs"], disease)
        )
        no_target = original_evidence < 0
        if no_target.any():
            anchor = F.kl_div(
                output["disease_log_probs"][no_target],
                base_disease[no_target].softmax(dim=-1),
                reduction="batchmean",
            )
            loss = loss + float(protocol["training"]["no_target_kl_weight"]) * anchor
        loss = loss + float(protocol["training"]["residual_l2_weight"]) * output[
            "residual_logits"
        ].square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(), float(protocol["training"]["max_grad_norm"])
        )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def predict_candidate(
    model: AnchoredConditionalDiseaseResidual,
    partition: dict[str, Any],
    indices: torch.Tensor,
    base_crop_logits: torch.Tensor,
    base_disease_logits: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    diseases = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            crop_logits = base_crop_logits[selected].to(device)
            output = model(
                partition["projected_visual"][selected].float().to(device),
                partition["visual_mask"][selected].to(device),
                partition["question_task_ids"][selected].to(device),
                partition["disease_evidence"][selected].to(device),
                base_disease_logits[selected].to(device),
                crop_logits.softmax(dim=-1),
            )
            diseases.append(output["disease_log_probs"].float().cpu())
    return base_crop_logits[indices], torch.cat(diseases)


def score_candidate(
    model: AnchoredConditionalDiseaseResidual,
    partition: dict[str, Any],
    indices: torch.Tensor,
    base_crop_logits: torch.Tensor,
    base_disease_logits: torch.Tensor,
    protocol: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    crop_logits, disease_logits = predict_candidate(
        model,
        partition,
        indices,
        base_crop_logits,
        base_disease_logits,
        int(protocol["evaluation"]["batch_size"]),
        device,
    )
    return score_logits(crop_logits, disease_logits, partition, indices)


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    w17_result, w18a_result = verify_parent_decisions(args, protocol)
    w18bd_result = verify_d1_failure(args, protocol)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    (
        partition,
        old_fit,
        old_validation,
        new_fit,
        new_validation,
        data_audit,
    ) = build_partitions(args, protocol, vocabulary)
    weights = replay_weights(partition["count"], old_fit, new_fit)
    device = torch.device("cuda")
    base_crop_logits, base_disease_logits, _ = frozen_control_logits(
        args, protocol, partition, vocabulary, device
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
    candidate = AnchoredConditionalDiseaseResidual(
        token_dim=int(partition["token_dim"]),
        crop_classes=len(vocabulary.categories["crop"]),
        disease_classes=len(vocabulary.categories["disease"]),
        question_task_classes=len(PLANT_EXPERT_TASKS),
        hidden_dim=int(protocol["model"]["hidden_dim"]),
        context_dim=int(protocol["model"]["question_context_dim"]),
        crop_adapter_rank=int(protocol["model"]["crop_adapter_rank"]),
        dropout=float(protocol["model"]["dropout"]),
        maximum_residual=float(protocol["model"]["maximum_residual"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        candidate.parameters(),
        lr=float(protocol["training"]["learning_rate"]),
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    epochs = 1 if args.smoke else int(protocol["training"]["epochs"])
    best = None
    best_state = None
    losses = []
    for epoch in range(epochs):
        ratio = teacher_forcing_ratio(epoch, epochs, protocol)
        losses.extend(
            train_epoch(
                candidate,
                partition,
                base_crop_logits,
                base_disease_logits,
                weights,
                optimizer,
                protocol,
                device,
                args.seed + epoch * 10_003,
                ratio,
                smoke=args.smoke,
            )
        )
        old_score = score_candidate(
            candidate,
            partition,
            old_validation,
            base_crop_logits,
            base_disease_logits,
            protocol,
            device,
        )
        new_score = score_candidate(
            candidate,
            partition,
            new_validation,
            base_crop_logits,
            base_disease_logits,
            protocol,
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
            f"epoch={epoch + 1}/{epochs} teacher={ratio:.3f} "
            f"old_implicit={old_score['implicit_disease_identification']['disease_top1']:.6f} "
            f"new_implicit={new_score['implicit_disease_identification']['disease_top1']:.6f}",
            flush=True,
        )
    if best is None or best_state is None:
        raise RuntimeError("W18-B-D2 produced no candidate checkpoint")

    candidate_metrics = {"old": best[1]["old"], "new": best[1]["new"]}
    comparison = compare(control, candidate_metrics, protocol, smoke=args.smoke)
    crop_identity = all(
        candidate_metrics[domain]["all"]["crop_top1"]
        == control[domain]["all"]["crop_top1"]
        for domain in ("old", "new")
    )
    comparison["checks"]["frozen_crop_exact_identity"] = crop_identity
    comparison["passed"] = (
        all(comparison["checks"].values()) and not args.smoke
    )
    args.output_dir.mkdir(parents=True)
    checkpoint_path = args.output_dir / "candidate.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": "UFT-R2-S W18-B-D2 anchored conditional residual candidate",
            "protocol_sha256": args.protocol_sha256,
            "candidate": CANDIDATE,
            "model_state": best_state,
            "best_epoch": best[1]["epoch"],
            "frozen_parent": {
                "w17_checkpoint_sha256": protocol["runtime_inputs"]["w17_checkpoint"][
                    "sha256"
                ]
            },
        },
    )
    status = (
        "W18BD2_SMOKE_COMPLETED"
        if args.smoke
        else (
            "W18BD2_TRAIN_SCREEN_PASSED"
            if comparison["passed"]
            else "W18BD2_TRAIN_SCREEN_FAILED"
        )
    )
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S W18-B-D2 anchored conditional residual screen",
        "status": status,
        "protocol_sha256": args.protocol_sha256,
        "candidate": CANDIDATE,
        "parents": {
            "w17_status": w17_result["status"],
            "w18a_status": w18a_result["status"],
            "w18bd_status": w18bd_result["status"],
        },
        "data_audit": data_audit,
        "control": control,
        "candidate_result": {
            "best": best[1],
            "optimizer_steps": epochs
            * (2 if args.smoke else int(protocol["training"]["steps_per_epoch"])),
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
            "frozen_control_parameter_updates": 0,
            "vision_or_llm_parameter_updates": 0,
            "calibration_forwards": 0,
            "previous_confirmation_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
            "multi_seed_authorized": bool(comparison["passed"]),
            "w18c_authorized": bool(comparison["passed"]),
        },
    }
    atomic_write_json(args.output_dir / "result.json", report)
    print(
        json.dumps(
            {
                "status": status,
                "best_epoch": best[1]["epoch"],
                "comparison": comparison,
                "winner": report["winner"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
