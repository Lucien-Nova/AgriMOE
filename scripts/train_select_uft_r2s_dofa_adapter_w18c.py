#!/usr/bin/env python3
"""Screen one W18-C top-DOFA adapter against the frozen W18-B-D3 winner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as VF

from agrimoe.data import ConceptVocabulary, MultimodalCollator, UnifiedAgriSample
from agrimoe.data.plant_expert import PLANT_EXPERT_TASKS
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.backbones import DOFATopBlockAdapterEncoder
from agrimoe.models.language.role_gated_hierarchical_entity_probe import (
    RoleGatedConditionalDiseaseResidual,
    finite_support_kl_divergence,
)
from scripts.build_uft_r2s_factor_cache import load_final_visual_tokenizer
from scripts.build_uft_r2s_plant_entity_expansion_cache import load_projector
from scripts.train_select_uft_r2s_hierarchical_w18bd import (
    build_partitions,
    compare,
    ranking,
    score_logits,
)
from scripts.train_select_uft_r2s_prototype_w13 import replay_weights
from scripts.train_select_uft_r2s_role_gated_hierarchy_w18bd3 import frozen_control_logits

CANDIDATE = "w18c_dofa_top2_rank16_adapter"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--w18bd3-protocol", type=Path, required=True)
    parser.add_argument("--w18bd3-result", type=Path, required=True)
    parser.add_argument("--w18bd3-checkpoint", type=Path, required=True)
    parser.add_argument("--w17-checkpoint", type=Path, required=True)
    parser.add_argument("--r2-train-manifest", type=Path, required=True)
    parser.add_argument("--plant-parquet", type=Path, required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--expansion-cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--v0-checkpoint", type=Path, required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    """Verify the single-candidate authorization and all immutable artifacts."""

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W18-C output: {args.output_dir}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W18-C protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "W18C_TRAIN_ONLY_DOFA_TOP_ADAPTER_SCREEN":
        raise ValueError("protocol does not authorize W18-C screening")
    if args.seed != int(protocol["seed"]):
        raise ValueError("W18-C seed differs from protocol")
    locked = {
        "w18bd3_protocol": args.w18bd3_protocol,
        "w18bd3_result": args.w18bd3_result,
        "w18bd3_checkpoint": args.w18bd3_checkpoint,
        "w17_checkpoint": args.w17_checkpoint,
        "r2_train_manifest": args.r2_train_manifest,
        "plant_parquet": args.plant_parquet,
        "local_cache": args.local_cache,
        "expansion_cache": args.expansion_cache,
        "concept_vocabulary": args.concept_vocabulary,
        "v0_checkpoint": args.v0_checkpoint,
        "r6_run_config": args.r6_run_dir / "run_config.json",
        "u2_checkpoint": args.u2_checkpoint,
        "stage1_checkpoint": args.stage1_checkpoint,
        "dofa_checkpoint": args.dofa_checkpoint,
        "dofa_v1_source": args.dofa_source_root / "dofa_v1.py",
        "dofa_dynamic_source": args.dofa_source_root / "wave_dynamic_layer.py",
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the frozen W18-C protocol")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"implementation changed after W18-C freeze: {relative}")
    return protocol


def verify_parent(args: argparse.Namespace, protocol: dict[str, Any]) -> dict[str, Any]:
    """Require the exact D3 winner that authorized visual adaptation."""

    parent = json.loads(args.w18bd3_result.read_text())
    if parent["status"] != "W18BD3_TRAIN_SCREEN_PASSED":
        raise ValueError("W18-C requires a passed W18-B-D3 parent")
    if parent["protocol_sha256"] != protocol["parent"]["protocol_sha256"]:
        raise ValueError("W18-B-D3 protocol identity changed")
    if parent["checkpoint"]["sha256"] != protocol["parent"]["checkpoint_sha256"]:
        raise ValueError("W18-B-D3 checkpoint identity changed")
    if not parent["policy"]["w18c_authorized"]:
        raise ValueError("W18-B-D3 did not authorize W18-C")
    return parent


def image_records(
    manifest_path: Path,
    partition: dict[str, Any],
    *,
    verify_content: bool,
) -> tuple[dict[int, dict[str, str]], dict[str, Any]]:
    """Map frozen sample IDs back to raw images without reading answer text."""

    manifest = json.loads(manifest_path.read_text())
    source = {f"r2s-plant:{record['question_id']}": record for record in manifest["records"]}
    records = {}
    verified = 0
    for index, (sample_id, expected_sha) in enumerate(
        zip(partition["sample_ids"], partition["image_sha256"])
    ):
        if sample_id not in source:
            raise ValueError(f"W18-C raw image mapping is missing: {sample_id}")
        record = source[sample_id]
        if record["image_sha256"] != expected_sha:
            raise ValueError(f"W18-C image identity differs from frozen cache: {sample_id}")
        path = Path(record["image_path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        if verify_content:
            if sha256_file(path) != expected_sha:
                raise ValueError(f"W18-C raw image content changed: {path}")
            verified += 1
        records[index] = {
            "sample_id": sample_id,
            "image_path": str(path.resolve()),
            "image_sha256": expected_sha,
        }
    return records, {
        "mapped_count": len(records),
        "content_hash_verified_count": verified,
        "answers_loaded": False,
    }


def load_images(records: dict[int, dict[str, str]], indices: torch.Tensor) -> Any:
    """Load one deterministic RGB micro-batch in the exact sampled order."""

    samples = []
    for index in indices.tolist():
        record = records[index]
        with Image.open(record["image_path"]) as image:
            rgb = VF.pil_to_tensor(VF.resize(image.convert("RGB"), [224, 224])).float().div_(255)
        samples.append(
            UnifiedAgriSample(
                sample_id=record["sample_id"],
                rgb=rgb,
                sensor_id="PlantExpertVQA-RGB",
                scale_id="plant-closeup",
                pair_id=f"w18c:{record['image_sha256']}",
            )
        )
    return MultimodalCollator(variable_bands="pad")(samples)


def build_online_modules(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    partition: dict[str, Any],
    vocabulary: ConceptVocabulary,
    device: torch.device,
) -> tuple[nn.Module, nn.Module, nn.Module, RoleGatedConditionalDiseaseResidual, dict[str, Any]]:
    """Load the exact U2 visual path and freeze everything except top adapters."""

    visual_args = SimpleNamespace(
        stage1_checkpoint=args.stage1_checkpoint,
        dofa_checkpoint=args.dofa_checkpoint,
        dofa_source_root=args.dofa_source_root,
        u2_checkpoint=args.u2_checkpoint,
        r6_run_dir=args.r6_run_dir,
    )
    visual, rgb_adapter, visual_audit = load_final_visual_tokenizer(visual_args, device)
    top_adapter = DOFATopBlockAdapterEncoder(
        visual.visual_encoder,
        adapted_blocks=int(protocol["model"]["adapted_blocks"]),
        rank=int(protocol["model"]["adapter_rank"]),
        dropout=float(protocol["model"]["adapter_dropout"]),
    ).to(device)
    visual.visual_encoder = top_adapter
    visual.band_tokenizer.requires_grad_(False).eval()
    visual.alignment_projector.requires_grad_(False).eval()
    rgb_adapter.requires_grad_(False).eval()
    projector = load_projector(args.v0_checkpoint, device).requires_grad_(False).eval()

    disease_model = RoleGatedConditionalDiseaseResidual(
        token_dim=int(partition["token_dim"]),
        crop_classes=len(vocabulary.categories["crop"]),
        disease_classes=len(vocabulary.categories["disease"]),
        question_task_classes=len(PLANT_EXPERT_TASKS),
        hidden_dim=int(protocol["parent_model"]["hidden_dim"]),
        context_dim=int(protocol["parent_model"]["question_context_dim"]),
        crop_adapter_rank=int(protocol["parent_model"]["crop_adapter_rank"]),
        dropout=float(protocol["parent_model"]["dropout"]),
        maximum_residual=float(protocol["parent_model"]["maximum_residual"]),
    ).to(device)
    checkpoint = torch.load(args.w18bd3_checkpoint, map_location="cpu", weights_only=False)
    disease_model.load_state_dict(checkpoint["model_state"], strict=True)
    disease_model.requires_grad_(False).eval()

    trainable = list(top_adapter.adapters.parameters())
    expected = int(protocol["model"]["expected_trainable_parameters"])
    if sum(parameter.numel() for parameter in trainable) != expected:
        raise ValueError("W18-C adapter parameter count differs from protocol")
    non_adapter_trainable = [
        name
        for name, parameter in visual.named_parameters()
        if parameter.requires_grad and not name.startswith("visual_encoder.adapters.")
    ]
    if non_adapter_trainable:
        raise ValueError(f"W18-C trainable whitelist violation: {non_adapter_trainable[:4]}")
    return (
        visual,
        rgb_adapter,
        projector,
        disease_model,
        {
            **visual_audit,
            "trainable_parameter_count": expected,
            "trainable_tensor_count": len(trainable),
            "non_adapter_trainable": non_adapter_trainable,
        },
    )


def project_online(
    visual: nn.Module,
    rgb_adapter: nn.Module,
    projector: nn.Module,
    records: dict[int, dict[str, str]],
    indices: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run raw pixels through DOFA, frozen RGB alignment, and the frozen projector."""

    images = load_images(records, indices).to(device)
    encoded = visual(images)
    rgb_mask = encoded.mask & (encoded.modality_ids == 0)
    tokens = rgb_adapter(encoded.tokens, rgb_mask)
    projected = projector(
        tokens,
        encoded.mask,
        encoded.modality_ids,
        encoded.token_type_ids,
    )
    return projected.float(), encoded.mask


def predict_online(
    visual: nn.Module,
    rgb_adapter: nn.Module,
    projector: nn.Module,
    disease_model: RoleGatedConditionalDiseaseResidual,
    records: dict[int, dict[str, str]],
    partition: dict[str, Any],
    indices: torch.Tensor,
    base_crop_logits: torch.Tensor,
    base_disease_logits: torch.Tensor,
    micro_batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate one adapter state from raw images over Train-only identities."""

    diseases = []
    visual.eval()
    disease_model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), micro_batch_size):
            selected = indices[start : start + micro_batch_size]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                projected, mask = project_online(
                    visual, rgb_adapter, projector, records, selected, device
                )
                crop_logits = base_crop_logits[selected].to(device)
                output = disease_model(
                    projected,
                    mask,
                    partition["question_task_ids"][selected].to(device),
                    partition["disease_role_ids"][selected].to(device),
                    partition["disease_evidence"][selected].to(device),
                    base_disease_logits[selected].to(device),
                    crop_logits.softmax(dim=-1),
                )
            diseases.append(output["disease_log_probs"].float().cpu())
    return base_crop_logits[indices], torch.cat(diseases)


def score_online(
    visual: nn.Module,
    rgb_adapter: nn.Module,
    projector: nn.Module,
    disease_model: RoleGatedConditionalDiseaseResidual,
    records: dict[int, dict[str, str]],
    partition: dict[str, Any],
    indices: torch.Tensor,
    base_crop_logits: torch.Tensor,
    base_disease_logits: torch.Tensor,
    protocol: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    crop, disease = predict_online(
        visual,
        rgb_adapter,
        projector,
        disease_model,
        records,
        partition,
        indices,
        base_crop_logits,
        base_disease_logits,
        int(protocol["evaluation"]["micro_batch_size"]),
        device,
    )
    return score_logits(crop, disease, partition, indices)


def adapter_identity_checks(
    adapter: nn.Module,
    initial_state: dict[str, torch.Tensor],
    candidate_state: dict[str, torch.Tensor],
    visual: nn.Module,
    rgb_adapter: nn.Module,
    projector: nn.Module,
    disease_model: RoleGatedConditionalDiseaseResidual,
    records: dict[int, dict[str, str]],
    partition: dict[str, Any],
    validation_indices: torch.Tensor,
    base_crop_logits: torch.Tensor,
    base_disease_logits: torch.Tensor,
    protocol: dict[str, Any],
    device: torch.device,
) -> dict[str, bool]:
    """Compare zero and trained adapters on every unsafe validation identity."""

    roles = partition["disease_role_ids"][validation_indices]
    unsafe = validation_indices[
        (roles != disease_model.ABSENT_ROLE) & (roles != disease_model.TARGET_ROLE)
    ]
    adapter.load_state_dict(initial_state, strict=True)
    control_crop, control_disease = predict_online(
        visual,
        rgb_adapter,
        projector,
        disease_model,
        records,
        partition,
        unsafe,
        base_crop_logits,
        base_disease_logits,
        int(protocol["evaluation"]["micro_batch_size"]),
        device,
    )
    adapter.load_state_dict(candidate_state, strict=True)
    candidate_crop, candidate_disease = predict_online(
        visual,
        rgb_adapter,
        projector,
        disease_model,
        records,
        partition,
        unsafe,
        base_crop_logits,
        base_disease_logits,
        int(protocol["evaluation"]["micro_batch_size"]),
        device,
    )
    return {
        "frozen_crop_exact_identity": torch.equal(control_crop, candidate_crop),
        "unsafe_role_exact_identity": torch.equal(control_disease, candidate_disease),
    }


def train_epoch(
    visual: nn.Module,
    rgb_adapter: nn.Module,
    projector: nn.Module,
    disease_model: RoleGatedConditionalDiseaseResidual,
    records: dict[int, dict[str, str]],
    partition: dict[str, Any],
    base_crop_logits: torch.Tensor,
    base_disease_logits: torch.Tensor,
    weights: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    protocol: dict[str, Any],
    device: torch.device,
    epoch_seed: int,
    *,
    smoke: bool,
) -> list[float]:
    """Update only top adapters using implicit disease rows and frozen D3 supervision."""

    visual.train()
    disease_model.eval()
    effective_batch = int(protocol["training"]["effective_batch_size"])
    micro_batch = int(protocol["training"]["micro_batch_size"])
    if effective_batch % micro_batch:
        raise ValueError("W18-C effective batch must be divisible by micro batch")
    steps = 2 if smoke else int(protocol["training"]["steps_per_epoch"])
    order = torch.multinomial(
        weights,
        effective_batch * steps,
        replacement=True,
        generator=torch.Generator().manual_seed(epoch_seed),
    )
    losses = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        step_losses = []
        selected_step = order[step * effective_batch : (step + 1) * effective_batch]
        for start in range(0, effective_batch, micro_batch):
            selected = selected_step[start : start + micro_batch]
            crop = partition["crop_targets"][selected].to(device)
            disease = partition["disease_targets"][selected].to(device)
            base_crop = base_crop_logits[selected].to(device)
            base_disease = base_disease_logits[selected].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                projected, mask = project_online(
                    visual, rgb_adapter, projector, records, selected, device
                )
                output = disease_model(
                    projected,
                    mask,
                    partition["question_task_ids"][selected].to(device),
                    partition["disease_role_ids"][selected].to(device),
                    partition["disease_evidence"][selected].to(device),
                    base_disease,
                    base_crop.softmax(dim=-1),
                )
                conditional = output["conditional_disease_logits"][
                    torch.arange(len(crop), device=device), crop
                ]
                loss = float(protocol["training"]["conditional_disease_weight"]) * (
                    F.cross_entropy(conditional, disease)
                )
                loss = loss + float(protocol["training"]["marginal_disease_weight"]) * (
                    F.nll_loss(output["disease_log_probs"], disease)
                )
                loss = loss + float(protocol["training"]["implicit_kl_weight"]) * (
                    finite_support_kl_divergence(output["disease_log_probs"], base_disease)
                )
                loss = loss + float(protocol["training"]["residual_l2_weight"]) * (
                    output["residual_logits"].square().mean()
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("W18-C encountered a non-finite loss")
            (loss / (effective_batch // micro_batch)).backward()
            step_losses.append(float(loss.detach().float().cpu()))
        nn.utils.clip_grad_norm_(
            [parameter for parameter in visual.parameters() if parameter.requires_grad],
            float(protocol["training"]["max_grad_norm"]),
            error_if_nonfinite=True,
        )
        optimizer.step()
        losses.append(float(np.mean(step_losses)))
    return losses


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    parent = verify_parent(args, protocol)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    partition, old_fit, old_validation, new_fit, new_validation, data_audit = build_partitions(
        args, protocol, vocabulary
    )
    records, image_audit = image_records(
        args.r2_train_manifest, partition, verify_content=not args.smoke
    )
    data_audit["raw_images"] = image_audit
    replay = replay_weights(partition["count"], old_fit, new_fit)
    implicit = partition["disease_role_ids"] == RoleGatedConditionalDiseaseResidual.ABSENT_ROLE
    weights = replay * implicit.float()
    support = int((weights > 0).sum())
    if support != int(protocol["split"]["implicit_train_support"]):
        raise ValueError("W18-C implicit Train-only support differs from protocol")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    base_crop_logits, base_disease_logits, _ = frozen_control_logits(
        args, protocol, partition, vocabulary, device
    )
    visual, rgb_adapter, projector, disease_model, model_audit = build_online_modules(
        args, protocol, partition, vocabulary, device
    )
    adapter = visual.visual_encoder.adapters
    initial_state = {
        name: value.detach().cpu().clone() for name, value in adapter.state_dict().items()
    }
    control = {
        "old": score_online(
            visual,
            rgb_adapter,
            projector,
            disease_model,
            records,
            partition,
            old_validation,
            base_crop_logits,
            base_disease_logits,
            protocol,
            device,
        ),
        "new": score_online(
            visual,
            rgb_adapter,
            projector,
            disease_model,
            records,
            partition,
            new_validation,
            base_crop_logits,
            base_disease_logits,
            protocol,
            device,
        ),
    }

    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=float(protocol["training"]["adapter_learning_rate"]),
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    epochs = 1 if args.smoke else int(protocol["training"]["epochs"])
    best = None
    best_state = None
    losses = []
    for epoch in range(epochs):
        losses.extend(
            train_epoch(
                visual,
                rgb_adapter,
                projector,
                disease_model,
                records,
                partition,
                base_crop_logits,
                base_disease_logits,
                weights,
                optimizer,
                protocol,
                device,
                args.seed + epoch * 10_003,
                smoke=args.smoke,
            )
        )
        old_score = score_online(
            visual,
            rgb_adapter,
            projector,
            disease_model,
            records,
            partition,
            old_validation,
            base_crop_logits,
            base_disease_logits,
            protocol,
            device,
        )
        new_score = score_online(
            visual,
            rgb_adapter,
            projector,
            disease_model,
            records,
            partition,
            new_validation,
            base_crop_logits,
            base_disease_logits,
            protocol,
            device,
        )
        observed = {"epoch": epoch + 1, "old": old_score, "new": new_score}
        rank = ranking(old_score, new_score, epoch + 1)
        if best is None or rank < best[0]:
            best = (rank, observed)
            best_state = {
                name: value.detach().cpu().clone() for name, value in adapter.state_dict().items()
            }
        print(
            f"epoch={epoch + 1}/{epochs} "
            f"old_implicit={old_score['implicit_disease_identification']['disease_top1']:.6f} "
            f"new_implicit={new_score['implicit_disease_identification']['disease_top1']:.6f}",
            flush=True,
        )
    if best is None or best_state is None:
        raise RuntimeError("W18-C produced no adapter checkpoint")
    adapter.load_state_dict(best_state, strict=True)
    candidate = {"old": best[1]["old"], "new": best[1]["new"]}
    comparison = compare(control, candidate, protocol, smoke=args.smoke)
    changed = any(not torch.equal(initial_state[name], best_state[name]) for name in best_state)
    finite_state = all(torch.isfinite(value).all() for value in best_state.values())
    comparison["checks"]["adapter_parameters_changed"] = changed
    comparison["checks"]["adapter_parameters_finite"] = finite_state
    comparison["checks"].update(
        adapter_identity_checks(
            adapter,
            initial_state,
            best_state,
            visual,
            rgb_adapter,
            projector,
            disease_model,
            records,
            partition,
            torch.cat((old_validation, new_validation)),
            base_crop_logits,
            base_disease_logits,
            protocol,
            device,
        )
    )
    comparison["passed"] = all(comparison["checks"].values()) and not args.smoke

    args.output_dir.mkdir(parents=True)
    checkpoint_path = args.output_dir / "adapter.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": "UFT-R2-S W18-C DOFA top-block adapter",
            "protocol_sha256": args.protocol_sha256,
            "candidate": CANDIDATE,
            "adapter_state": best_state,
            "best_epoch": best[1]["epoch"],
            "parent_checkpoint_sha256": protocol["parent"]["checkpoint_sha256"],
        },
    )
    status = (
        "W18C_SMOKE_COMPLETED"
        if args.smoke
        else ("W18C_TRAIN_SCREEN_PASSED" if comparison["passed"] else "W18C_TRAIN_SCREEN_FAILED")
    )
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S W18-C DOFA top-block adapter screen",
        "status": status,
        "protocol_sha256": args.protocol_sha256,
        "candidate": CANDIDATE,
        "parent": {
            "status": parent["status"],
            "checkpoint_sha256": parent["checkpoint"]["sha256"],
        },
        "data_audit": data_audit,
        "model_audit": model_audit,
        "control": control,
        "candidate_result": {
            "best": best[1],
            "optimizer_steps": epochs
            * (2 if args.smoke else int(protocol["training"]["steps_per_epoch"])),
            "mean_loss": float(np.mean(losses)),
            "finite": bool(np.isfinite(losses).all()) and finite_state,
        },
        "comparison": comparison,
        "winner": CANDIDATE
        if comparison["passed"]
        else "w18bd3_role_gated_conditional_disease_residual",
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "policy": {
            "dofa_base_parameter_updates": 0,
            "d3_head_parameter_updates": 0,
            "qwen_or_moe_parameter_updates": 0,
            "calibration_forwards": 0,
            "previous_confirmation_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
            "new_confirmation_authorized": bool(comparison["passed"]),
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
