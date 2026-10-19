#!/usr/bin/env python3
"""Run one preregistered UFT U2 Seed with raw-pixel DOFA forward passes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as VF

from agrimoe.data import (AgriculturalSemantics, BigEarthNetMSIPatchDataset,
                          ConceptVocabulary, OnlineVisionLanguageCollator,
                          OnlineVisionLanguageSample, SickleTemporalDataset,
                          UnifiedAgriSample, WHUHiPatchDataset)
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.online_bridge import OnlineVisionLanguageBridge
from agrimoe.models.language.revision3_transfer import build_frozen_revision3_rgb_adapter
from agrimoe.trainers.stage3_revision4_safety_trainer import (
    answer_token_logit_distillation, compress_answer_token_distribution)
from agrimoe.trainers.stage3_revision6_causal_trainer import causal_expert_losses
from scripts.train_stage2_vlm_acceptance import build_visual_tokenizer
from scripts.train_uft_cached_seed import REGISTERED_SEEDS, build_model, cycle_select


RGB_DATASETS = {"CDDM", "PlantExpertVQA", "AgroInstruct"}
SPECTRAL_DATASETS = {"BigEarthNet-S2", "SICKLE", "WHU-Hi"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u1-checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-optimizer-steps", type=int, default=0)
    parser.add_argument("--smoke-mixed-first", action="store_true")
    return parser.parse_args()


def resize_rgb(image: Image.Image) -> torch.Tensor:
    return VF.pil_to_tensor(VF.resize(image.convert("RGB"), [224, 224])).float().div_(255)


class U2RawDataset(Dataset[OnlineVisionLanguageSample]):
    """Resolve audited raw identities lazily while reusing frozen text metadata."""

    def __init__(self, root: Path, ordered: list[tuple[str, Any]]) -> None:
        self.root, self.ordered = root, ordered
        resolved = root / "AgriMoE/outputs/stage4_cache_v1/resolved/train.jsonl"
        self.rgb = {r["sample_id"]: r for r in map(json.loads, resolved.read_text().splitlines())}
        self.archives: dict[str, zipfile.ZipFile] = {}
        records = [json.loads(line) for line in (root / "AgriMoE/outputs/uft_data_finalization_v1/agriculture_vision_train.jsonl").read_text().splitlines()]
        self.agvision = {r["sample_id"]: r for r in records}
        self.ben = BigEarthNetMSIPatchDataset(root / "datasets/BigEarthNet-S2/manifests/stage1_formal_v1.json", "train", label_index_path=root / "datasets/BigEarthNet-S2/manifests/stage1_formal_v1_labels.json")
        self.ben_index = {f"uft-ben:{r['patch_id']}": i for i, r in enumerate(self.ben.records)}
        self.sickle = SickleTemporalDataset(root / "datasets/SICKLE/selected", "train", sensors=("S2",), max_acquisitions=1)
        self.sickle_index = {f"uft-sickle:{r['UNIQUE_ID']}": i for i, r in enumerate(self.sickle.records)}
        self.whu = WHUHiPatchDataset(root / "datasets/whu_hi/manifests/longkou_stage1_formal_train_v1.json", "train")
        self.whu_index = {f"uft-whu:{r['sample_id']}": i for i, r in enumerate(self.whu.records)}
        # Validate every identity before the first optimizer step, not only when sampled later.
        indices = {"BigEarthNet-S2": self.ben_index, "SICKLE": self.sickle_index, "WHU-Hi": self.whu_index}
        for dataset, cached in ordered:
            sample_id = cached.stage2.sample_id
            available = sample_id in self.rgb if dataset in RGB_DATASETS else sample_id in self.agvision if dataset == "Agriculture-Vision" else sample_id in indices[dataset]
            if not available:
                raise KeyError(f"unresolved U2 raw identity: {dataset}:{sample_id}")

    def __len__(self) -> int:
        return len(self.ordered)

    def _rgb_image(self, record: dict[str, Any]) -> UnifiedAgriSample:
        container = record.get("image_container")
        if container:
            path = str((self.root / "AgriMoE" / container).resolve()) if not Path(container).is_absolute() else container
            archive = self.archives.setdefault(path, zipfile.ZipFile(path))
            with Image.open(io.BytesIO(archive.read(record["image_reference"]))) as image:
                rgb = resize_rgb(image)
        else:
            with Image.open(record["image_reference"]) as image:
                rgb = resize_rgb(image)
        return UnifiedAgriSample(sample_id=record["pair_id"], rgb=rgb, sensor_id=f"{record['dataset']}-RGB", pair_id=record["pair_id"])

    def _image(self, dataset: str, sample_id: str) -> UnifiedAgriSample:
        if dataset in RGB_DATASETS:
            return self._rgb_image(self.rgb[sample_id])
        if dataset == "Agriculture-Vision":
            record = self.agvision[sample_id]
            with Image.open(record["rgb_path"]) as image:
                rgb = resize_rgb(image)
            with Image.open(record["nir_path"]) as image:
                msi = VF.pil_to_tensor(VF.resize(image.convert("L"), [224, 224])).float().div_(255)
            return UnifiedAgriSample(sample_id=record["group_id"], rgb=rgb, msi=msi, wavelengths={"msi": torch.tensor([800.0])}, sensor_id="Agriculture-Vision-RGB-NIR", pair_id=record["group_id"])
        if dataset == "BigEarthNet-S2":
            return self.ben[self.ben_index[sample_id]]
        if dataset == "SICKLE":
            return self.sickle[self.sickle_index[sample_id]].to_unified("S2")
        if dataset == "WHU-Hi":
            return self.whu[self.whu_index[sample_id]]
        raise KeyError(dataset)

    def __getitem__(self, index: int) -> OnlineVisionLanguageSample:
        dataset, cached = self.ordered[index]
        stage2 = cached.stage2
        image = self._image(dataset, stage2.sample_id)
        return OnlineVisionLanguageSample(image, stage2.semantics, stage2.text_embedding,
                                          cached.question, cached.answer, stage2.sample_id,
                                          stage2.pair_id, dataset, stage2.semantics.task_id)


def ordered_samples(payload: dict[str, Any], seed: int) -> list[tuple[str, Any]]:
    generator = torch.Generator().manual_seed(seed + 20_006)
    groups = {name: cycle_select(samples, int(payload["epoch_quotas"][name]), generator)
              for name, samples in payload["groups"].items()}
    rgb = [(name, item) for name in RGB_DATASETS for item in groups[name]]
    spectral = [(name, item) for name in SPECTRAL_DATASETS for item in groups[name]]
    mixed = [("Agriculture-Vision", item) for item in groups["Agriculture-Vision"]]
    rgb = [rgb[i] for i in torch.randperm(len(rgb), generator=generator)]
    spectral = [spectral[i] for i in torch.randperm(len(spectral), generator=generator)]
    ordered = [item for pair in zip(rgb[:len(spectral)], spectral) for item in pair]
    remainder = rgb[len(spectral):] + mixed
    remainder = [remainder[i] for i in torch.randperm(len(remainder), generator=generator)]
    return ordered + remainder


def u2_pure_modality_masks(
    modality_ids: torch.Tensor, visual_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select pure RGB and pure spectral samples while leaving RGB–MSI pairs task-only."""

    if modality_ids.shape != visual_mask.shape or modality_ids.ndim != 2:
        raise ValueError("U2 modality tensors must have shape [B, N]")
    rgb, spectral = [], []
    for identifiers, valid in zip(modality_ids, visual_mask):
        observed = set(identifiers[valid].unique().tolist())
        rgb.append(observed == {0})
        spectral.append(observed in ({1}, {2}))
    return (
        torch.tensor(rgb, dtype=torch.bool, device=modality_ids.device),
        torch.tensor(spectral, dtype=torch.bool, device=modality_ids.device),
    )


def load_u1(bridge: torch.nn.Module, path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["trainable_model"]
    incompatible = bridge.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys or set(state).difference(bridge.state_dict()):
        raise ValueError("U1 checkpoint is incompatible with U2 bridge")
    return {"path": str(path.resolve()), "sha256": sha256_file(path), "tensor_count": len(state)}


def configure(model: OnlineVisionLanguageBridge) -> list[dict[str, Any]]:
    model.requires_grad_(False)
    model.visual_tokenizer.visual_encoder.unfreeze_last_blocks(4)
    groups: dict[str, list[torch.nn.Parameter]] = {k: [] for k in ("dofa", "bridge", "lora", "e3", "router")}
    for name, parameter in model.bridge.named_parameters():
        key = None
        if name.startswith("stage2_model.") or name.startswith("visual_to_language."): key = "bridge"
        elif ".lora_" in name: key = "lora"
        elif ".specialists.3.adapter." in name: key = "e3"
        elif ".condition_encoder.modality_" in name or ".router.modality_projection." in name: key = "router"
        if key:
            parameter.requires_grad_(True); groups[key].append(parameter)
    groups["dofa"] = [p for p in model.visual_tokenizer.parameters() if p.requires_grad]
    rates = {"dofa": 1e-5, "bridge": 2e-5, "lora": 1e-5, "e3": 2e-5, "router": 1e-5}
    if any(not groups[name] for name in groups):
        raise RuntimeError(f"empty U2 parameter group: {[k for k,v in groups.items() if not v]}")
    return [{"params": values, "lr": rates[name], "name": name} for name, values in groups.items()]


def main() -> None:
    args = parse_args()
    if args.seed not in REGISTERED_SEEDS or args.output_dir.exists():
        raise ValueError("invalid U2 Seed or existing output directory")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("U2 protocol SHA mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("u2_formal_authorized") is not True or args.seed not in protocol["seeds"]:
        raise ValueError("protocol does not authorize U2")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    bridge, _, initialization = build_model(args, device)
    u1_audit = load_u1(bridge, args.u1_checkpoint)
    # U2 uses the exact loaded U1 state as the in-place RGB distillation parent.
    bridge.moe_controller.capture_revision5_parent_state()
    run = json.loads((args.r6_run_dir / "run_config.json").read_text())
    from agrimoe.models.language.revision3_transfer import load_revision3_checkpoint_state
    stage2_info = run["run"]["parent_load"]["stage2"]
    stage2_state = load_revision3_checkpoint_state(Path(stage2_info["path"]), expected_sha256=stage2_info["sha256"])
    visual = build_visual_tokenizer(SimpleNamespace(stage1_checkpoint=args.stage1_checkpoint, dofa_checkpoint=args.dofa_checkpoint, dofa_source_root=args.dofa_source_root), device)
    model = OnlineVisionLanguageBridge(visual, bridge, unfrozen_visual_blocks=4, rgb_adapter=build_frozen_revision3_rgb_adapter(stage2_state, bottleneck_dim=128).to(device)).to(device)
    optimizer_groups = configure(model)
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=0.01)
    ordered = ordered_samples(payload, args.seed)
    if args.smoke_mixed_first:
        if not args.max_optimizer_steps or "smoke" not in args.output_dir.name:
            raise ValueError("mixed-first ordering is restricted to smoke runs")
        mixed = [item for item in ordered if item[0] == "Agriculture-Vision"]
        other = [item for item in ordered if item[0] != "Agriculture-Vision"]
        ordered = mixed + other
    dataset = U2RawDataset(args.project_root, ordered)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=OnlineVisionLanguageCollator(ConceptVocabulary.load(args.concept_vocabulary)), num_workers=0)
    controller = bridge.moe_controller
    total_steps = args.max_optimizer_steps or math.ceil(len(loader) / 8)
    warmup = max(1, math.ceil(total_steps * 0.03))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (step + 1) / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * min((step-warmup)/max(total_steps-warmup,1), 1))))
    model.train(); optimizer.zero_grad(set_to_none=True); metrics=[]; steps=0
    for batch_index, online in enumerate(loader):
        online = online.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            batch = model.encode_batch(online)
        rgb, spectral = u2_pure_modality_masks(
            batch.stage2.modality_ids, batch.stage2.visual_mask
        )
        controller.set_training_progress(1.0)
        with controller.revision5_parent_parameters(), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            teacher = bridge.forward_with_answer_logits(batch)
        targets = compress_answer_token_distribution(teacher["answer_logits"], teacher["answer_labels"], top_k=32)
        controller.capture_teacher_routes(); del teacher
        zero_loss = None
        if spectral.any():
            with controller.zero_specialist_routes({3}), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                zero_loss = bridge.forward_with_answer_logits(batch)["per_sample_language_loss"].detach()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = bridge.forward_with_answer_logits(batch)
                per_sample = output["per_sample_language_loss"]
                answer_ce = per_sample.mean()
                _, per_kd, _ = answer_token_logit_distillation(output["answer_logits"], output["answer_labels"], targets)
                token_kd = per_kd[rgb].mean() if rgb.any() else answer_ce * 0
                route_kl = controller.rgb_route_distillation_loss(rgb) if rgb.any() else answer_ce * 0
                causal = specificity = answer_ce * 0
                if rgb.any() and spectral.any() and zero_loss is not None:
                    causal, specificity, _, _ = causal_expert_losses(per_sample, zero_loss, rgb, spectral, causal_margin=0.05, specificity_margin=0.01)
                loss = answer_ce + float(bridge.auxiliary_weight) * output["stage2_loss"] + output["moe_loss"] + token_kd + route_kl + causal + 0.5 * specificity
            (loss / 8).backward()
        finally:
            controller.clear_teacher_routes()
        metrics.append(float(loss.detach().float().cpu()))
        if (batch_index + 1) % 8 == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step(); optimizer.zero_grad(set_to_none=True); scheduler.step(); steps += 1
            if steps % 25 == 0: print(f"U2 optimizer_step={steps}/{total_steps} loss={np.mean(metrics[-200:]):.6f}", flush=True)
            if args.max_optimizer_steps and steps >= args.max_optimizer_steps: break
    args.output_dir.mkdir(parents=True)
    state = {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}
    checkpoint = args.output_dir / "checkpoint_u2_epoch_00.pt"
    atomic_torch_save(checkpoint, {"format_version": 1, "phase": "U2", "trainable_model": state})
    summary = {"format_version": 1, "stage": "UFT online U2", "seed": args.seed, "initialization": initialization, "u1": u1_audit,
               "samples": len(ordered), "optimizer_steps": steps, "mean_loss": float(np.mean(metrics)), "finite": bool(np.isfinite(metrics).all()),
               "checkpoint": {"path": str(checkpoint.resolve()), "sha256": sha256_file(checkpoint), "tensor_count": len(state)},
               "data_order_sha256": hashlib.sha256("\n".join(x.stage2.sample_id for _, x in ordered).encode()).hexdigest(), "test_forward_count": 0,
               "engineering_passed": steps > 0 and bool(np.isfinite(metrics).all())}
    atomic_write_json(args.output_dir / "summary.json", summary); print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
