#!/usr/bin/env python3
"""Run controlled Stage 1 synthetic or UCMerced RGB validation training."""

from __future__ import annotations

import argparse
import logging
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as distributed
from PIL import Image
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from agrimoe.data import (
    BalancedMultimodalGroupDataset,
    BigEarthNetMSIPatchDataset,
    GroupedMultimodalCollator,
    MultimodalCollator,
    UnifiedAgriSample,
    WHUHiPatchDataset,
)
from agrimoe.models.pretraining import (
    DOFAUnifiedStage1Model,
    GFMRGBReconstructionModel,
    HSIReconstructionModel,
    MSIReconstructionModel,
    RGBMSIContrastiveModel,
    SyntheticMultimodalReconstructionModel,
    UnifiedStage1Model,
)
from agrimoe.trainers import Stage1Trainer, Stage1TrainerConfig


class SyntheticDataset(Dataset):
    def __init__(self, size: int = 24, seed: int = 0) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.samples = []
        for index in range(size):
            latent = torch.rand(3, 16, 16, generator=generator)
            msi = torch.cat((latent, latent.square()), dim=0)
            hsi = torch.cat((latent, latent * 0.5, latent.square(), latent.sqrt()), dim=0)
            self.samples.append(
                UnifiedAgriSample(
                    sample_id=f"synthetic-{index}",
                    rgb=latent,
                    msi=msi if index % 5 != 0 else None,
                    hsi=hsi if index % 4 != 0 else None,
                    pair_id=f"synthetic-pair-{index}",
                    sensor_id="synthetic",
                    scale_id="unit-test",
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> UnifiedAgriSample:
        return self.samples[index]


class UCMercedRGBDataset(Dataset):
    def __init__(self, root: Path, split: str = "train") -> None:
        image_root = root / "UCMerced_LandUse" / "Images"
        names = set((root / f"uc_merced-{split}.txt").read_text().splitlines())
        self.paths = sorted(path for path in image_root.glob("*/*") if path.name in names)
        self.transform = transforms.Compose(
            [
                transforms.Resize((256, 256), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> UnifiedAgriSample:
        path = self.paths[index]
        with Image.open(path) as image:
            rgb = self.transform(image.convert("RGB"))
        return UnifiedAgriSample(
            sample_id=path.stem,
            rgb=rgb,
            sensor_id="UCMerced-USGS",
            scale_id="aerial-1ft",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=(
            "synthetic",
            "ucmerced-rgb",
            "whu-hsi",
            "bigearthnet-msi",
            "bigearthnet-rgb-msi",
            "unified-real",
        ),
        default="synthetic",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--scheduler", choices=("none", "cosine"), default="none")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument(
        "--visual-backbone",
        choices=("dofa", "legacy-gfm"),
        default="dofa",
        help="Unified real-data main model uses DOFA; legacy-gfm is retained for ablation.",
    )
    parser.add_argument("--stage1-phase", choices=("a", "b"), default="a")
    parser.add_argument("--dofa-last-block-lr", type=float, default=1e-5)
    parser.add_argument("--dofa-patch-embed-lr", type=float, default=5e-6)
    parser.add_argument("--max-samples", type=int, default=24)
    parser.add_argument(
        "--validation-max-samples",
        type=int,
        default=0,
        help="Maximum validation samples per source; zero keeps the complete split.",
    )
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--initial-weights",
        type=Path,
        help="Load model weights only, e.g. Stage 1A weights before a Stage 1B optimizer reset.",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--gfm-source-root", type=Path)
    parser.add_argument("--dofa-checkpoint", type=Path)
    parser.add_argument("--dofa-source-root", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--hsi-manifest", type=Path)
    parser.add_argument("--reconstruction-weight", type=float, default=1.0)
    parser.add_argument("--spectral-angle-weight", type=float, default=0.2)
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="float16")
    from agrimoe.training.config import parse_config_arguments
    return parse_config_arguments(parser)


def limit_dataset(dataset: Dataset, maximum: int) -> Dataset:
    """Apply a deterministic prefix limit while allowing zero to mean the complete split."""

    if maximum < 0:
        raise ValueError("sample limits cannot be negative")
    if maximum == 0 or maximum >= len(dataset):
        return dataset
    return Subset(dataset, range(maximum))


def cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_ratio: float,
    minimum_learning_rate: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create per-group warmup-cosine schedules with one absolute LR floor."""

    if total_steps <= 0 or not 0 <= warmup_ratio < 1:
        raise ValueError("scheduler steps must be positive and warmup ratio must be in [0, 1)")
    if minimum_learning_rate < 0:
        raise ValueError("minimum learning rate cannot be negative")
    warmup_steps = int(total_steps * warmup_ratio)
    schedules = []
    for group in optimizer.param_groups:
        base_learning_rate = float(group["lr"])
        minimum_ratio = min(minimum_learning_rate / base_learning_rate, 1.0)

        def schedule(
            step: int,
            *,
            base_floor: float = minimum_ratio,
        ) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return max((step + 1) / warmup_steps, 1 / warmup_steps)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return base_floor + (1.0 - base_floor) * cosine

        schedules.append(schedule)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedules)


def setup_distributed() -> tuple[torch.device, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        distributed.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    rank = distributed.get_rank() if distributed.is_initialized() else 0
    return device, rank, world_size


def set_seed(seed: int, rank: int) -> None:
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device, rank, world_size = setup_distributed()
    set_seed(args.seed, rank)
    collate_fn = MultimodalCollator(variable_bands="pad")
    validation_dataset = None

    if args.mode == "synthetic":
        dataset = SyntheticDataset(max(args.max_samples, 1), args.seed)
        model = SyntheticMultimodalReconstructionModel()
    elif args.mode == "ucmerced-rgb":
        required = (args.checkpoint, args.gfm_source_root, args.data_root)
        if any(value is None for value in required):
            raise ValueError("UCM mode requires --checkpoint, --gfm-source-root, and --data-root")
        dataset = UCMercedRGBDataset(args.data_root)
        dataset = limit_dataset(dataset, args.max_samples)
        model = GFMRGBReconstructionModel(
            str(args.checkpoint),
            str(args.gfm_source_root),
        )
    elif args.mode == "whu-hsi":
        if args.manifest is None:
            raise ValueError("WHU HSI mode requires --manifest")
        hsi_dataset = WHUHiPatchDataset(args.manifest, "train")
        dataset = limit_dataset(hsi_dataset, args.max_samples)
        # The encoder channel count is read from the audited ENVI header, not hard-coded.
        model = HSIReconstructionModel(hsi_dataset.raster.header.bands)
    elif args.mode == "bigearthnet-msi":
        if args.manifest is None:
            raise ValueError("BigEarthNet MSI mode requires --manifest")
        msi_dataset = BigEarthNetMSIPatchDataset(args.manifest, "train")
        dataset = limit_dataset(msi_dataset, args.max_samples)
        model = MSIReconstructionModel(len(msi_dataset.bands))
    elif args.mode == "bigearthnet-rgb-msi":
        required = (args.manifest, args.checkpoint, args.gfm_source_root)
        if any(value is None for value in required):
            raise ValueError(
                "BigEarthNet RGB-MSI mode requires --manifest, --checkpoint, "
                "and --gfm-source-root"
            )
        # RGB is derived from B04/B03/B02 of the same MSI patch, never paired by label.
        msi_dataset = BigEarthNetMSIPatchDataset(
            args.manifest,
            "train",
            include_derived_rgb=True,
        )
        dataset = limit_dataset(msi_dataset, args.max_samples)
        model = RGBMSIContrastiveModel(
            len(msi_dataset.bands),
            str(args.checkpoint),
            str(args.gfm_source_root),
        )
    else:
        common_required = (args.manifest, args.hsi_manifest)
        backbone_required = (
            (args.dofa_checkpoint, args.dofa_source_root)
            if args.visual_backbone == "dofa"
            else (args.checkpoint, args.gfm_source_root)
        )
        required = (*common_required, *backbone_required)
        if any(value is None for value in required):
            raise ValueError(
                "Unified real mode requires both manifests and the selected backbone's "
                "checkpoint/source root"
            )
        bigearthnet_source = BigEarthNetMSIPatchDataset(
            args.manifest,
            "train",
            include_derived_rgb=True,
        )
        whu_hi_source = WHUHiPatchDataset(args.hsi_manifest, "train")
        # max_samples is applied per source; each loader item still contains both sources.
        bigearthnet = limit_dataset(bigearthnet_source, args.max_samples)
        whu_hi = limit_dataset(whu_hi_source, args.max_samples)
        dataset = BalancedMultimodalGroupDataset((bigearthnet, whu_hi))
        collate_fn = GroupedMultimodalCollator(variable_bands="pad")
        if args.validation:
            bigearthnet_validation = BigEarthNetMSIPatchDataset(
                args.manifest,
                "val",
                include_derived_rgb=True,
            )
            whu_hi_validation = WHUHiPatchDataset(args.hsi_manifest, "val")
            bigearthnet_validation = limit_dataset(
                bigearthnet_validation, args.validation_max_samples
            )
            whu_hi_validation = limit_dataset(
                whu_hi_validation, args.validation_max_samples
            )
            validation_dataset = BalancedMultimodalGroupDataset(
                (bigearthnet_validation, whu_hi_validation)
            )
        model_kwargs = {
            "msi_channels": len(bigearthnet_source.bands),
            "hsi_channels": whu_hi_source.raster.header.bands,
            "reconstruction_weight": args.reconstruction_weight,
            "spectral_angle_weight": args.spectral_angle_weight,
            "contrastive_weight": args.contrastive_weight,
        }
        if args.visual_backbone == "dofa":
            model = DOFAUnifiedStage1Model(
                **model_kwargs,
                checkpoint_path=str(args.dofa_checkpoint),
                source_root=str(args.dofa_source_root),
                frozen_backbone=True,
            )
            if args.stage1_phase == "b":
                model.enable_stage1b(unfreeze_last_blocks=4)
        else:
            model = UnifiedStage1Model(
                **model_kwargs,
                checkpoint_path=str(args.checkpoint),
                gfm_source_root=str(args.gfm_source_root),
            )

    if args.initial_weights is not None:
        if args.resume is not None:
            raise ValueError("--initial-weights and --resume are mutually exclusive")
        checkpoint = torch.load(args.initial_weights, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model", checkpoint)
        model.load_state_dict(state_dict)
        logging.info("loaded model-only initialization from %s", args.initial_weights)

    sampler = DistributedSampler(dataset, shuffle=True) if world_size > 1 else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,
    )
    validation_loader = None
    if validation_dataset is not None:
        validation_sampler = (
            DistributedSampler(validation_dataset, shuffle=False) if world_size > 1 else None
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=args.batch_size,
            sampler=validation_sampler,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            collate_fn=collate_fn,
        )
    model = model.to(device)
    parameter_groups = None
    if isinstance(model, DOFAUnifiedStage1Model):
        parameter_groups = model.optimizer_parameter_groups(
            new_module_lr=args.learning_rate,
            dofa_last_block_lr=args.dofa_last_block_lr,
            dofa_patch_embed_lr=args.dofa_patch_embed_lr,
        )
    if world_size > 1:
        model = DistributedDataParallel(
            model,
            device_ids=[device.index],
            broadcast_buffers=False,
            find_unused_parameters=True,
        )
    if parameter_groups is None:
        parameter_groups = [
            {
                "name": "default",
                "params": [
                    parameter for parameter in model.parameters() if parameter.requires_grad
                ],
                "lr": args.learning_rate,
            }
        ]
    optimizer = torch.optim.AdamW(
        parameter_groups,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = None
    if args.scheduler == "cosine":
        optimizer_steps_per_epoch = math.ceil(len(loader) / args.accumulation_steps)
        scheduler = cosine_scheduler(
            optimizer,
            total_steps=optimizer_steps_per_epoch * args.epochs,
            warmup_ratio=args.warmup_ratio,
            minimum_learning_rate=args.min_learning_rate,
        )
    trainer_config = Stage1TrainerConfig(
        output_dir=str(args.output_dir),
        epochs=args.epochs,
        accumulation_steps=args.accumulation_steps,
        max_grad_norm=1.0,
        amp=not args.no_amp,
        amp_dtype=args.amp_dtype,
        log_every=args.log_every,
        checkpoint_every=1,
    )
    trainer = Stage1Trainer(
        model,
        optimizer,
        trainer_config,
        device,
        scheduler=scheduler,
        run_config=vars(args),
    )
    history = trainer.fit(loader, validation_loader=validation_loader, resume=args.resume)
    if rank == 0:
        logging.info("Stage 1 %s validation complete: %s", args.mode, history[-1])
    if distributed.is_initialized():
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
