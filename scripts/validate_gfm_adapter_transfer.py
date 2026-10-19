#!/usr/bin/env python3
"""Validate native GFM and AgriMoE adapter features with UCMerced linear probes."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from agrimoe.models.backbones import GFMBackboneAdapter
from agrimoe.models.heads import LinearProbeHead

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class FeatureComparison:
    max_absolute_difference: float = 0.0
    absolute_difference_sum: float = 0.0
    element_count: int = 0
    cosine_similarity_sum: float = 0.0
    sample_count: int = 0

    def update(self, native: torch.Tensor, adapted: torch.Tensor) -> None:
        difference = (native - adapted).abs()
        self.max_absolute_difference = max(
            self.max_absolute_difference, float(difference.max().item())
        )
        self.absolute_difference_sum += float(difference.sum().item())
        self.element_count += difference.numel()
        similarities = functional.cosine_similarity(native, adapted, dim=-1)
        self.cosine_similarity_sum += float(similarities.sum().item())
        self.sample_count += similarities.numel()

    @property
    def mean_absolute_difference(self) -> float:
        return self.absolute_difference_sum / self.element_count

    @property
    def mean_cosine_similarity(self) -> float:
        return self.cosine_similarity_sum / self.sample_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gfm-source-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("reports/gfm_adapter_validation.md"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((256, 256), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_dataset(data_root: Path, split: str) -> datasets.ImageFolder:
    split_file = data_root / f"uc_merced-{split}.txt"
    image_root = data_root / "UCMerced_LandUse" / "Images"
    if not split_file.is_file():
        raise FileNotFoundError(f"split file not found: {split_file}")
    if not image_root.is_dir():
        raise FileNotFoundError(f"image directory not found: {image_root}")
    valid_names = set(split_file.read_text().splitlines())
    return datasets.ImageFolder(
        image_root,
        transform=build_transform(),
        is_valid_file=lambda path: Path(path).name in valid_names,
    )


def build_native_backbone(gfm_source_root: Path, checkpoint_path: Path) -> nn.Module:
    source_root = str(gfm_source_root.resolve())
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from models.swin_transformer import SwinTransformer
    from utils import remap_pretrained_keys_swin

    model = SwinTransformer(
        img_size=256,
        patch_size=4,
        in_chans=3,
        num_classes=0,
        embed_dim=128,
        depths=[2, 2, 18, 2],
        num_heads=[4, 8, 16, 32],
        window_size=8,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_path_rate=0.1,
        ape=False,
        patch_norm=True,
        use_checkpoint=False,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = {
        key.removeprefix("encoder."): value
        for key, value in checkpoint["model"].items()
        if key.startswith("encoder.")
    }
    state = remap_pretrained_keys_swin(model, state, logging.getLogger("native_gfm"))
    incompatible = model.load_state_dict(state, strict=False)
    unexpected = [key for key in incompatible.unexpected_keys if key != "mask_token"]
    if unexpected:
        raise RuntimeError(f"unexpected native GFM checkpoint keys: {unexpected}")
    return model


def extract_features(
    native: nn.Module,
    adapter: GFMBackboneAdapter,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, FeatureComparison]:
    native_features = []
    adapted_features = []
    labels = []
    comparison = FeatureComparison()
    native.eval()
    adapter.eval()
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            native_batch = native.forward_features(images)
            adapted_batch = adapter(images)["pooled"]
            comparison.update(native_batch, adapted_batch)
            native_features.append(native_batch.cpu())
            adapted_features.append(adapted_batch.cpu())
            labels.append(targets)
    return (
        torch.cat(native_features),
        torch.cat(adapted_features),
        torch.cat(labels),
        comparison,
    )


def train_paired_probes(
    native_train: torch.Tensor,
    adapted_train: torch.Tensor,
    train_labels: torch.Tensor,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
) -> tuple[LinearProbeHead, LinearProbeHead]:
    set_seed(seed)
    native_head = LinearProbeHead(native_train.shape[1], 21).to(device)
    adapted_head = LinearProbeHead(adapted_train.shape[1], 21).to(device)
    adapted_head.load_state_dict(native_head.state_dict())
    native_optimizer = torch.optim.AdamW(
        native_head.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    adapted_optimizer = torch.optim.AdamW(
        adapted_head.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    native_train = native_train.to(device)
    adapted_train = adapted_train.to(device)
    train_labels = train_labels.to(device)

    generator = torch.Generator().manual_seed(seed)
    batch_size = 128
    for _ in range(epochs):
        indices = torch.randperm(len(train_labels), generator=generator, device="cpu").to(device)
        for batch_indices in indices.split(batch_size):
            for head, optimizer, features in (
                (native_head, native_optimizer, native_train),
                (adapted_head, adapted_optimizer, adapted_train),
            ):
                optimizer.zero_grad(set_to_none=True)
                loss = functional.cross_entropy(
                    head(features[batch_indices]), train_labels[batch_indices]
                )
                loss.backward()
                optimizer.step()
    return native_head, adapted_head


def accuracy(head: LinearProbeHead, features: torch.Tensor, labels: torch.Tensor) -> float:
    device = next(head.parameters()).device
    with torch.inference_mode():
        predictions = head(features.to(device)).argmax(dim=-1).cpu()
    return float(predictions.eq(labels).float().mean().mul(100).item())


def write_report(
    path: Path,
    train_comparison: FeatureComparison,
    val_comparison: FeatureComparison,
    native_accuracy: float,
    adapted_accuracy: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "# GFM Adapter Validation",
                "",
                "## Setup",
                "",
                f"- Checkpoint: `{args.checkpoint.resolve()}`",
                f"- Dataset: `{args.data_root.resolve()}`",
                "- Split: official reconstructed UCMerced train/val (1260/420)",
                "- Resize: 256 x 256 bicubic",
                f"- Normalization mean: {IMAGENET_MEAN}",
                f"- Normalization std: {IMAGENET_STD}",
                "- Backbone: frozen GFM Swin-B, final pooled 1024-d feature",
                f"- Linear probe: AdamW, lr={args.learning_rate}, "
                f"weight_decay={args.weight_decay}, epochs={args.epochs}",
                "",
                "## Feature Equivalence",
                "",
                "| Split | Max absolute difference | Mean absolute difference | "
                "Mean cosine similarity |",
                "|---|---:|---:|---:|",
                f"| Train | {train_comparison.max_absolute_difference:.10g} | "
                f"{train_comparison.mean_absolute_difference:.10g} | "
                f"{train_comparison.mean_cosine_similarity:.10g} |",
                f"| Val | {val_comparison.max_absolute_difference:.10g} | "
                f"{val_comparison.mean_absolute_difference:.10g} | "
                f"{val_comparison.mean_cosine_similarity:.10g} |",
                "",
                "## Linear Probe",
                "",
                "| Implementation | UCMerced validation Top-1 |",
                "|---|---:|",
                f"| Native GFM backbone | {native_accuracy:.4f}% |",
                f"| AgriMoE GFMBackboneAdapter | {adapted_accuracy:.4f}% |",
                "| Absolute metric difference | "
                f"{abs(native_accuracy - adapted_accuracy):.6f} pp |",
                "",
                "## Result",
                "",
                "The adapter preserves the native GFM representation and passes Task 6."
                if train_comparison.max_absolute_difference <= 1e-6
                and val_comparison.max_absolute_difference <= 1e-6
                and abs(native_accuracy - adapted_accuracy) <= 1e-6
                else "The adapter differs from native GFM; stop and investigate before continuing.",
                "",
            ]
        )
    )


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    set_seed(args.seed)
    device = torch.device(args.device)
    train_dataset = build_dataset(args.data_root, "train")
    val_dataset = build_dataset(args.data_root, "val")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    native = build_native_backbone(args.gfm_source_root, args.checkpoint).to(device)
    adapter = GFMBackboneAdapter(
        args.checkpoint,
        gfm_source_root=args.gfm_source_root,
        frozen=True,
    ).to(device)
    if any(parameter.requires_grad for parameter in adapter.backbone.parameters()):
        raise RuntimeError("adapter backbone must be frozen for linear probing")

    native_train, adapted_train, train_labels, train_comparison = extract_features(
        native, adapter, train_loader, device
    )
    native_val, adapted_val, val_labels, val_comparison = extract_features(
        native, adapter, val_loader, device
    )
    native_head, adapted_head = train_paired_probes(
        native_train,
        adapted_train,
        train_labels,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=device,
    )
    native_accuracy = accuracy(native_head, native_val, val_labels)
    adapted_accuracy = accuracy(adapted_head, adapted_val, val_labels)
    write_report(
        args.report,
        train_comparison,
        val_comparison,
        native_accuracy,
        adapted_accuracy,
        args,
    )

    print(
        f"features: train max={train_comparison.max_absolute_difference:.3g}, "
        f"val max={val_comparison.max_absolute_difference:.3g}, "
        f"val cosine={val_comparison.mean_cosine_similarity:.10f}"
    )
    print(
        f"linear probe: native={native_accuracy:.4f}%, adapter={adapted_accuracy:.4f}%, "
        f"difference={abs(native_accuracy - adapted_accuracy):.6f} pp"
    )
    if train_comparison.max_absolute_difference > 1e-6:
        raise RuntimeError("training features differ beyond tolerance")
    if val_comparison.max_absolute_difference > 1e-6:
        raise RuntimeError("validation features differ beyond tolerance")
    if abs(native_accuracy - adapted_accuracy) > 1e-6:
        raise RuntimeError("linear-probe metrics differ beyond tolerance")


if __name__ == "__main__":
    main()
