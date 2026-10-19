#!/usr/bin/env python3
"""Evaluate frozen DOFA MSI features with an official-split V2 linear probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from agrimoe.data import BIGEARTHNET_V2_CLASSES, BigEarthNetMSIPatchDataset, MultimodalCollator
from agrimoe.models.backbones import DOFABackboneAdapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--probe-epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=20260724)
    return parser.parse_args()


def load_stage1_visual_weights(adapter: DOFABackboneAdapter, path: Path) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_state = checkpoint.get("model", checkpoint)
    prefix = "visual_encoder."
    visual_state = {
        key[len(prefix) :]: value for key, value in model_state.items() if key.startswith(prefix)
    }
    if not visual_state:
        raise ValueError(f"checkpoint contains no {prefix} parameters: {path}")
    adapter.load_state_dict(visual_state, strict=True)


@torch.no_grad()
def extract_features(
    adapter: DOFABackboneAdapter,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    features = []
    targets = []
    adapter.eval()
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        images = batch.modalities["msi"]
        wavelengths = batch.wavelengths["msi"]
        padding = batch.band_padding_masks["msi"]
        if not all(isinstance(value, torch.Tensor) for value in (images, wavelengths, padding)):
            raise TypeError("BigEarthNet probe requires padded MSI tensors and wavelengths")
        encoded = adapter(images, wavelengths, padding)
        features.append(encoded["pooled"].float().cpu())
        targets.append(torch.stack(batch.targets).float().cpu())
    return torch.cat(features), torch.cat(targets)


def fit_probe(
    train_features: torch.Tensor,
    train_targets: torch.Tensor,
    epochs: int,
    learning_rate: float,
    seed: int,
) -> nn.Linear:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = nn.Linear(train_features.shape[1], train_targets.shape[1]).to(device)
    features = train_features.to(device)
    targets = train_targets.to(device)
    positives = targets.sum(dim=0)
    # Rare V2 labels need positive weighting; clamping prevents a single example dominating.
    pos_weight = ((len(targets) - positives) / positives.clamp_min(1.0)).clamp(max=50.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=learning_rate, weight_decay=1e-4)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(classifier(features), targets)
        loss.backward()
        optimizer.step()
    return classifier.cpu().eval()


@torch.no_grad()
def metrics(
    classifier: nn.Linear, features: torch.Tensor, targets: torch.Tensor
) -> dict[str, float]:
    probabilities = classifier(features).sigmoid().numpy()
    truth = targets.numpy().astype(np.int64)
    predictions = (probabilities >= 0.5).astype(np.int64)
    return {
        "macro_map": float(average_precision_score(truth, probabilities, average="macro")),
        "micro_map": float(average_precision_score(truth, probabilities, average="micro")),
        "macro_f1": float(f1_score(truth, predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(truth, predictions, average="micro", zero_division=0)),
    }


def main() -> None:
    args = parse_args()
    if min(args.batch_size, args.workers + 1, args.probe_epochs) <= 0:
        raise ValueError("batch size, worker setting and probe epochs are invalid")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = DOFABackboneAdapter(
        args.dofa_checkpoint,
        source_root=args.dofa_source_root,
        image_size=224,
        frozen=True,
    )
    if args.stage1_checkpoint is not None:
        load_stage1_visual_weights(adapter, args.stage1_checkpoint)
    adapter = adapter.to(device)
    split_features = {}
    for split in ("train", "val", "test"):
        dataset = BigEarthNetMSIPatchDataset(
            args.manifest,
            split,
            label_index_path=args.labels,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            collate_fn=MultimodalCollator(variable_bands="pad"),
        )
        split_features[split] = extract_features(adapter, loader, device)
    classifier = fit_probe(
        *split_features["train"],
        epochs=args.probe_epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    report = {
        "format_version": 1,
        "encoder": "stage1" if args.stage1_checkpoint is not None else "base_dofa",
        "stage1_checkpoint": str(args.stage1_checkpoint) if args.stage1_checkpoint else None,
        "split_counts": {split: len(values[0]) for split, values in split_features.items()},
        "classes": list(BIGEARTHNET_V2_CLASSES),
        "val": metrics(classifier, *split_features["val"]),
        "test": metrics(classifier, *split_features["test"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
