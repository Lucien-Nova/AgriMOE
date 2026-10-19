#!/usr/bin/env python3
"""Evaluate RGB-to-MSI and MSI-to-RGB retrieval on paired BigEarthNet views."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from agrimoe.data import BigEarthNetMSIPatchDataset, MultimodalCollator, WHUHiPatchDataset
from agrimoe.evaluation import bidirectional_recall_at_k
from agrimoe.models.pretraining import UnifiedStage1Model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--gfm-checkpoint", type=Path, required=True)
    parser.add_argument("--gfm-source-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--hsi-manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = BigEarthNetMSIPatchDataset(
        args.manifest,
        args.split,
        include_derived_rgb=True,
    )
    hsi_dataset = WHUHiPatchDataset(args.hsi_manifest, "train")
    model = UnifiedStage1Model(
        msi_channels=len(dataset.bands),
        hsi_channels=hsi_dataset.raster.header.bands,
        checkpoint_path=str(args.gfm_checkpoint),
        gfm_source_root=str(args.gfm_source_root),
    ).to(device)
    checkpoint = torch.load(args.stage1_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=MultimodalCollator(variable_bands="pad"),
    )

    rgb_features = []
    msi_features = []
    pair_ids = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            rgb = batch.modalities["rgb"]
            msi = batch.modalities["msi"]
            if not isinstance(rgb, torch.Tensor) or not isinstance(msi, torch.Tensor):
                raise ValueError("retrieval batch must contain tensor RGB and MSI views")
            encoded_rgb, encoded_msi = model.encode_rgb_msi(
                rgb,
                msi,
                batch.band_padding_masks["msi"],
            )
            rgb_features.append(encoded_rgb.cpu())
            msi_features.append(encoded_msi.cpu())
            pair_ids.extend(batch.pair_ids)

    metrics = bidirectional_recall_at_k(
        torch.cat(rgb_features),
        torch.cat(msi_features),
        pair_ids,
        pair_ids,
    )
    metrics["sample_count"] = len(pair_ids)
    metrics["random_r@1"] = 1.0 / len(pair_ids)
    metrics["random_r@5"] = min(5.0 / len(pair_ids), 1.0)
    rendered = json.dumps(metrics, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
