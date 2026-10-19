#!/usr/bin/env python3
"""Encode the frozen W13 confirmation identities with the unchanged visual chain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from agrimoe.data.stage4_cache import atomic_torch_save, sha256_file
from agrimoe.models.fusion import MultimodalProjector
from scripts.build_uft_r2s_factor_cache import encode_visuals, load_final_visual_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--v0-checkpoint", type=Path, required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(args.manifest.read_text())
    records = [
        {
            "sample_id": f"w13-confirm:{record['question_id']}",
            "image_path": record["image_path"],
            "image_sha256": record["image_sha256"],
            "pair_id": f"w13-confirm-image:{record['image_sha256']}",
            "dataset": "PlantExpertVQA-W13-confirmation",
        }
        for record in manifest["records"]
    ]
    device = torch.device("cuda")
    visual_args = SimpleNamespace(
        stage1_checkpoint=args.stage1_checkpoint,
        dofa_checkpoint=args.dofa_checkpoint,
        dofa_source_root=args.dofa_source_root,
        u2_checkpoint=args.u2_checkpoint,
        r6_run_dir=args.r6_run_dir,
    )
    visual, adapter, audit = load_final_visual_tokenizer(visual_args, device)
    encoded = encode_visuals(records, visual, adapter, device, args.batch_size)
    payload = torch.load(args.v0_checkpoint, map_location="cpu", weights_only=False)
    prefix = "stage2_model.query_model.visual_projector."
    state = {
        name.removeprefix(prefix): value
        for name, value in payload["model_state"].items()
        if name.startswith(prefix)
    }
    projector = MultimodalProjector(256, 128).to(device).eval().requires_grad_(False)
    projector.load_state_dict(state, strict=True)
    projected = []
    with torch.no_grad():
        for start in range(0, len(records), 64):
            stop = start + 64
            tokens = projector(
                encoded["visual_tokens"][start:stop].to(device),
                encoded["visual_mask"][start:stop].to(device),
                encoded["modality_ids"][start:stop].to(device),
                encoded["token_type_ids"][start:stop].to(device),
            )
            projected.append(tokens.bfloat16().cpu())
    output = {
        "format_version": 1,
        "scope": "W13 unused Train-only confirmation features",
        "manifest_sha256": sha256_file(args.manifest),
        "records": manifest["records"],
        "projected_visual": torch.cat(projected),
        "visual_mask": encoded["visual_mask"],
        "visual_audit": audit,
        "policy": {
            "parameter_updates": 0,
            "calibration_forwards": 0,
            "test_forwards": 0,
        },
    }
    atomic_torch_save(args.output, output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256_file(args.output),
                "shape": list(output["projected_visual"].shape),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
