#!/usr/bin/env python3
"""Encode frozen W18-D identities with the unchanged U2 visual chain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_torch_save, sha256_file
from scripts.build_uft_r2s_factor_cache import encode_visuals, load_final_visual_tokenizer
from scripts.build_uft_r2s_plant_entity_expansion_cache import load_projector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--v0-checkpoint", type=Path, required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W18-D cache protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "W18D_CONFIRMATION_CACHE_BUILD_ONLY":
        raise ValueError("protocol does not authorize W18-D feature extraction")
    if args.batch_size != int(protocol["encoding"]["batch_size"]):
        raise ValueError("W18-D cache batch size differs from protocol")
    locked = {
        "manifest": args.manifest,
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
            raise ValueError(f"{name} differs from the W18-D cache protocol")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"W18-D cache implementation changed: {relative}")
    return protocol


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("status") != "W18D_CONFIRMATION_IDENTITIES_FROZEN":
        raise ValueError("W18-D confirmation identities are not frozen")
    if manifest.get("protocol_sha256") != protocol["parent"]["identity_protocol_sha256"]:
        raise ValueError("W18-D identity protocol differs from cache protocol")
    image_hashes = [record["image_sha256"] for record in manifest["records"]]
    if len(set(image_hashes)) != len(image_hashes):
        raise ValueError("W18-D confirmation manifest reuses image content")

    # Keep the frozen manifest order so later domain masks remain bit-for-bit reproducible.
    records = [
        {
            "sample_id": f"w18d-confirm:{record['question_id']}",
            "image_path": record["image_path"],
            "image_sha256": record["image_sha256"],
            "pair_id": f"w18d-confirm-image:{record['image_sha256']}",
            "dataset": "PlantExpertVQA-W18D-confirmation",
        }
        for record in manifest["records"]
    ]
    if len(records) != int(protocol["encoding"]["expected_count"]):
        raise ValueError("W18-D manifest count differs from cache protocol")
    device = torch.device("cuda")
    visual_args = SimpleNamespace(
        stage1_checkpoint=args.stage1_checkpoint,
        dofa_checkpoint=args.dofa_checkpoint,
        dofa_source_root=args.dofa_source_root,
        u2_checkpoint=args.u2_checkpoint,
        r6_run_dir=args.r6_run_dir,
    )
    visual, rgb_adapter, visual_audit = load_final_visual_tokenizer(visual_args, device)
    encoded = encode_visuals(records, visual, rgb_adapter, device, args.batch_size)
    projector = load_projector(args.v0_checkpoint, device)
    projected = []
    # Projection is deliberately separate from the candidate heads; this cache build cannot
    # reveal either W17 control predictions or D3 candidate predictions.
    with torch.no_grad():
        for start in range(0, len(records), 64):
            stop = start + 64
            projected.append(
                projector(
                    encoded["visual_tokens"][start:stop].to(device),
                    encoded["visual_mask"][start:stop].to(device),
                    encoded["modality_ids"][start:stop].to(device),
                    encoded["token_type_ids"][start:stop].to(device),
                )
                .to(torch.bfloat16)
                .cpu()
            )
    projected_visual = torch.cat(projected)
    expected_shape = tuple(protocol["encoding"]["expected_projected_shape"])
    if tuple(projected_visual.shape) != expected_shape:
        raise ValueError(
            f"unexpected W18-D projected shape: {tuple(projected_visual.shape)}"
        )
    if projected_visual.dtype != torch.bfloat16 or not torch.isfinite(projected_visual).all():
        raise ValueError("W18-D projected features must be finite bfloat16 tensors")
    if encoded["visual_mask"].shape != projected_visual.shape[:2]:
        raise ValueError("W18-D visual mask shape differs from projected features")
    if not encoded["visual_mask"].all():
        raise ValueError("W18-D RGB cache unexpectedly contains padded visual tokens")

    output = {
        "format_version": 1,
        "scope": "W18-D frozen independent confirmation features",
        "protocol_sha256": args.protocol_sha256,
        "manifest_sha256": sha256_file(args.manifest),
        "records": manifest["records"],
        "projected_visual": projected_visual,
        "visual_mask": encoded["visual_mask"],
        "visual_audit": visual_audit,
        "policy": {
            "parameter_updates": 0,
            "candidate_or_control_head_forwards": 0,
            "calibration_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
        },
    }
    atomic_torch_save(args.output, output)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "sha256": sha256_file(args.output),
                "count": len(records),
                "shape": list(output["projected_visual"].shape),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
