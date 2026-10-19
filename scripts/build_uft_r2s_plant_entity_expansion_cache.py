#!/usr/bin/env python3
"""Encode the unused half of the frozen PlantExpert R2 Train manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_torch_save, sha256_file
from agrimoe.models.fusion import MultimodalProjector
from scripts.build_uft_r2s_factor_cache import (
    encode_visuals,
    load_final_visual_tokenizer,
    load_plant_rows,
    plant_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--plant-train-manifest", type=Path, required=True)
    parser.add_argument("--plant-parquet", type=Path, required=True)
    parser.add_argument("--existing-local-cache", type=Path, required=True)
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
        raise FileExistsError(f"refusing to overwrite expansion cache: {args.output}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("expansion protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "PLANT_ENTITY_EXPANSION_CACHE_BUILD":
        raise ValueError("protocol does not authorize expansion encoding")
    paths = {
        "plant_train_manifest": args.plant_train_manifest,
        "plant_parquet": args.plant_parquet,
        "existing_local_cache": args.existing_local_cache,
        "v0_checkpoint": args.v0_checkpoint,
        "r6_run_config": args.r6_run_dir / "run_config.json",
        "u2_checkpoint": args.u2_checkpoint,
        "stage1_checkpoint": args.stage1_checkpoint,
        "dofa_checkpoint": args.dofa_checkpoint,
    }
    for name, path in paths.items():
        if sha256_file(path) != protocol["inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from expansion protocol")
    root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(root / relative) != expected:
            raise ValueError(f"implementation changed after freeze: {relative}")
    return protocol


def load_projector(checkpoint_path: Path, device: torch.device) -> MultimodalProjector:
    """Load only the frozen visual Projector tensors from the W3 parent."""

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    prefix = "stage2_model.query_model.visual_projector."
    state = {
        name.removeprefix(prefix): value
        for name, value in payload["model_state"].items()
        if name.startswith(prefix)
    }
    projector = MultimodalProjector(256, 128)
    projector.load_state_dict(state, strict=True)
    return projector.to(device).requires_grad_(False).eval()


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    manifest = json.loads(args.plant_train_manifest.read_text())
    question_ids = {record["question_id"] for record in manifest["records"]}
    rows = load_plant_rows(args.plant_parquet, question_ids)
    all_records = plant_records(
        args.plant_train_manifest, "R2-Train-Expansion", 1000, rows
    )
    existing = torch.load(args.existing_local_cache, map_location="cpu", weights_only=False)
    used_ids = set(existing["partitions"]["train"]["sample_ids"])
    records = [record for record in all_records if record["sample_id"] not in used_ids]
    if len(records) != int(protocol["selection"]["expected_unused_images"]):
        raise ValueError(f"unexpected unused Plant image count: {len(records)}")
    if {record["sample_id"] for record in records} & used_ids:
        raise ValueError("expansion records overlap the existing entity cache")
    device = torch.device("cuda")
    visual_args = SimpleNamespace(
        stage1_checkpoint=args.stage1_checkpoint,
        dofa_checkpoint=args.dofa_checkpoint,
        dofa_source_root=args.dofa_source_root,
        u2_checkpoint=args.u2_checkpoint,
        r6_run_dir=args.r6_run_dir,
    )
    visual, adapter, visual_audit = load_final_visual_tokenizer(visual_args, device)
    encoded = encode_visuals(records, visual, adapter, device, args.batch_size)
    projector = load_projector(args.v0_checkpoint, device)
    projected = []
    with torch.no_grad():
        for start in range(0, len(records), 64):
            stop = start + 64
            projected.append(
                projector(
                    encoded["visual_tokens"][start:stop].to(device),
                    encoded["visual_mask"][start:stop].to(device),
                    encoded["modality_ids"][start:stop].to(device),
                    encoded["token_type_ids"][start:stop].to(device),
                ).to(torch.bfloat16).cpu()
            )
    output = {
        "format_version": 1,
        "scope": "UFT-R2-S unused Plant Train entity expansion",
        "protocol_sha256": args.protocol_sha256,
        "records": records,
        "projected_visual": torch.cat(projected),
        "visual_mask": encoded["visual_mask"],
        "policy": {
            "existing_train_overlap": 0,
            "calibration_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
            "parameter_updates": 0,
        },
        "visual_audit": visual_audit,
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
