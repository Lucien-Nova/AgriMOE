#!/usr/bin/env python3
from __future__ import annotations

import argparse

import torch

from agrimoe.models.backbones import GFMBackboneAdapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test the AgriMoE GFM adapter")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gfm-source-root", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    adapter = GFMBackboneAdapter(
        args.checkpoint,
        gfm_source_root=args.gfm_source_root,
    ).to(device).eval()
    images = torch.randn(1, 3, 256, 256, device=device)
    with torch.inference_mode():
        output = adapter(images, return_hidden_states=True)
    assert output["tokens"].shape == (1, 64, 1024)
    assert output["pooled"].shape == (1, 1024)
    assert torch.isfinite(output["tokens"]).all()
    print(
        "GFMBackboneAdapter smoke test passed: "
        f"tokens={tuple(output['tokens'].shape)}, pooled={tuple(output['pooled'].shape)}"
    )


if __name__ == "__main__":
    main()

