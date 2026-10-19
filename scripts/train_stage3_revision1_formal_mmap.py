#!/usr/bin/env python3
"""Run the locked Stage 3 formal trainer with a shared mmap input cache."""

from __future__ import annotations

import resource
import time
from argparse import Namespace
from typing import Any

import torch

from agrimoe.data.mmap_cache import load_private_mmap_cache

try:
    from scripts import train_stage3_revision1_formal as formal_trainer
    from scripts.train_stage2_vlm_acceptance import (
        build_cache_provenance,
        validate_cache_provenance,
    )
except ModuleNotFoundError:
    import train_stage3_revision1_formal as formal_trainer
    from train_stage2_vlm_acceptance import (
        build_cache_provenance,
        validate_cache_provenance,
    )


def prepare_mmap_cache(
    args: Namespace,
    device: torch.device,
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Load the accepted cache without creating one private tensor copy per Seed."""

    del device
    if args.rebuild_cache:
        raise ValueError("the formal mmap entry point only accepts an existing cache")
    expected_provenance = build_cache_provenance(args)
    started = time.monotonic()
    payload = load_private_mmap_cache(args.cache_path)
    elapsed_seconds = time.monotonic() - started
    if payload.get("format_version") != 2:
        raise ValueError("the Stage 3 formal mmap cache must use format version 2")
    validate_cache_provenance(payload.get("provenance"), expected_provenance)

    # Runtime metadata documents the storage optimization without changing data identity.
    runtime_provenance = dict(expected_provenance)
    runtime_provenance["runtime_cache_loading"] = {
        "mode": "torch_load_mmap_map_private_v1",
        "copy_policy": "copy-on-write",
        "elapsed_seconds": elapsed_seconds,
        "max_rss_mib_after_load": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024,
    }
    return payload["train"], payload["val"], runtime_provenance


def main() -> None:
    """Inject only the audited cache loader, then execute the frozen trainer."""

    formal_trainer.prepare_cache = prepare_mmap_cache
    formal_trainer.main()


if __name__ == "__main__":
    main()
