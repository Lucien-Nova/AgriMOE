#!/usr/bin/env python3
"""Stress-test concurrent read access to one mmap-backed Stage 2 cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import resource
import time
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.mmap_cache import load_private_mmap_cache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def audit_worker(request: tuple[str, int]) -> dict[str, Any]:
    """Load and touch every tensor storage from one independent process."""

    cache_path, worker_index = request
    # Small per-sample reductions are faster and safer without nested thread pools.
    torch.set_num_threads(1)
    started = time.monotonic()
    payload = load_private_mmap_cache(cache_path)
    loaded = time.monotonic()
    sample_digest = hashlib.sha256()
    tensor_sum = 0.0
    tensor_numel = 0
    tensor_nan_count = 0
    tensor_infinite_count = 0
    samples = payload["train"] + payload["val"]
    for sample in samples:
        sample_digest.update(sample.stage2.sample_id.encode())
        sample_digest.update(b"\0")
        stage2 = sample.stage2
        tensors = (
            stage2.visual_tokens,
            stage2.modality_ids,
            stage2.text_embedding,
            stage2.token_type_ids,
            stage2.token_wavelengths,
        )
        for tensor in tensors:
            # Summation faults every mapped storage page instead of testing metadata only.
            values = tensor.to(dtype=torch.float64)
            tensor_sum += float(
                torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).sum()
            )
            tensor_nan_count += int(torch.isnan(values).sum())
            tensor_infinite_count += int(torch.isinf(values).sum())
            tensor_numel += tensor.numel()
    touched = time.monotonic()
    return {
        "worker_index": worker_index,
        "train_sample_count": len(payload["train"]),
        "development_sample_count": len(payload["val"]),
        "sample_order_sha256": sample_digest.hexdigest(),
        "tensor_numel": tensor_numel,
        "tensor_sum": tensor_sum,
        "tensor_nan_count": tensor_nan_count,
        "tensor_infinite_count": tensor_infinite_count,
        "load_seconds": loaded - started,
        "touch_seconds": touched - loaded,
        "total_seconds": touched - started,
        "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def main() -> None:
    args = parse_args()
    if args.workers < 2:
        raise ValueError("concurrency preflight requires at least two workers")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite mmap preflight: {args.output}")
    context = multiprocessing.get_context("spawn")
    requests = [(str(args.cache.resolve()), index) for index in range(args.workers)]
    with context.Pool(processes=args.workers) as pool:
        workers = pool.map(audit_worker, requests)

    identity_fields = (
        "train_sample_count",
        "development_sample_count",
        "sample_order_sha256",
        "tensor_numel",
        "tensor_sum",
        "tensor_nan_count",
        "tensor_infinite_count",
    )
    checks = {
        "all_workers_completed": len(workers) == args.workers,
        "all_workers_observed_identical_content": all(
            len({worker[field] for worker in workers}) == 1 for field in identity_fields
        ),
        "expected_formal_sample_counts": all(
            worker["train_sample_count"] == 24_000
            and worker["development_sample_count"] == 2_400
            for worker in workers
        ),
    }
    report = {
        "format_version": 1,
        "stage": "Stage 3 shared mmap cache concurrency preflight",
        "cache_path": str(args.cache.resolve()),
        "worker_count": args.workers,
        "loader": "torch_load_mmap_map_private_v1",
        "checks": checks,
        "passed": all(checks.values()),
        "workers": workers,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise RuntimeError(f"mmap cache concurrency preflight failed: {checks}")


if __name__ == "__main__":
    main()
