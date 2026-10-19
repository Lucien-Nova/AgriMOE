#!/usr/bin/env python3
"""Finalize a completed Stage-4 seed after Unicode nonempty-score remediation."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.trainers.vision_language_trainer import has_alphanumeric_text

try:
    from scripts.train_stage4_formal_seed import choose_epoch
except ModuleNotFoundError:
    from train_stage4_formal_seed import choose_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.seed_dir / "formal_seed_summary.json"
    if output.exists():
        raise FileExistsError("formal seed summary already exists")
    history = [
        json.loads(line)
        for line in (args.seed_dir / "history.jsonl").read_text().splitlines()
    ]
    remediated = copy.deepcopy(history)
    generation_hashes = {}
    for record in remediated:
        epoch = record["epoch"] + 1
        path = args.seed_dir / f"generation_samples_epoch_{epoch:03d}.json"
        rows = json.loads(path.read_text())
        unicode_rate = sum(
            has_alphanumeric_text(row["prediction"]) for row in rows
        ) / len(rows)
        record["val"]["ascii_nonempty_rate_original"] = record["val"]["nonempty_rate"]
        record["val"]["nonempty_rate"] = unicode_rate
        generation_hashes[str(path)] = sha256_file(path)
    selected = choose_epoch(remediated)
    checkpoint = args.seed_dir / f"checkpoint_epoch_{selected['epoch'] + 1:03d}.pt"
    report = {
        "format_version": 1,
        "scope": "Stage-4 formal seed checkpoint selection; post-training scorer remediation",
        "seed": args.seed,
        "original_history_sha256": sha256_file(args.seed_dir / "history.jsonl"),
        "generation_hashes": generation_hashes,
        "remediation": {
            "problem": "ASCII-only nonempty scoring misclassified valid Chinese generations",
            "solution": "recompute only nonempty_rate with Unicode str.isalnum",
            "predictions_or_checkpoints_changed": False,
        },
        "history": remediated,
        "selected_epoch": selected["epoch"] + 1,
        "selected_checkpoint": str(checkpoint),
        "selected_checkpoint_sha256": sha256_file(checkpoint),
        "selection_metric": "macro_dataset_task_token_f1",
        "tie_break": ["lower macro_dataset_task_loss", "higher routing entropy"],
        "passed": True,
    }
    atomic_write_json(output, report)
    print(json.dumps({"seed": args.seed, "selected_epoch": report["selected_epoch"]}, indent=2))


if __name__ == "__main__":
    main()
