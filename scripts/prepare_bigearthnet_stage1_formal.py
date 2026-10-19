#!/usr/bin/env python3
"""Lock formal Stage 1 BigEarthNet train, development, and sealed-test manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

try:
    from scripts.prepare_bigearthnet_v2_subset import archive_members, build_outputs
except ModuleNotFoundError:
    # Direct script execution places scripts/ rather than the project root on sys.path.
    from prepare_bigearthnet_v2_subset import archive_members, build_outputs

PATCH_PATTERN = re.compile(
    r"S2[AB]_MSIL2A_\d{8}T\d{6}_N\d+_R\d{3}_T\d{2}[A-Z]{3}_\d{2}_\d{2}"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--members-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--scan-root", type=Path, action="append", default=[])
    parser.add_argument("--train-count", type=int, default=48000)
    parser.add_argument("--development-count", type=int, default=4096)
    parser.add_argument("--formal-test-count", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260727)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_consumed_patch_ids(roots: list[Path]) -> tuple[set[str], list[str]]:
    """Scan structured project artifacts without opening imagery or binary checkpoints."""

    patch_ids: set[str] = set()
    scanned_files: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in candidates:
            if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
                continue
            text = path.read_text(errors="ignore")
            matches = PATCH_PATTERN.findall(text)
            if matches:
                patch_ids.update(matches)
                scanned_files.append(str(path.resolve()))
    return patch_ids, scanned_files


def output_metadata(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def main() -> None:
    args = parse_args()
    consumed_ids, scanned_files = scan_consumed_patch_ids(args.scan_root)
    requested = {
        "train": args.train_count,
        "val": args.development_count,
        "test": args.formal_test_count,
    }
    manifest, labels, _, summary = build_outputs(
        args.metadata,
        args.data_root,
        requested,
        args.seed,
        excluded_patch_ids=consumed_ids,
    )
    manifest.update(
        {
            "protocol": "stage1-bigearthnet-formal-v1",
            "scope": {
                "train": "Stage 1 optimization",
                "val": "Stage 1 model selection and early stopping",
                "test": "sealed Track A evaluation; no forward before checkpoint freeze",
            },
            "consumed_patch_exclusion_count": len(consumed_ids),
        }
    )

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.labels.parent.mkdir(parents=True, exist_ok=True)
    args.members_dir.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    args.labels.write_text(json.dumps(labels, indent=2) + "\n")

    selected_ids_by_split: dict[str, set[str]] = {split: set() for split in requested}
    member_paths = {}
    for split in requested:
        selected_ids = {
            record["patch_id"] for record in manifest["patches"] if record["split"] == split
        }
        selected_ids_by_split[split] = selected_ids
        member_path = args.members_dir / f"{split}.txt"
        members = [
            member
            for patch_id in sorted(selected_ids)
            for member in archive_members(patch_id)
        ]
        member_path.write_text("\n".join(members) + "\n")
        member_paths[split] = output_metadata(member_path)

    selected_ids = set().union(*selected_ids_by_split.values())
    checks = {
        "selected_counts_match": {
            split: len(ids) for split, ids in selected_ids_by_split.items()
        }
        == requested,
        "selected_splits_are_disjoint": len(selected_ids) == sum(requested.values()),
        "selected_ids_exclude_all_consumed_ids": not selected_ids.intersection(consumed_ids),
        "every_split_covers_all_19_classes": all(
            all(count > 0 for count in counts.values())
            for counts in summary["selected_class_counts"].values()
        ),
        "formal_test_is_sealed": manifest["scope"]["test"].startswith("sealed"),
    }
    audit = {
        "format_version": 1,
        "protocol": "stage1-bigearthnet-formal-v1",
        "checks": checks,
        "passed": all(checks.values()),
        "selection_seed": args.seed,
        "requested_counts": requested,
        "consumed_patch_id_count": len(consumed_ids),
        "artifact_files_containing_consumed_ids": scanned_files,
        "selection_summary": summary,
        "outputs": {
            "manifest": output_metadata(args.manifest),
            "labels": output_metadata(args.labels),
            "members": member_paths,
        },
    }
    if not audit["passed"]:
        raise RuntimeError(f"formal BigEarthNet lock failed: {checks}")
    args.audit.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
