#!/usr/bin/env python3
"""Build a reference-free Calibration job for isolated native VLM environments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from agrimoe.data.track_b import load_track_b_manifest
from agrimoe.evaluation.formal_runner import from_track_b_sample, image_layout_text
from agrimoe.evaluation.formal_vlm import build_formal_prompt

ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (ROOT / candidate).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-contract", type=Path, required=True)
    parser.add_argument("--data-contract-sha256", required=True)
    parser.add_argument("--prompt-contract", type=Path, required=True)
    parser.add_argument("--prompt-contract-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def checked_contract(path: Path, expected_sha256: str) -> dict[str, Any]:
    path = path.resolve()
    if file_sha256(path) != expected_sha256:
        raise ValueError(f"contract SHA-256 mismatch: {path}")
    contract = json.loads(path.read_text())
    if contract.get("state") != "FROZEN_TEST_SEALED":
        raise PermissionError(f"contract is not frozen with Test sealed: {path}")
    return contract


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite native Calibration job: {args.output}")
    data_contract = checked_contract(args.data_contract, args.data_contract_sha256)
    prompt_contract = checked_contract(args.prompt_contract, args.prompt_contract_sha256)
    required_modes = {
        "choice",
        "multi_choice",
        "numeric",
        "numeric_range",
        "bbox",
        "short",
        "generation",
    }
    if set(prompt_contract.get("answer_modes", {})) != required_modes:
        raise ValueError("native Calibration prompt contract does not cover all modes")

    samples = []
    for entry in data_contract["calibration"]["manifests"]:
        manifest = resolve(entry["path"])
        if file_sha256(manifest) != entry["sha256"]:
            raise ValueError(f"Calibration manifest drifted: {manifest}")
        loaded = load_track_b_manifest(manifest, dataset=entry["dataset"])
        if len(loaded) != int(entry["records"]):
            raise ValueError(f"Calibration record count drifted: {manifest}")
        samples.extend(from_track_b_sample(sample, split="calibration") for sample in loaded)
    samples.sort(key=lambda sample: (sample.dataset, sample.sample_id))

    records = []
    for sample in samples:
        prompt = build_formal_prompt(
            sample.question,
            answer_mode=sample.answer_mode,
            options=sample.options,
            valid_letters=sample.valid_letters,
            image_layout=image_layout_text(sample),
        )
        records.append(
            {
                "sample_id": sample.sample_id,
                "question_id": sample.question_id,
                "dataset": sample.dataset,
                "answer_mode": sample.answer_mode,
                "image_paths": [str(path.resolve()) for path in sample.image_paths],
                "prompt": {
                    "system": prompt.system,
                    "user": prompt.user,
                    "max_new_tokens": prompt.max_new_tokens,
                },
            }
        )
    payload = {
        "schema_version": 1,
        "scope": "reference-free external native VLM Calibration job",
        "split": "calibration",
        "sealed_test_forward_count": 0,
        "data_contract": {
            "path": str(args.data_contract.resolve()),
            "sha256": args.data_contract_sha256,
        },
        "prompt_contract": {
            "path": str(args.prompt_contract.resolve()),
            "sha256": args.prompt_contract_sha256,
        },
        "record_count": len(records),
        "records": records,
    }
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if '"reference"' in serialized or '"answer"' in serialized:
        raise RuntimeError("reference text crossed the native model trust boundary")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(serialized)
    temporary.replace(args.output)
    print(json.dumps({"status": "PASS", "records": len(records), "output": str(args.output)}))


if __name__ == "__main__":
    main()
