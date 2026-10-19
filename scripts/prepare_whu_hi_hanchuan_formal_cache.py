#!/usr/bin/env python3
"""Build the sealed HanChuan formal-test cache after explicit test authorization."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from agrimoe.data import EnviRaster

try:
    from scripts.prepare_sickle_temporal_vlm_cache import build_visual_tokenizer
    from scripts.prepare_whu_hi_external_vlm_cache import build_pair, encode_question
    from scripts.prepare_whu_hi_spectral_transfer_cache import audit_split
except ModuleNotFoundError:
    from prepare_sickle_temporal_vlm_cache import build_visual_tokenizer
    from prepare_whu_hi_external_vlm_cache import build_pair, encode_question
    from prepare_whu_hi_spectral_transfer_cache import audit_split


LOCKED_PROTOCOL = "whu-hanchuan-sealed-formal-test-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--audit-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.cache_path.exists() or args.audit_path.exists():
        raise FileExistsError("sealed HanChuan formal cache/audit already exists")
    actual_manifest_sha = file_sha256(args.manifest)
    if actual_manifest_sha != args.expected_manifest_sha256:
        raise ValueError("sealed HanChuan manifest SHA-256 mismatch")
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("protocol") != LOCKED_PROTOCOL:
        raise ValueError("formal cache requires the locked HanChuan manifest")
    records = manifest.get("splits", {}).get("formal_test", [])
    if len(records) != 48:
        raise ValueError("formal HanChuan manifest must contain exactly 48 pairs")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    raster = EnviRaster(Path(manifest["source_files"][0]["path"]))
    question_embedding = encode_question(manifest["question"], args.qwen_model, device)
    visual_tokenizer = build_visual_tokenizer(args, device)
    rgb_samples, hsi_samples, audit_records = [], [], []
    for index, record in enumerate(records, start=1):
        rgb, hsi, audit = build_pair(
            record, manifest, raster, visual_tokenizer, question_embedding, device
        )
        rgb_samples.append(rgb)
        hsi_samples.append(hsi)
        audit_records.append(audit)
        print(f"encoded sealed HanChuan pair {index}/48", flush=True)
    checks = audit_split(rgb_samples, hsi_samples, audit_records)
    # HanChuan contains 274 physical bands rather than HongHu's 270.
    # Replace the HongHu-specific audit label with HanChuan's physical 274-band contract.
    checks.pop("hsi_has_270_band_tokens")
    checks["hsi_has_274_band_tokens"] = all(
        int((sample.stage2.token_type_ids == 1).sum()) == 274
        and int(torch.isfinite(sample.stage2.token_wavelengths).sum()) == 274
        for sample in hsi_samples
    )
    checks["formal_pairs_are_48"] = len(rgb_samples) == len(hsi_samples) == 48
    audit = {
        "manifest_sha256": actual_manifest_sha,
        "checks": checks,
        "passed": all(checks.values()),
    }
    if not audit["passed"]:
        raise ValueError(f"HanChuan formal cache audit failed: {checks}")
    payload = {
        "format_version": 1,
        "protocol": LOCKED_PROTOCOL,
        "formal_rgb": rgb_samples,
        "formal_hsi": hsi_samples,
        "audit": {**audit, "records": audit_records},
    }
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    args.audit_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.cache_path)
    args.audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
