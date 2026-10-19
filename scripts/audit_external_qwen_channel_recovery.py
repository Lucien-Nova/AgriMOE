"""CPU-only image/header/processor compatibility audit, with no Test model forwards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from scripts import external_qwen_channel_recovery as core
from scripts.run_external_track_b_test import load_lock


def processor_probe(processor) -> dict:
    import numpy as np
    import torch
    from PIL import Image

    fixed = core.ChannelsLastProcessor(processor)

    def call(images, implementation):
        messages = [
            {
                "role": "user",
                "content": [
                    *({"type": "image", "image": "local-fixture"} for _ in images),
                    {"type": "text", "text": "Describe the supplied image(s)."},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return implementation(text=[text], images=images, return_tensors="pt")

    def equal(left, right):
        return set(left) == set(right) and all(torch.equal(left[k], right[k]) for k in left)

    def fixture(height, width, mode="RGB"):
        values = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
        return Image.fromarray(values, mode="RGB").convert(mode).convert("RGB")

    normals = [
        fixture(8, 9),
        fixture(9, 1),
        fixture(9, 3),
        fixture(20, 31, "L"),
        fixture(16, 25, "P"),
        fixture(11, 17, "RGBA"),
    ]
    normal_checks = [equal(call([im], processor), call([im], fixed)) for im in normals]
    if not all(normal_checks):
        raise ValueError("Normal RGB-converted processor inputs changed")
    tiny = fixture(1, 1, "P")
    try:
        call([tiny], processor)
    except ValueError as error:
        tiny_error = str(error)
    else:
        raise ValueError("Expected the legacy1x1 normalization failure")
    if "mean must have 1 elements" not in tiny_error:
        raise ValueError("Legacy1x1 failed for an unexpected reason")
    repaired = call([tiny], fixed)
    if not torch.isfinite(repaired["pixel_values"]).all():
        raise ValueError("Repaired1x1 input is not finite")
    h3 = fixture(3, 5)
    if equal(call([h3], processor), call([h3], fixed)):
        raise ValueError("Expected silent old/newH=3 layout difference")
    multi_normal_exact = equal(call(normals[:3], processor), call(normals[:3], fixed))
    if not multi_normal_exact:
        raise ValueError("Normal multi-image inputs changed")
    for images in ([tiny, normals[0]], [normals[0], tiny], [h3, normals[0]]):
        batch = call(images, fixed)
        individuals = [call([im], fixed) for im in images]
        for name in ("pixel_values", "image_grid_thw"):
            if not torch.equal(batch[name], torch.cat([v[name] for v in individuals], dim=0)):
                raise ValueError("Fixed multi-image patches/grids changed source order")
    return {
        "normal_single_exact_count": len(normals),
        "normal_multi_exact": True,
        "legacy_1x1_error": tiny_error,
        "fixed_1x1_finite": True,
        "legacy_3x5_silent_difference_detected": True,
        "multi_image_order_checks": 3,
        "model_forwards": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("Audit requires CPU-only visibility")
    c = core.read_bound({"path": str(args.config), "sha256": args.sha256})
    core.require_fields(
        c,
        {
            "status": "EXTERNAL_QWEN_CHANNEL_AUDIT_REGISTERED",
            "sample_count": core.TOTAL,
            "prefix_count": core.PREFIX_COUNT,
            "model_forwards": 0,
            "parameter_updates": 0,
        },
        "Audit registration",
    )
    if (
        core.checked(c["source_lock"]) != core.SOURCE_LOCK
        or c["source_lock"]["sha256"] != core.SOURCE_SHA
    ):
        raise ValueError("Only the frozenr2 source is permitted")
    for entry in c["implementation"] + c["runtime_sources"]:
        core.checked(entry)
    lock = load_lock(core.SOURCE_LOCK, core.SOURCE_SHA)
    out = core.local_output(c["output"])
    out.mkdir(parents=True, exist_ok=False)
    from PIL import Image
    from transformers import AutoProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    base = core.read_bound(c["model_config"])
    model = base["model"]
    from scripts import run_track_b_qwen_unified as qwen_base

    qwen_base.verify_model_identity(base)
    processor = AutoProcessor.from_pretrained(
        core.ROOT / model["path"],
        local_files_only=True,
        trust_remote_code=True,
        min_pixels=model["min_pixels"],
        max_pixels=model["max_pixels"],
        use_fast=False,
    )
    probes = processor_probe(processor)
    records, images, changed_records, geometry_errors = [], {}, [], []
    identities, counts = set(), Counter()
    public_digest = hashlib.sha256()
    for entry in lock["manifests"]:
        manifest = core.read_bound(entry)
        if len(manifest["records"]) != entry["records"]:
            raise ValueError("Manifest length differs")
        for record in manifest["records"]:
            identity = core.public_identity(manifest["dataset"], manifest["split"], record)
            if identity in identities:
                raise ValueError("Duplicate dataset/split/question identity")
            identities.add(identity)
            refs = record["images"]
            if not refs or [im["index"] for im in refs] != list(range(len(refs))):
                raise ValueError("Missing or reordered image references")
            paths = []
            for ref in refs:
                path = Path(ref["path"]).resolve()
                key = str(path)
                if key not in images:
                    core.checked({"path": key, "sha256": ref["sha256"]})
                    with Image.open(path) as im:
                        info = {
                            "path": key,
                            "sha256": ref["sha256"],
                            "source_mode": im.mode,
                            **core.converted_rgb_layout(*im.size),
                        }
                    try:
                        info["fixed_resized_hw"] = list(
                            smart_resize(
                                info["height"],
                                info["width"],
                                factor=processor.image_processor.patch_size
                                * processor.image_processor.merge_size,
                                min_pixels=model["min_pixels"],
                                max_pixels=model["max_pixels"],
                            )
                        )
                    except ValueError as error:
                        info["geometry_error"] = str(error)
                        geometry_errors.append(info)
                    images[key] = info
                if images[key]["sha256"] != ref["sha256"]:
                    raise ValueError("Same image path bound to different source hashes")
                paths.append(key)
            row = {
                "position": len(records),
                "dataset": identity[0],
                "split": identity[1],
                "question_id": identity[2],
                "sample_id": str(record["sample_id"]),
                "task_category": str(record["task_category"]),
                "image_paths": paths,
            }
            records.append(row)
            counts[identity[0]] += 1
            changes = [i for i, p in enumerate(paths) if images[p]["input_format_changes"]]
            if changes:
                changed_records.append({**row, "changed_image_indices": changes})
            public_digest.update((json.dumps(row, sort_keys=True) + "\n").encode())
        print(
            f"AUDITED {entry['name']} total_records={len(records)} unique_images={len(images)}",
            flush=True,
        )
    if len(records) != core.TOTAL:
        raise ValueError("Full retained input coverage differs")
    prefix_checks = {}
    for seed in core.SEEDS:
        job = f"qwen_{seed}"
        identity = core.read_bound(c["prefix_identities"][job])
        core.require_fields(
            identity,
            {
                "lock_sha256": core.SOURCE_SHA,
                "job": job,
                "training_summary_sha256": lock["jobs"][job]["training_summary"]["sha256"],
            },
            "Frozen prefix identity",
        )
        path = core.checked(c["prefixes"][job])
        if path != (core.ROOT / lock["jobs"][job]["output"] / "predictions.jsonl").resolve():
            raise ValueError("Prefix path is not the original frozen job")
        count = 0
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n") or not line.strip() or count >= core.PREFIX_COUNT:
                    raise ValueError("Prefix contains partial/blank/extra rows")
                row = json.loads(line)
                core.validate_prefix_row(
                    row, records[count], model_id=lock["jobs"][job]["model_id"]
                )
                count += 1
        if count != core.PREFIX_COUNT:
            raise ValueError("Unexpected source prefix length")
        prefix_checks[job] = {
            "public_identity_order_verified": count,
            "prediction_sha256": c["prefixes"][job]["sha256"],
        }
    prefix_changed = [r for r in changed_records if r["position"] < core.PREFIX_COUNT]
    import torch

    affected_image_checks = []
    for info in images.values():
        if not info["input_format_changes"] or "geometry_error" in info:
            continue
        with Image.open(info["path"]) as im:
            rgb = im.convert("RGB").copy()
        processed = processor.image_processor(
            images=[rgb], input_data_format="channels_last", return_tensors="pt"
        )
        if not torch.isfinite(processed["pixel_values"]).all():
            raise ValueError("Actual affected image produced nonfinite pixels")
        affected_image_checks.append(
            {
                "path": info["path"],
                "sha256": info["sha256"],
                "image_grid_thw": processed["image_grid_thw"].tolist(),
                "fixed_pixels_finite": True,
            }
        )
    image_path = out / "image_inventory.json"
    image_path.write_text(json.dumps(list(images.values()), ensure_ascii=False, indent=2) + "\n")
    report = {
        "status": "EXTERNAL_QWEN_CHANNEL_INPUT_AUDIT_COMPLETED",
        "config_sha256": args.sha256,
        "sample_count": len(records),
        "unique_image_count": len(images),
        "by_dataset": dict(counts),
        "public_identity_sha256": public_digest.hexdigest(),
        "source_lock": c["source_lock"],
        "prefix_count": core.PREFIX_COUNT,
        "prefix_checks": prefix_checks,
        "prefix_changed_records": prefix_changed,
        "changed_records": changed_records,
        "fixed_geometry_errors": geometry_errors,
        "processor_probe": probes,
        "actual_affected_image_checks": affected_image_checks,
        "prefix_reuse_compatible": not prefix_changed and not geometry_errors,
        "image_inventory_sha256": core.digest(image_path),
        "model_forwards": 0,
        "parameter_updates": 0,
        "scope": "Input identity/geometry only. No answers/scores select preprocessing or reuse. "
        "Compatibility uses unchanged RGB conversion and per-image HF inference; "
        "not a claim that old hardware/library execution was bitwise replayed.",
    }
    (out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for entry in c["implementation"] + c["runtime_sources"]:
        core.checked(entry)
    core.checked({"path": str(args.config), "sha256": args.sha256})
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "status",
                    "sample_count",
                    "unique_image_count",
                    "prefix_reuse_compatible",
                    "model_forwards",
                )
            }
        ),
        flush=True,
    )
    print(
        f"prefix_changed={len(prefix_changed)} all_changed={len(changed_records)} "
        f"geometry_errors={len(geometry_errors)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
