#!/usr/bin/env python3
"""Resume AgriChat on GPU3 with a label-blind 1x1 RGB placeholder compatibility fix."""

from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path

from scripts import resume_agrichat_single_run_gpu3 as parent
from scripts import run_external_single_run_formal_test as runner

STATUS = "AGRICHAT_GPU3_PLACEHOLDER_RESUME_REGISTERED"


def compatible_rgb(image):
    """Make only an ambiguous 1x1 RGB tensor shape unambiguous to the processor."""
    from PIL import Image

    rgb = image.convert("RGB")
    if rgb.size == (1, 1):
        resampling = getattr(Image, "Resampling", Image)
        rgb = rgb.resize((2, 2), resample=resampling.NEAREST)
    return rgb


@contextmanager
def patched_rgb_conversion():
    """Patch the exact conversion call used by the frozen runner, then restore it."""
    from PIL import Image

    original = Image.Image.convert

    def convert(self, mode=None, matrix=None, dither=None, palette=0, colors=256):
        value = original(
            self,
            mode=mode,
            matrix=matrix,
            dither=dither,
            palette=palette,
            colors=colors,
        )
        if mode == "RGB" and value.size == (1, 1):
            resampling = getattr(Image, "Resampling", Image)
            return value.resize((2, 2), resample=resampling.NEAREST)
        return value

    Image.Image.convert = convert
    try:
        yield
    finally:
        Image.Image.convert = original


def validate(config: dict, script: Path) -> None:
    if (
        config.get("status") != STATUS
        or config.get("test_allowed") is not True
        or config.get("holdout_allowed") is not False
        or config.get("model_id") != parent.MODEL_ID
        or config.get("execution_gpu_uuid") != parent.GPU3_UUID
        or config.get("minimum_registered_prefix") != 165975
        or config.get("implementation")
        != {
            "path": "scripts/resume_agrichat_placeholder_gpu3.py",
            "sha256": runner.digest(script),
        }
    ):
        raise PermissionError("AgriChat placeholder continuation contract differs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("run", "finalize"), required=True)
    args = parser.parse_args()
    if runner.digest(args.config) != args.sha256:
        raise ValueError("AgriChat placeholder registration changed")
    config = json.loads(args.config.read_text())
    validate(config, Path(__file__))
    lock, lock_sha = parent.verify_lock(config)
    job = lock["jobs"][parent.MODEL_ID]
    output = runner.resolve(job["output"])
    if args.mode == "finalize":
        if not (output / "predictions_complete.json").is_file():
            raise RuntimeError("AgriChat finalization requires sealed complete predictions")
        runner.finalize_job(lock, lock_sha, parent.MODEL_ID)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != parent.GPU3_UUID:
        raise PermissionError("AgriChat placeholder continuation is GPU3-only")
    records = runner.load_test_job(lock)["records"]
    prefix = runner.read_resume(
        output / "predictions.jsonl",
        records,
        model_id=parent.MODEL_ID,
        checkpoint_sha256=job["checkpoint_artifact"]["sha256"],
    )
    if len(prefix) != config["minimum_registered_prefix"]:
        raise ValueError(f"AgriChat prefix differs: {len(prefix)}")
    failed = records[len(prefix)]
    paths = [Path(path) for path in failed["image_paths"]]
    if not any(path.name == config["registered_placeholder_name"] for path in paths):
        raise ValueError("Registered failing placeholder is not next in the frozen queue")
    runner.atomic_json(
        output / "placeholder_resume_gpu3_20261005_v1.json",
        {
            "status": "PLACEHOLDER_COMPATIBILITY_RESUME",
            "lock_sha256": lock_sha,
            "config_sha256": args.sha256,
            "resume_count": len(prefix),
            "failing_public_identity": {
                key: failed[key] for key in ("dataset", "split", "question_id")
            },
            "transformation": "convert RGB; only 1x1 resized nearest-neighbor to 2x2",
            "parameter_updates": 0,
            "references_read": False,
        },
    )
    parent.install_existing_timm_import_compatibility()
    print(f"AGRICHAT_PLACEHOLDER_RESUMING {len(prefix)}/{len(records)}", flush=True)
    with patched_rgb_conversion():
        runner.run_job(
            lock,
            lock_sha,
            parent.MODEL_ID,
            execution_gpu_uuid=parent.GPU3_UUID,
        )


if __name__ == "__main__":
    main()
