"""Freeze existing P0 checkpoint identities and local runtimes for W35 Development only."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

from scripts.run_w35_external_development import (
    MODELS,
    REFERENCE_SHA,
    REQUEST_SHA,
    ROOT,
    checked,
    digest,
    resolve,
    validate_policy,
)


def record(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": digest(path)}


def source_tree(path: Path) -> dict:
    files = {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob("*.py"))}
    if not files:
        raise ValueError(f"Empty source tree: {path}")
    return {"root": str(path.resolve()), "files": files}


def registered_files(root: Path, entries: dict) -> list[dict]:
    result = []
    for name, entry in entries.items():
        artifact = {"path": str((root / name).resolve()), "sha256": entry["sha256"]}
        checked(artifact)
        result.append(artifact)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite a frozen external protocol")
    registry = ROOT / "outputs/formal_comparisons_v1/registry"
    qwen_identity = registry / "qwen2_5_vl_3b_model_identity_v1.json"
    llava_identity = registry / "llava_v1_5_7b_model_identity_v1.json"
    upload_identity = registry / "manual_vlm_upload_sha256_v1.json"
    for path, sha in (
        (qwen_identity, "37eec73a5e504fd15edd50a39405d3f562564d07f9e93f8105c2b51904491e7b"),
        (llava_identity, "0ef81b646bf0cf193e3b3c0d255278ed9fd8326cc1769045b4072e7a2abe4b04"),
        (upload_identity, "dadac2edbbc2955e9fac491e1605895abdc3ce15bff0c93cd1163f1fc8c43056"),
    ):
        checked({"path": str(path), "sha256": sha})
    qwen = json.loads(qwen_identity.read_text())
    llava = json.loads(llava_identity.read_text())
    uploads = json.loads(upload_identity.read_text())
    clip_root = Path(llava["vision_tower"]["root"])
    clip_files = registered_files(clip_root, llava["vision_tower"]["files"])
    llava_source = Path(llava["source"]["root"])
    registered_files(llava_source, llava["source"]["files"])
    models = {
        MODELS[0]: {
            "path": qwen["root"], "identity_files": registered_files(
                Path(qwen["root"]), qwen["files"]
            ) + [record(qwen_identity)],
            "native_policy": "bf16, SDPA, greedy, min_pixels=224^2, max_pixels=448^2",
        },
        MODELS[1]: {
            "path": llava["model_root"], "source_root": str(llava_source),
            "vision_tower_path": str(clip_root), "identity_files": registered_files(
                Path(llava["model_root"]), llava["model_files"]
            ) + clip_files + [record(llava_identity)],
            "source_trees": [source_tree(llava_source / "llava")],
            "native_policy": "fp16, native CLIP 336, llava_v1, greedy",
        },
    }
    for model_id, filename, prefix in (
        (MODELS[2], "external_upper_geochat_u0_v1.json", "geochat_7b/GeoChat/GeoChat-7B-weight/"),
        (MODELS[3], "external_upper_skysense_u0_v1.json", "skysensegpt_7b/SkySensneGPT-7B-weight/"),
    ):
        path = ROOT / "configs/formal_comparisons/stage2" / filename
        base = json.loads(path.read_text())
        model = base["model"]
        root = Path(uploads["upload_root"]) / prefix
        if root.resolve() != resolve(model["path"]):
            raise ValueError("GeoChat-family path differs from registered upload")
        entries = {name: value for name, value in uploads["artifacts"].items()
                   if name.startswith(prefix)}
        if not entries:
            raise ValueError("Missing GeoChat-family weight registration")
        models[model_id] = {
            "path": str(root.resolve()), "source_root": str(resolve(model["source_root"])),
            "vision_tower_path": str(clip_root),
            "identity_files": registered_files(Path(uploads["upload_root"]), entries)
            + clip_files + [record(upload_identity), record(path)],
            "source_trees": [source_tree(resolve(model["source_root"]) / "geochat")],
            "native_policy": "fp16, native 504 CLIP interpolation, llava_v1, greedy",
            "source_disclosure": (
                "GeoChat 4850920 plus optional-MPT/local-CLIP/shape compatibility patches; "
                "registered legacy RoPE buffers restored before inference; "
                "exact Python bytes locked, not clean upstream"
            ),
        }
    for model_id, model in models.items():
        model["output"] = f"outputs/w35_external_rgb_development_20260906_v1/{model_id}"
    requests = {
        "path": "outputs/w35_rgb_development_images_20260906_v2/requests.jsonl",
        "sha256": REQUEST_SHA,
    }
    references = {
        "path": "outputs/w35_frozen_goal_audit_20260906_v1/scoring_references.jsonl",
        "sha256": REFERENCE_SHA,
    }
    checked(requests)
    checked(references)
    config = {
        "status": "W35_EXTERNAL_RGB_DEVELOPMENT_REGISTERED",
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "sample_count": 4683, "parameter_updates": 0, "test_allowed": False,
        "holdout_allowed": False, "w36_allowed": False, "reference_passed_to_model": False,
        "batch_size": 1, "seed": 20260830, "gpu_uuid": "GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25",
        "comparison_track": "official_base_vs_domain_trained_not_equal_budget_track_b",
        "requests": requests, "references": references, "models": models,
        "implementation": [record(ROOT / p) for p in (
            "scripts/run_w35_external_development.py",
            "scripts/prepare_w35_external_development_lock.py",
            "scripts/audit_w35_external_native_load.py",
            "scripts/evaluate_uft_r2s_w24_development_answer_modes.py",
        )],
        "shared_source_trees": [source_tree(ROOT / p) for p in (
            "agrimoe/models/formal_vlm", "agrimoe/data", "agrimoe/evaluation"
        )],
        "packages": {name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "peft", "accelerate", "tokenizers", "numpy", "Pillow",
            "huggingface-hub", "safetensors"
        )},
        "claims": {
            "partition": "development", "comparison_scope": "RGB-common only",
            "official_external_base_weights": True, "external_agricultural_updates_in_this_run": 0,
            "agrimoe_training": (
                "Domain-trained W35 with cumulative inherited training; not 752-update Track B"
            ),
            "same_user_prompts_and_caps": True, "same_system_and_chat_templates_as_w35": False,
            "same_native_preprocessing_or_decoder_as_w35": False,
            "external_decoder": (
                "native greedy generation; W35 uses generation plus Train-only candidates"
            ),
            "unknown_external_pretraining_overlap": (
                "No claim of independently audited upstream pretraining decontamination"
            ),
            "formal_test_authorized": False, "w36_used": False,
        },
    }
    validate_policy(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    report = {"config": str(args.output), "sha256": digest(args.output),
              "models": list(models), "parameter_updates": 0, "test_forwards": 0}
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
