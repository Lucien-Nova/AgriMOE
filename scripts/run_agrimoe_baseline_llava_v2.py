"""Reference-free, frozen native baseline inference on the registered RGB Development cohort."""

from __future__ import annotations

import argparse
from dataclasses import replace
import fcntl
import hashlib
import importlib.metadata
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REQUEST_SHA = "60708fc0421920be33984375ec53ed68f9446346c5e0b1a626375a5ca1c37d7e"
REFERENCE_SHA = "c4bca8d8d097c96a1dbcf6030127f0b5f4eab53be68766f339df5a1844ea3e77"
MODELS = ("llava_v1_5_7b",)
COUNTS = {"AgroInstruct": 1200, "CDDM": 1126, "EarthVQA": 1200, "PlantExpertVQA": 1157}
FIELDS = {
    "sample_id", "question_id", "dataset", "partition", "task_category", "answer_mode",
    "prompt", "options", "valid_letters", "image_paths", "image_sha256",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve(path: str) -> Path:
    return (ROOT / path).resolve()


def checked(entry: dict[str, Any]) -> Path:
    path = resolve(entry["path"])
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Frozen external artifact drift: {path}")
    return path


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def validate_policy(config: dict[str, Any]) -> None:
    fixed = {
        "status": "AGRIMOE_NATIVE_BASELINE_LLAVA_V2_REGISTERED", "sample_count": 192,
        "parameter_updates": 0, "test_allowed": False, "holdout_allowed": False,
        "w36_allowed": False, "reference_passed_to_model": False,
        "batch_size": 1, "seed": 20260830,
        "gpu_uuid": "GPU-cda6fe81-63da-c256-362d-226bd355b6e1",
        "comparison_track": "official_base_vs_domain_trained_not_equal_budget_track_b",
    }
    if any(config.get(k) != v for k, v in fixed.items()):
        raise PermissionError("External runner requires the complete non-Test frozen contract")
    if set(config["models"]) != set(MODELS):
        raise ValueError("All four P0 models must be registered")
    if config["requests"]["sha256"] != REQUEST_SHA:
        raise PermissionError("Requests differ from the full audited RGB Development cohort")
    if config["references"]["sha256"] != REFERENCE_SHA:
        raise PermissionError("Scoring references differ from the audited Development cohort")


def validate_requests(rows: list[dict[str, Any]], *, full_cohort: bool = True) -> None:
    for row in rows:
        if set(row) != FIELDS or set(row["prompt"]) != {"system", "user", "max_new_tokens"}:
            raise ValueError("Unexpected model-input fields; no labels or source paths allowed")
        if row["partition"] != "development" or row["dataset"] not in COUNTS:
            raise PermissionError("Only RGB Development requests are permitted")
        if len(row["image_paths"]) != 1 or len(row["image_sha256"]) != 1:
            raise ValueError("The frozen common cohort requires exactly one RGB image per question")
        if not row["prompt"]["user"].strip() or not 0 < row["prompt"]["max_new_tokens"] <= 96:
            raise ValueError("Invalid frozen prompt")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate RGB Development sample identity")
    if full_cohort and len(rows) != 192:
        raise ValueError("Incomplete fixed baseline subset")


def verify_tree(tree: dict[str, Any]) -> None:
    root = resolve(tree["root"])
    actual = {str(p.relative_to(root)) for p in root.rglob("*.py") if p.is_file()}
    if actual != set(tree["files"]):
        raise ValueError(f"Runtime source tree topology drift: {root}")
    for relative, sha in tree["files"].items():
        checked({"path": str(root / relative), "sha256": sha})


def request_identity(row: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def resume_rows(path: Path, requests: list[dict[str, Any]], model_id: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) > len(requests):
        raise ValueError("Resume contains excess rows")
    for row, request in zip(rows, requests):
        if (row.get("sample_id") != request["sample_id"] or row.get("model_id") != model_id
                or row.get("request_sha256") != request_identity(request)
                or not isinstance(row.get("prediction"), str)):
            raise ValueError("Resume model, sample, image or prompt identity drift")
    return rows


def model_input(row: dict[str, Any]):
    from agrimoe.evaluation.formal_runner import FormalInferenceSample
    from agrimoe.evaluation.formal_vlm import FormalPrompt

    validate_requests([row], full_cohort=False)
    prompt = FormalPrompt(**row["prompt"], answer_mode=row["answer_mode"],
                          options=tuple(row["options"]), valid_letters=tuple(row["valid_letters"]))
    # The registered request pack has 24 prompts containing a legacy image marker.
    # LLaVA native prompt construction adds exactly one marker itself, so remove only
    # this model-specific marker to maintain one image token per one image tensor.
    if "<image>" in prompt.user:
        prompt = replace(prompt, user=prompt.user.replace("<image>", "").strip())
    sample = FormalInferenceSample(
        sample_id=row["sample_id"], question_id=row["question_id"], dataset=row["dataset"],
        split="development", task_category=row["task_category"], question=prompt.user,
        image_paths=tuple(Path(p) for p in row["image_paths"]), answer_mode=prompt.answer_mode,
        options=prompt.options, valid_letters=prompt.valid_letters,
    )
    return sample, prompt


def join_references(predictions, requests, references):
    if len(predictions) != len(requests) or len(references) != len(requests):
        raise ValueError("Scoring must cover the entire completed inference cohort")
    lookup = {row["sample_id"]: row for row in references}
    if len(lookup) != len(references) or set(lookup) != {r["sample_id"] for r in requests}:
        raise ValueError("Scoring reference identity mismatch")
    rows = []
    for prediction, request in zip(predictions, requests):
        gold = lookup[request["sample_id"]]
        for field in ("sample_id", "dataset", "task_category", "answer_mode", "options",
                      "valid_letters"):
            if gold[field] != request[field]:
                raise ValueError("Scoring reference task/format identity mismatch")
        if prediction["sample_id"] != request["sample_id"]:
            raise ValueError("Scoring prediction order mismatch")
        rows.append({**gold, "prediction": prediction["prediction"]})
    return rows


def load_adapter(model_id, specification):
    from agrimoe.models.formal_vlm import (
        GeoChatFormalAdapter,
        Llava15FormalAdapter,
        Qwen25VLFormalAdapter,
    )

    kwargs = {key: resolve(specification[key]) for key in
              ("source_root", "vision_tower_path") if key in specification}
    if model_id == "llava_v1_5_7b":
        cls = Llava15FormalAdapter
    elif model_id == "qwen2_5_vl_3b_instruct":
        cls = Qwen25VLFormalAdapter
        kwargs.update(min_pixels=50176, max_pixels=200704)
    else:
        cls = GeoChatFormalAdapter
    return cls(resolve(specification["path"]), model_id=model_id, device="cuda:0", **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("External execution config hash mismatch")
    config = json.loads(args.config.read_text())
    validate_policy(config)
    for name, version in config["packages"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Runtime package drift: {name}")
    for entry in config["implementation"]:
        checked(entry)
    for tree in config["shared_source_trees"]:
        verify_tree(tree)
    spec = config["models"][args.model]
    for entry in spec["identity_files"]:
        checked(entry)
    for tree in spec.get("source_trees", []):
        verify_tree(tree)
    requests = [json.loads(line) for line in checked(config["requests"]).read_text().splitlines()]
    validate_requests(requests)
    checked(config["references"])  # Hash bytes only; gold is parsed after the model is destroyed.
    seen = set()
    for row in requests:
        key = (row["image_paths"][0], row["image_sha256"][0])
        if key not in seen:
            checked({"path": key[0], "sha256": key[1]})
            seen.add(key)
    preflight = {"status": "EXTERNAL_DEVELOPMENT_PREFLIGHT_PASS", "model": args.model,
                 "sample_count": len(requests), "unique_images": len(seen),
                 "parameter_updates": 0, "test_forwards": 0}
    print(json.dumps(preflight), flush=True)
    if args.audit_only:
        return

    import gc
    import random

    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("External Development execution requires the authorized GPU1")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["gpu_uuid"]:
        raise PermissionError("Launch through the UUID-locked GPU1 queue")
    output = resolve(spec["output"])
    identity = {"config_sha256": args.sha256, "model_id": args.model}
    if args.resume:
        if json.loads((output / "identity.json").read_text()) != identity:
            raise ValueError("Resume execution identity mismatch")
        if (output / "completion.json").exists():
            raise FileExistsError("Completed external inference cannot be resumed")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "identity.json", identity)
    guard = (output / "execution.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def status(phase, **values):
        state = {"phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(),
                 "model_id": args.model, "parameter_updates": 0, "test_forwards": 0, **values}
        write_json(output / "state.json", state)
        print(json.dumps(state), flush=True)

    try:
        status("LOADING")
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        adapter = load_adapter(args.model, spec)
        adapter.model.requires_grad_(False).eval()
        adapter.model.generation_config.min_new_tokens = 2
        if adapter.model.generation_config.min_new_tokens != 2:
            raise RuntimeError("Registered minimum generation length was not applied")
        if args.model in MODELS[2:]:
            from scripts.audit_w35_external_native_load import (
                audit_geochat_load,
                restore_legacy_rotary_buffers,
            )

            status("AUDITING_EFFECTIVE_NATIVE_WEIGHTS")
            restoration = restore_legacy_rotary_buffers(adapter, spec)
            write_json(output / "legacy_rotary_restoration.json", restoration)
            write_json(output / "native_load_audit.json", audit_geochat_load(adapter, spec))
        versions = {n: p._version for n, p in adapter.model.named_parameters()}
        predictions_path = output / "predictions.jsonl"
        predictions = resume_rows(predictions_path, requests, args.model)
        status("GENERATING", completed=len(predictions), total=len(requests))
        for row in requests[len(predictions):]:
            checked({"path": row["image_paths"][0], "sha256": row["image_sha256"][0]})
            sample, prompt = model_input(row)
            prediction = adapter.generate(sample, prompt)
            if not isinstance(prediction, str):
                raise TypeError("Adapter must return a string, including empty failed answers")
            result = {"sample_id": row["sample_id"], "model_id": args.model,
                      "request_sha256": request_identity(row), "prediction": prediction}
            with predictions_path.open("a") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            predictions.append(result)
            if len(predictions) % 25 == 0 or len(predictions) == len(requests):
                status("GENERATING", completed=len(predictions), total=len(requests))
        if versions != {n: p._version for n, p in adapter.model.named_parameters()}:
            raise RuntimeError("External model parameters changed during inference")
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
        status("SCORING")
        reference_text = checked(config["references"]).read_text()
        references = [json.loads(line) for line in reference_text.splitlines()]
        rows = join_references(predictions, requests, references)
        from scripts.evaluate_uft_r2s_w24_development_answer_modes import grouped_metrics

        write_json(output / "result.json", {
            "status": "EXTERNAL_RGB_DEVELOPMENT_COMPLETED", "identity": identity,
            "sample_count": len(rows), "metrics": grouped_metrics(rows),
            "predictions_sha256": digest(predictions_path), "policy": config["claims"],
            "parameter_updates": 0, "test_forwards": 0, "reference_passed_to_model": False,
        })
        write_json(output / "completion.json", {
            "status": "EXTERNAL_RGB_DEVELOPMENT_COMPLETED", "identity": identity,
            "sample_count": len(rows), "result_sha256": digest(output / "result.json"),
            "parameter_updates": 0, "test_forwards": 0,
        })
        status("COMPLETED", sample_count=len(rows))
    except Exception as error:
        status("FAILED", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
