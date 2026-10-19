#!/usr/bin/env python3
"""Run the bounded W35 Native Qwen2.5-VL-7B LoRA fallback pilot on GPU5.

This runner deliberately stops at Native versus Native+LoRA.  It does not install
Stage-1, an AgriMoE wrapper, a Dense FFN replacement, or any MoE module.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
GPU5_UUID = "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82"
STATUS = "W35_NATIVE_DENSE_FALLBACK_REGISTERED"
PILOT_STATUS = "W35_CANDIDATE_HEAD_PILOT_COMPLETE"
FALLBACK_ACTION = "NATIVE_DENSE_FALLBACK_REQUIRED"
RESULT_STATUS = "W35_NATIVE_DENSE_FALLBACK_PILOT_COMPLETE"
PARTITIONS = ("fit", "validation")


class ContractError(ValueError):
    """Raised when a fallback contract is not fail-closed."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_values(values: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(str(value) for value in values)).encode()).hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def resolve_path(value: str | Path | dict[str, Any], *, base: Path = ROOT) -> Path:
    if isinstance(value, dict):
        value = value["path"]
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def artifact_path(value: str | Path | dict[str, Any], *, base: Path = ROOT) -> Path:
    path = resolve_path(value, base=base)
    if not path.is_file():
        raise FileNotFoundError(path)
    if isinstance(value, dict) and value.get("sha256"):
        observed = sha256_file(path)
        if observed != value["sha256"]:
            raise ValueError(f"Artifact SHA-256 mismatch for {path}: {observed}")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("audit", "run"), required=True)
    return parser.parse_args()


def read_config(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    path = path.expanduser().resolve()
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(
            f"Fallback config SHA-256 mismatch: expected={expected_sha256} observed={observed}"
        )
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ContractError("fallback config must be a JSON object")
    config["config_sha256"] = expected_sha256
    config["config_path"] = str(path)
    return config, expected_sha256


def validate_config(config: dict[str, Any]) -> None:
    fixed = {
        "status": STATUS,
        "test_allowed": False,
        "seed": 20261004,
        "gpu_uuid": GPU5_UUID,
        "minimum_free_mib": 30000,
        "memory_fraction": 0.65,
        "smoke_steps": 2,
        "epochs": 1,
        "batch_size": 1,
        "gradient_accumulation": 8,
        "fixed_train_rows": 192,
        "learning_rate": 1e-5,
    }
    for key, expected in fixed.items():
        if config.get(key) != expected:
            raise PermissionError(f"fallback contract differs at {key}: {config.get(key)!r}")
    if config.get("development_allowed", False) is not False:
        raise PermissionError("Development reads are forbidden")
    if config.get("holdout_allowed", False) is not False:
        raise PermissionError("holdout reads are forbidden")
    if config.get("automatic_resume", False) is not False:
        raise PermissionError("automatic resume is forbidden")
    if config.get("automatic_moe", False) is not False:
        raise PermissionError("automatic Module insertion is forbidden")
    if not config.get("model_root"):
        raise ContractError("model_root is required")
    if not config.get("official_model_files"):
        raise ContractError("official_model_files is required")
    if not config.get("primary_output"):
        raise ContractError("primary_output is required")
    if not config.get("fallback_split_dir"):
        raise ContractError("fallback_split_dir is required")
    if not config.get("output") and not config.get("output_dir"):
        raise ContractError("output or output_dir is required")
    lora = config.get("lora")
    if not isinstance(lora, dict):
        raise ContractError("lora must provide alpha, dropout, and target_modules")
    if lora.get("rank") != 16 or not lora.get("target_modules"):
        raise PermissionError("fallback requires LoRA rank 16 and explicit target_modules")
    if float(lora.get("dropout", -1)) < 0 or float(lora.get("alpha", 0)) <= 0:
        raise ContractError("invalid LoRA alpha/dropout")
    if not 0 < float(config["memory_fraction"]) <= 1:
        raise ContractError("memory_fraction must be in (0, 1]")


def _report_path(primary_output: Any) -> Path:
    path = resolve_path(primary_output)
    return path if path.is_file() else path / "pilot_report.json"


def load_primary_gate(config: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    report_path = _report_path(config["primary_output"])
    if not report_path.is_file():
        raise FileNotFoundError(f"primary pilot_report.json is missing: {report_path}")
    report = json.loads(report_path.read_text())
    if (
        report.get("status") != PILOT_STATUS
        or report.get("promote") is not False
        or report.get("next_action") != FALLBACK_ACTION
    ):
        raise PermissionError(
            "Native fallback requires primary status W35_CANDIDATE_HEAD_PILOT_COMPLETE, "
            "promote=false, next_action=NATIVE_DENSE_FALLBACK_REQUIRED"
        )
    return report, report_path


def _partition_file(config: dict[str, Any], split_dir: Path, name: str) -> Path:
    spec = config.get("fallback_files", {}).get(name)
    return artifact_path(spec) if spec else split_dir / f"{name}.json"


def load_public_records(path: Path, *, label: str) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    if payload.get("status") not in {"TRAIN_ONLY_PUBLIC", "W35_NATIVE_DENSE_FALLBACK_PUBLIC"}:
        raise PermissionError(f"{label} is not a public Train partition")
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{label} contains no records")
    for row in records:
        if not isinstance(row, dict) or "answer" in row or "reference" in row:
            raise PermissionError(f"{label} exposes a reference answer")
        if row.get("split") != "train":
            raise PermissionError(f"{label} contains a non-Train row")
        if not row.get("sample_id") or not row.get("image_sha256") or not row.get("image_path"):
            raise ValueError(f"{label} has incomplete public identity")
        if row.get("answer_mode") != "short":
            raise PermissionError(
                "fallback is short-strict only; generation/bbox claims are forbidden"
            )
    sample_ids = [str(row["sample_id"]) for row in records]
    image_shas = [str(row["image_sha256"]) for row in records]
    if len(sample_ids) != len(set(sample_ids)) or len(image_shas) != len(set(image_shas)):
        raise ValueError(f"{label} contains duplicate identity")
    return records


def _load_reference_identity(path: Path, public_ids: set[str], *, label: str) -> None:
    payload = json.loads(path.read_text())
    if payload.get("status") not in {
        "TRAIN_ONLY_REFERENCES",
        "W35_NATIVE_DENSE_FALLBACK_REFERENCES",
    }:
        raise PermissionError(f"{label} is not a Train reference partition")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"{label} contains no records")
    ids = [str(row.get("sample_id")) for row in records]
    if len(ids) != len(set(ids)) or set(ids) != public_ids:
        raise ValueError(f"{label} identities do not match its public partition")
    if any("answer" not in row or "reference" in row for row in records):
        raise ValueError(f"{label} has invalid reference schema")


def load_references(path: Path, public_ids: set[str], *, label: str) -> dict[str, str]:
    _load_reference_identity(path, public_ids, label=label)
    records = json.loads(path.read_text())["records"]
    return {str(row["sample_id"]): str(row["answer"]) for row in records}


def _verify_manifest(
    config: dict[str, Any], split_dir: Path, names: list[str]
) -> dict[str, Any] | None:
    manifest_spec = config.get("fallback_manifest")
    manifest_path = artifact_path(manifest_spec) if manifest_spec else split_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"fallback split manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") not in {
        "W35_CANDIDATE_HEAD_TRAIN_SPLIT_FROZEN",
        "W35_NATIVE_DENSE_FALLBACK_SPLIT_FROZEN",
    }:
        raise PermissionError("fallback split manifest is not a frozen Train split")
    file_hashes = manifest.get("file_sha256", {})
    for name in names:
        path = _partition_file(config, split_dir, name)
        expected = file_hashes.get(path.name)
        if not expected or sha256_file(path) != expected:
            raise ValueError(f"fallback partition changed or unbound: {path}")
    if (
        int(manifest.get("test_forwards", 0)) != 0
        or int(manifest.get("development_forwards", 0)) != 0
    ):
        raise PermissionError("fallback split manifest records Test/Dev forwards")
    return manifest


def discover_primary_public(config: dict[str, Any], partition: str) -> Path:
    explicit = config.get("primary_partitions", {}).get(partition)
    if explicit:
        return artifact_path(explicit)
    root_value = config.get("primary_split_dir", config["primary_output"])
    root = resolve_path(root_value)
    if root.is_file():
        report = json.loads(root.read_text()) if root.name == "pilot_report.json" else {}
        for key in ("split_dir", "primary_split_dir"):
            if report.get(key):
                root = resolve_path(report[key], base=root.parent)
                break
        else:
            root = root.parent
    candidates = [root / f"{partition}_public.json", root / "split" / f"{partition}_public.json"]
    candidates.extend(sorted(root.rglob(f"{partition}_public.json")))
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"primary {partition}_public.json is missing below {root}")


def verify_partition_identity(
    config: dict[str, Any],
    *,
    verify_images: bool = False,
    defer_validation_references: bool = False,
) -> dict[str, Any]:
    """Verify fallback/public/reference identity without choosing rows by answers."""
    split_dir = resolve_path(config["fallback_split_dir"])
    if not split_dir.is_dir():
        raise FileNotFoundError(split_dir)
    names = [str(name) for name in config.get("partitions", PARTITIONS)]
    if names != list(PARTITIONS):
        raise PermissionError("fallback requires exactly fit and validation partitions")
    manifest = _verify_manifest(
        config,
        split_dir,
        [f"{name}_{kind}" for name in names for kind in ("public", "references")],
    )
    public: dict[str, list[dict[str, Any]]] = {}
    references: dict[str, Path] = {}
    for name in names:
        public_path = _partition_file(config, split_dir, f"{name}_public")
        reference_path = _partition_file(config, split_dir, f"{name}_references")
        public[name] = load_public_records(public_path, label=f"fallback {name} public")
        if not reference_path.is_file():
            raise FileNotFoundError(reference_path)
        references[name] = reference_path
        if not (defer_validation_references and name == "validation"):
            _load_reference_identity(
                reference_path,
                {str(row["sample_id"]) for row in public[name]},
                label=f"fallback {name} references",
            )
        if verify_images:
            for row in public[name]:
                image_path = artifact_path(
                    {"path": row["image_path"], "sha256": row["image_sha256"]}
                )
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
    fallback_hashes = {
        name: {str(row["image_sha256"]) for row in rows} for name, rows in public.items()
    }
    if fallback_hashes["fit"] & fallback_hashes["validation"]:
        raise ValueError("fallback fit and validation image SHA sets overlap")

    primary: dict[str, list[dict[str, Any]]] = {}
    primary_hashes: dict[str, set[str]] = {}
    for name in names:
        path = discover_primary_public(config, name)
        rows = load_public_records(path, label=f"primary {name} public")
        primary[name] = rows
        primary_hashes[name] = {str(row["image_sha256"]) for row in rows}
    if primary_hashes["fit"] & primary_hashes["validation"]:
        raise ValueError("primary fit and validation image SHA sets overlap")
    if set().union(*fallback_hashes.values()) & set().union(*primary_hashes.values()):
        raise ValueError("fallback image SHA set overlaps primary fit/validation")
    return {
        "manifest": manifest,
        "fallback": {
            name: {
                "path": str(_partition_file(config, split_dir, f"{name}_public")),
                "record_count": len(public[name]),
                "sample_id_count": len({str(row["sample_id"]) for row in public[name]}),
                "image_sha256_set_sha256": sha256_values(fallback_hashes[name]),
            }
            for name in names
        },
        "primary": {
            name: {
                "path": str(discover_primary_public(config, name)),
                "record_count": len(primary[name]),
                "image_sha256_set_sha256": sha256_values(primary_hashes[name]),
            }
            for name in names
        },
        "fallback_references": {name: str(path) for name, path in references.items()},
        "fallback_records": public,
    }


def require_offline_environment() -> None:
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise OSError("run mode requires HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1")


def _gpu_query() -> tuple[str, int, list[int]]:
    query = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        .strip()
        .splitlines()
    )
    selected = [line for line in query if line.split(",", 1)[0].strip() == GPU5_UUID]
    if len(selected) != 1:
        raise RuntimeError("Physical GPU5 UUID could not be uniquely queried")
    uuid, free = (part.strip() for part in selected[0].split(",", 1))
    apps = (
        subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            text=True,
        )
        .strip()
        .splitlines()
    )
    pids = []
    for line in apps:
        if not line.strip():
            continue
        app_uuid, pid = (part.strip() for part in line.split(",", 1))
        if app_uuid == uuid:
            pids.append(int(pid))
    return uuid, int(free), pids


def require_gpu5(config: dict[str, Any], *, allow_own: bool = False) -> dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU5_UUID:
        raise PermissionError("CUDA_VISIBLE_DEVICES must be the registered GPU5 UUID")
    uuid, free_mib, pids = _gpu_query()
    own_pid = os.getpid()
    foreign = [pid for pid in pids if pid != own_pid]
    if uuid != GPU5_UUID:
        raise PermissionError(f"nvidia-smi exposed {uuid}, not registered GPU5")
    if foreign and config.get("shared_gpu_allowed") is not True:
        raise RuntimeError(f"GPU5 has foreign processes: {foreign}")
    if free_mib < int(config["minimum_free_mib"]):
        raise RuntimeError(
            f"GPU5 has only {free_mib} MiB free; need {config['minimum_free_mib']} MiB"
        )
    return {
        "uuid": uuid,
        "free_mib": free_mib,
        "minimum_free_mib": int(config["minimum_free_mib"]),
        "foreign_compute_pids": foreign,
        "own_pid": own_pid,
    }


def _write_progress(output: Path, config_sha256: str, phase: str, **values: Any) -> None:
    atomic_write_json(
        output / "progress.json",
        {"format_version": 1, "config_sha256": config_sha256, "phase": phase, **values},
    )


def _public_training_rows(audit: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    rows = list(audit["fallback_records"]["fit"])
    count = int(config["fixed_train_rows"])
    if len(rows) < count:
        raise ValueError(f"fit partition has {len(rows)} rows; fixed budget needs {count}")
    # Selection is public/order-based and happens before fit references are opened.
    return rows[:count]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        import torch

        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def _training_batch(
    record: dict[str, Any], answer: str, processor: Any
) -> tuple[dict[str, Any], Any, dict[str, int]]:
    from PIL import Image

    from agrimoe.evaluation.formal_vlm import build_formal_prompt
    from scripts import smoke_qwen25_vl7b_agrimoe_train as native_inputs

    prompt = build_formal_prompt(str(record["question"]), answer_mode="short")
    # The historical helper uses a different system prompt. Bind the current
    # training and inference contracts to exactly the same formal prompt.
    native_inputs.SYSTEM_PROMPT = prompt.system
    image_path = artifact_path({"path": record["image_path"], "sha256": record["image_sha256"]})
    with Image.open(image_path) as source:
        image = source.convert("RGB").copy()
    inputs, labels, _question_ids, counts = native_inputs.qwen_training_inputs(
        processor, image, prompt.user, answer
    )
    return inputs, labels, counts


def _finite_gradients(parameters: list[Any]) -> tuple[bool, float]:
    import torch

    norms = []
    for parameter in parameters:
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            return False, 0.0
        norms.append(float(parameter.grad.detach().float().norm().cpu()))
    return bool(norms) and any(value > 0 for value in norms), float(sum(norms))


def _train_phase(
    model: Any,
    processor: Any,
    rows: list[dict[str, Any]],
    references: dict[str, str],
    optimizer: Any,
    *,
    device: Any,
    accumulation: int,
    phase: str,
    start_exposure: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("Native+LoRA exposes no trainable parameters")
    records: list[dict[str, Any]] = []
    losses: list[float] = []
    optimizer.zero_grad(set_to_none=True)
    for offset, row in enumerate(rows):
        inputs, labels, counts = _training_batch(row, references[str(row["sample_id"])], processor)
        inputs = {name: value.to(device) for name, value in inputs.items()}
        labels = labels.to(device)
        output = model(**inputs, labels=labels, use_cache=False)
        loss = output.loss
        if loss is None or not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite Native+LoRA loss at {phase} exposure {offset}")
        (loss / accumulation).backward()
        value = float(loss.detach().float().cpu())
        losses.append(value)
        records.append(
            {
                "phase": phase,
                "exposure": start_exposure + offset + 1,
                "sample_id": str(row["sample_id"]),
                "loss": value,
                **counts,
            }
        )
        if (offset + 1) % accumulation == 0:
            finite, gradient_norm = _finite_gradients(parameters)
            if not finite:
                raise FloatingPointError(f"Native+LoRA gradient is non-finite/zero at {phase}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            records[-1]["optimizer_step"] = (offset + 1) // accumulation
            records[-1]["gradient_norm"] = gradient_norm
    if len(rows) % accumulation:
        raise ValueError("training exposure count must be divisible by gradient_accumulation")
    return records, {
        "exposures": len(rows),
        "optimizer_steps": len(rows) // accumulation,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_mean": sum(losses) / len(losses),
    }


def _frozen_versions(model: Any) -> dict[str, int]:
    return {
        name: int(parameter._version)
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    }


def _assert_frozen_versions(model: Any, before: dict[str, int]) -> None:
    after = _frozen_versions(model)
    if before != after:
        raise RuntimeError("Native+LoRA changed a frozen native parameter")


def _save_prediction_rows(path: Path, rows: list[dict[str, Any]]) -> str:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    )
    temporary.replace(path)
    return sha256_file(path)


def _predict_short(
    adapter: Any, rows: list[dict[str, Any]], *, model_id: str
) -> list[dict[str, Any]]:
    from agrimoe.evaluation.formal_runner import FormalInferenceSample
    from agrimoe.evaluation.formal_vlm import build_formal_prompt

    output = []
    for row in rows:
        prompt = build_formal_prompt(str(row["question"]), answer_mode="short")
        sample = FormalInferenceSample(
            sample_id=str(row["sample_id"]),
            question_id=str(row["sample_id"]),
            dataset=str(row.get("dataset", "PlantExpertVQA")),
            split="train",
            task_category=str(row.get("source_category", row.get("task_category", "unknown"))),
            question=str(row["question"]),
            image_paths=(Path(str(row["image_path"])),),
            answer_mode="short",
        )
        prediction = adapter.generate(sample, prompt)
        output.append(
            {
                "sample_id": str(row["sample_id"]),
                "dataset": sample.dataset,
                "task_category": sample.task_category,
                "answer_mode": "short",
                "prediction": str(prediction).strip(),
                "model_id": model_id,
            }
        )
    return output


def _score_sealed(
    predictions: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    references: dict[str, str],
) -> dict[str, Any]:
    from agrimoe.evaluation.formal_vlm import score_prediction_rows

    expected = [str(row["sample_id"]) for row in validation_rows]
    if [str(row["sample_id"]) for row in predictions] != expected:
        raise ValueError("prediction order/identity differs from validation public rows")
    rows = []
    for prediction, public in zip(predictions, validation_rows):
        sid = str(public["sample_id"])
        rows.append({**prediction, "reference": references[sid]})
    metrics = score_prediction_rows(rows)
    if metrics["bbox"] is not None or any(
        row["answer_mode"] != "short" for row in metrics["per_sample"]
    ):
        raise RuntimeError("fallback scorer produced a forbidden bbox/generation claim")
    strict = metrics["micro"]["task_correct"]
    return {
        "sample_count": metrics["sample_count"],
        "short_strict_correct": float(strict),
        "short_strict_correct_count": int(round(float(strict) * metrics["sample_count"])),
        "short_strict_definition": "formal short answer task_correct only",
    }


def verify_official_model_files(config: dict[str, Any]) -> tuple[Path, dict[str, dict[str, str]]]:
    model_root = resolve_path(config["model_root"])
    if not model_root.is_dir():
        raise FileNotFoundError(model_root)
    official = {}
    for relative, expected in config["official_model_files"].items():
        path = model_root / relative
        if sha256_file(path) != expected:
            raise ValueError(f"official model file SHA-256 mismatch: {path}")
        official[relative] = {"path": str(path), "sha256": expected}
    return model_root, official


def run_audit(config: dict[str, Any], config_sha256: str) -> dict[str, Any]:
    report, report_path = load_primary_gate(config)
    _model_root, official = verify_official_model_files(config)
    partition_audit = verify_partition_identity(
        config, verify_images=True, defer_validation_references=True
    )
    output = resolve_path(config.get("output", config.get("output_dir")))
    if output.exists():
        raise FileExistsError(f"refusing to overwrite fallback output: {output}")
    output.mkdir(parents=True)
    result = {
        "status": "W35_NATIVE_DENSE_FALLBACK_AUDIT_COMPLETE",
        "scope": "CPU input audit only; no GPU model loaded and no predictions",
        "config_sha256": config_sha256,
        "primary_report": {"path": str(report_path), "status": report["status"]},
        "official_model_files": official,
        "partition_identity": {
            key: value for key, value in partition_audit.items() if key != "fallback_records"
        },
        "gpu_model_forwards": 0,
        "test_forwards": 0,
        "development_forwards": 0,
    }
    _write_progress(output, config_sha256, "AUDIT_COMPLETE", gpu_model_forwards=0)
    atomic_write_json(output / "audit_report.json", result)
    atomic_write_json(output / "finished.json", result)
    return result


def run_pilot(config: dict[str, Any], config_sha256: str) -> dict[str, Any]:
    require_offline_environment()
    primary_report, primary_report_path = load_primary_gate(config)
    verify_official_model_files(config)
    partition_audit = verify_partition_identity(
        config, verify_images=True, defer_validation_references=True
    )
    train_rows = _public_training_rows(partition_audit, config)
    validation_rows = partition_audit["fallback_records"]["validation"]
    fit_reference_path = Path(partition_audit["fallback_references"]["fit"])
    validation_reference_path = Path(partition_audit["fallback_references"]["validation"])
    all_fit_ids = {str(row["sample_id"]) for row in partition_audit["fallback_records"]["fit"]}
    all_fit_references = load_references(
        fit_reference_path, all_fit_ids, label="fallback fit references"
    )
    fit_references = {
        str(row["sample_id"]): all_fit_references[str(row["sample_id"])] for row in train_rows
    }
    output = resolve_path(config.get("output", config.get("output_dir")))
    if output.exists():
        raise FileExistsError(f"refusing to overwrite fallback output: {output}")
    gpu = require_gpu5(config)

    import torch
    from transformers import AutoProcessor

    from agrimoe.models.formal_vlm.qwen import Qwen25VLFormalAdapter
    from scripts.train_qwen25_vl7b_rgb_pilot import build_lora_qwen

    output.mkdir(parents=True)
    _write_progress(
        output,
        config_sha256,
        "PREFLIGHT_COMPLETE",
        primary_report=str(primary_report_path),
        resource=gpu,
    )
    torch.cuda.set_per_process_memory_fraction(float(config["memory_fraction"]), device="cuda:0")
    _set_seed(int(config["seed"]))
    device = torch.device("cuda:0")
    model_root = resolve_path(config["model_root"])
    processor = AutoProcessor.from_pretrained(
        model_root,
        local_files_only=True,
        trust_remote_code=False,
        min_pixels=224 * 224,
        max_pixels=224 * 224,
        use_fast=False,
    )
    training = {
        "lora": config["lora"],
    }
    model = build_lora_qwen(model_root, training).to(device)
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if any(
        "lora_" not in name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ):
        raise RuntimeError("Native+LoRA exposed a non-LoRA trainable parameter")
    frozen_before = _frozen_versions(model)
    optimizer = torch.optim.AdamW(trainable, lr=float(config["learning_rate"]), weight_decay=0.0)
    smoke_rows, smoke_audit = _train_phase(
        model,
        processor,
        train_rows[: int(config["gradient_accumulation"]) * int(config["smoke_steps"])],
        fit_references,
        optimizer,
        device=device,
        accumulation=int(config["gradient_accumulation"]),
        phase="optimizer_smoke_extra_exposure",
        start_exposure=0,
    )
    _assert_frozen_versions(model, frozen_before)
    smoke_memory = {
        "free_mib_after_smoke": int(torch.cuda.mem_get_info(device=device)[0] / 2**20),
        "peak_allocated_mib_after_smoke": float(torch.cuda.max_memory_allocated(device) / 2**20),
        "peak_reserved_mib_after_smoke": float(torch.cuda.max_memory_reserved(device) / 2**20),
    }
    _write_progress(
        output,
        config_sha256,
        "OPTIMIZER_SMOKE_COMPLETE",
        smoke=smoke_audit,
        smoke_records=smoke_rows,
        memory=smoke_memory,
        frozen_native_parameters_unchanged=True,
    )
    real_rows, training_audit = _train_phase(
        model,
        processor,
        train_rows,
        fit_references,
        optimizer,
        device=device,
        accumulation=int(config["gradient_accumulation"]),
        phase="real_fixed_fit_budget",
        start_exposure=len(smoke_rows),
    )
    _assert_frozen_versions(model, frozen_before)
    adapter_dir = output / "native_lora_adapter"
    model.save_pretrained(adapter_dir)
    del model, optimizer, processor, trainable
    gc.collect()
    torch.cuda.empty_cache()
    _write_progress(
        output,
        config_sha256,
        "TRAIN_COMPLETE",
        smoke=smoke_audit,
        training=training_audit,
        smoke_exposures=len(smoke_rows),
        real_train_exposures=len(real_rows),
        frozen_native_parameters_unchanged=True,
    )

    validation_ids = {str(row["sample_id"]) for row in validation_rows}
    native_adapter = Qwen25VLFormalAdapter(
        model_root,
        model_id="qwen2_5_vl_7b_instruct",
        device="cuda:0",
        min_pixels=224 * 224,
        max_pixels=224 * 224,
    )
    native_predictions = _predict_short(
        native_adapter, validation_rows, model_id="native_official_qwen2_5_vl_7b"
    )
    native_sha = _save_prediction_rows(
        output / "native_validation_predictions.jsonl", native_predictions
    )
    del native_adapter
    torch.cuda.empty_cache()
    lora_adapter = Qwen25VLFormalAdapter(
        model_root,
        model_id="native_qwen2_5_vl_7b_lora",
        adapter_path=adapter_dir,
        device="cuda:0",
        min_pixels=224 * 224,
        max_pixels=224 * 224,
    )
    lora_predictions = _predict_short(
        lora_adapter, validation_rows, model_id="native_qwen2_5_vl_7b_lora"
    )
    lora_sha = _save_prediction_rows(
        output / "native_lora_validation_predictions.jsonl", lora_predictions
    )
    del lora_adapter
    torch.cuda.empty_cache()
    if {str(row["sample_id"]) for row in native_predictions} != validation_ids or {
        str(row["sample_id"]) for row in lora_predictions
    } != validation_ids:
        raise ValueError("sealed validation prediction identities differ")
    seal = {
        "status": "BOTH_NATIVE_VALIDATION_PREDICTIONS_SEALED",
        "config_sha256": config_sha256,
        "native_sha256": native_sha,
        "native_lora_sha256": lora_sha,
        "sample_count": len(validation_rows),
        "validation_references_read": False,
        "test_forwards": 0,
        "development_forwards": 0,
    }
    atomic_write_json(output / "prediction_seal.json", seal)
    _write_progress(output, config_sha256, "PREDICTIONS_SEALED", prediction_seal=seal)

    # This is deliberately the first read of validation_references.json.
    validation_references = load_references(
        validation_reference_path, validation_ids, label="fallback validation references"
    )
    native_metrics = _score_sealed(native_predictions, validation_rows, validation_references)
    lora_metrics = _score_sealed(lora_predictions, validation_rows, validation_references)
    delta = lora_metrics["short_strict_correct"] - native_metrics["short_strict_correct"]
    improved = delta > 0.0
    result = {
        "status": RESULT_STATUS,
        "scope": (
            "bounded Native official Qwen2.5-VL-7B versus Native+LoRA "
            "short strict Train-validation pilot"
        ),
        "config_sha256": config_sha256,
        "primary_gate": {
            "path": str(primary_report_path),
            "status": primary_report["status"],
            "promote": primary_report["promote"],
            "next_action": primary_report["next_action"],
        },
        "training": {
            "seed": int(config["seed"]),
            "fixed_train_rows": len(train_rows),
            "epochs": 1,
            "batch_size": 1,
            "gradient_accumulation": 8,
            "learning_rate": 1e-5,
            "lora_rank": 16,
            "optimizer_smoke_steps": int(config["smoke_steps"]),
            "optimizer_smoke_extra_exposures": len(smoke_rows),
            "optimizer_smoke": smoke_audit,
            "real_budget": training_audit,
            "frozen_native_parameters_unchanged": True,
        },
        "evaluation": {
            "validation_partition": "independent new Train validation; no Test/Dev",
            "sample_count": len(validation_rows),
            "native": native_metrics,
            "native_lora": lora_metrics,
            "native_lora_minus_native_short_strict_correct": float(delta),
            "positive_for_stage1_residual_comparison": improved,
            "predictions_sealed_before_reference_scoring": True,
        },
        "decision": {
            "promote": False,
            "automatic_stage1_residual": False,
            "automatic_moe": False,
            "next_action": "STAGE1_RESIDUAL_COMPARISON_REQUIRED"
            if improved
            else "STOP_NO_NATIVE_LORA_IMPROVEMENT",
        },
        "resource": {
            "launch": gpu,
            "peak_allocated_mib": float(torch.cuda.max_memory_allocated(device) / 2**20),
        },
        "policy_audit": {
            "test_forwards": 0,
            "development_forwards": 0,
            "native_dense_ffn_replacements": 0,
            "agrimoe_wrapper_installed": False,
            "stage1_installed": False,
            "language_ffn_modified": False,
        },
    }
    atomic_write_json(output / "pilot_report.json", result)
    atomic_write_json(
        output / "finished.json",
        {
            "status": RESULT_STATUS,
            "config_sha256": config_sha256,
            "report": str(output / "pilot_report.json"),
        },
    )
    _write_progress(output, config_sha256, "FINISHED", decision=result["decision"])
    return result


def main() -> None:
    args = parse_args()
    config, config_sha256 = read_config(args.config, args.sha256)
    validate_config(config)
    for spec in config.get("implementation", []):
        artifact_path(spec)
    if args.mode == "audit":
        result = run_audit(config, config_sha256)
    else:
        result = run_pilot(config, config_sha256)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
