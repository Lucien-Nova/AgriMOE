#!/usr/bin/env python3
"""Bounded Train-only CPU replay of the registered RGB cache input chain."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_STRINGS = (
    "dataset",
    "sample_id",
    "question_id",
    "pair_id",
    "task",
    "question",
    "image_reference",
)
PINNED = {
    "build_state": (
        "outputs/stage4_cache_v1/encoded/build_state.json",
        "f906290589b69fe59c61a5007cfc3236bd116e50d7a03c27138339b9a43257d0",
    ),
    "resolved_index": (
        "outputs/stage4_cache_v1/resolved/resolved_records_index.json",
        "c8aee13fd7089c5be663a2b13a5ad758a04ccc4adb0a5acb7989a00ecf8c59f3",
    ),
    "input_lock": (
        "outputs/stage4_data_v1/stage4_training_inputs_lock.json",
        "d02671d5d55037fdf61335ae31d973520b4c49d87f21dabde38c4a57d34938e3",
    ),
    "cache_audit": (
        "outputs/stage4_cache_v1/final_cache_audit_v2.json",
        "3c533efdf36025a7554e99066b5bdc1e1b405ffc240748b550a12d39f8e33484",
    ),
    "bridge": (
        "outputs/w35_isolated_runtime_20260906_v1/qwen_bridge.py",
        "5c6b51216e72e64108cedce75f1ff8a4b8737f73504eb9cbb2699b41cf11b59d",
    ),
}
PACKAGES = (
    "torch",
    "torchvision",
    "transformers",
    "tokenizers",
    "Pillow",
    "timm",
    "numpy",
    "safetensors",
    "accelerate",
    "peft",
)
CPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
BOUNDARY = {
    "partition": "train",
    "parameter_updates": 0,
    "development_forwards": 0,
    "test_forwards": 0,
    "answer_generation_calls": 0,
    "task_scoring_calls": 0,
    "reference_passed_to_encoder": False,
    "automatic_retry": False,
    "automatic_promotion": False,
    "acceptance_tolerance": None,
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bind(path: Path, expected_sha: str | None = None) -> dict[str, Any]:
    path = path.resolve()
    actual = digest(path)
    if expected_sha is not None and actual != expected_sha:
        raise ValueError(f"SHA mismatch: {path}")
    return {"path": str(path), "sha256": actual, "bytes": path.stat().st_size}


def verify_bound(entry: dict[str, Any]) -> Path:
    path = Path(entry["path"])
    if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
        raise ValueError(f"Bound artifact changed: {path}")
    return path


def write_new_json(path: Path, payload: Any) -> None:
    content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(content)


def public_record(record: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError("Record must be a mapping")
    result = {}
    for key in PUBLIC_STRINGS:
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid public field: {key}")
        result[key] = value
    task_id = record.get("task_id")
    if type(task_id) is not int or task_id < 0:
        raise ValueError("Invalid public field: task_id")
    result["task_id"] = task_id
    container = record.get("image_container")
    if container is not None and (not isinstance(container, str) or not container.strip()):
        raise ValueError("Invalid public field: image_container")
    result["image_container"] = container
    return result


def public_records(path: Path) -> list[dict[str, Any]]:
    # The historical carriers contain labels; only these public fields survive parsing.
    with path.open(encoding="utf-8") as handle:
        return [public_record(json.loads(line)) for line in handle]


def select_cases(records: list[dict[str, Any]], shard_size: int = 256) -> list[dict[str, Any]]:
    if not records or shard_size != 256:
        raise ValueError("Expected nonempty Train records and 256-record shards")
    cases, seen = [], set()
    for index, record in enumerate(records):
        dataset = record["dataset"]
        if dataset in seen:
            continue
        seen.add(dataset)
        start = index // shard_size * shard_size
        stop = min(start + shard_size, len(records))
        case = {
            "dataset": dataset,
            "row_index": index,
            "sample_id": record["sample_id"],
            "question_id": record["question_id"],
            "shard_name": f"train-{index // shard_size:05d}",
            "offset": index - start,
        }
        for key, size in (("visual_rows", 8), ("text_rows", 16)):
            batch_start = start + (index - start) // size * size
            case[key] = list(range(batch_start, min(batch_start + size, stop)))
        cases.append(case)
    return cases


def tensor_identity(tensor) -> dict[str, Any]:
    import torch

    value = tensor.detach().cpu().contiguous()
    raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def tensor_comparison(observed, expected, allow_nan: bool = False) -> dict[str, Any]:
    import torch

    a, b = observed.detach().cpu(), expected.detach().cpu()
    ai, bi = tensor_identity(a), tensor_identity(b)
    shape, dtype = a.shape == b.shape, a.dtype == b.dtype
    result = {
        "observed": ai,
        "expected": bi,
        "shape_matches": shape,
        "dtype_matches": dtype,
        "bitwise_equal": ai == bi,
        "numeric_equal_nan": False,
        "valid": False,
        "max_abs_diff": None,
        "mean_abs_diff": None,
        "rmse": None,
        "difference_count": None,
    }
    if not shape:
        return result
    af, bf = a.double(), b.double()
    an, bn = torch.isnan(af), torch.isnan(bf)
    same_nan = bool(torch.equal(an, bn))
    equal = (a == b) | (an & bn)
    result["difference_count"] = int((~equal).sum())
    result["numeric_equal_nan"] = dtype and bool(equal.all())
    result["valid"] = (
        dtype
        and not bool(torch.isinf(af).any() | torch.isinf(bf).any())
        and same_nan
        and (allow_nan or not bool(an.any() | bn.any()))
    )
    finite = torch.isfinite(af) & torch.isfinite(bf)
    if bool(finite.any()):
        delta = (af[finite] - bf[finite]).abs()
        result.update(
            max_abs_diff=float(delta.max()),
            mean_abs_diff=float(delta.mean()),
            rmse=float(delta.square().mean().sqrt()),
        )
    return result


def image_identity(record: dict[str, Any]) -> dict[str, Any]:
    container = record["image_container"]
    if container:
        with zipfile.ZipFile(container) as archive:
            matches = [
                info for info in archive.infolist() if info.filename == record["image_reference"]
            ]
            if len(matches) != 1:
                raise ValueError("ZIP member identity is missing or ambiguous")
            info = matches[0]
            content = archive.read(info)
            source = {
                "container": str(Path(container).resolve()),
                "member": info.filename,
                "crc32": info.CRC,
                "compressed_bytes": info.compress_size,
            }
    else:
        path = Path(record["image_reference"]).resolve()
        content, source = path.read_bytes(), {"path": str(path)}
    return {**source, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def runtime_identity() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "executable": str(Path(sys.executable).resolve()),
        "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
    }


def require_cpu_environment() -> None:
    for key, expected in CPU_ENV.items():
        if os.environ.get(key) != expected:
            raise ValueError(f"CPU/offline environment requires {key}={expected!r}")


def register(config: Path, output: Path) -> None:
    if config.exists() or output.exists():
        raise FileExistsError("Registration and output must be new")
    artifacts = {key: bind(ROOT / path, sha) for key, (path, sha) in PINNED.items()}
    state = json.loads(Path(artifacts["build_state"]["path"]).read_text())
    index = json.loads(Path(artifacts["resolved_index"]["path"]).read_text())
    lock = json.loads(Path(artifacts["input_lock"]["path"]).read_text())
    if not state["complete"] or not index["passed"] or not lock["passed"]:
        raise ValueError("Historical input locks are incomplete")
    train = index["partitions"]["train"]
    artifacts["train"] = bind(ROOT / train["path"], train["sha256"])
    records = public_records(Path(artifacts["train"]["path"]))
    cases = select_cases(records, state["shard_size"])
    if len(records) != 48000 or [c["dataset"] for c in cases] != [
        "AgroInstruct",
        "CDDM",
        "EarthVQA",
        "PlantExpertVQA",
    ]:
        raise ValueError("Unexpected RGB Train cohort")
    stage1 = lock["initialization"]["stage1"]
    artifacts["stage1"] = bind(ROOT / stage1["path"], state["inputs"]["stage1_checkpoint_sha256"])
    dofa_root = (ROOT.parent / "DOFA").resolve()
    artifacts["dofa"] = bind(
        dofa_root / "checkpoints/hf_repo/DOFA_ViT_base_e100.pth",
        state["inputs"]["dofa_checkpoint_sha256"],
    )
    qwen = lock["initialization"]["qwen"]
    for name, sha in qwen["files"].items():
        if name.endswith((".json", ".txt", ".safetensors")):
            artifacts[f"qwen:{name}"] = bind(Path(qwen["path"]) / name, sha)
    source_files = list((ROOT / "agrimoe").rglob("*.py")) + [
        ROOT / "scripts/build_stage4_resumable_cache.py",
        ROOT / "scripts/train_stage2_vlm_acceptance.py",
        ROOT / "scripts/w35_frozen_runtime.py",
        Path(__file__),
        ROOT / "tests/test_w35_rgb_input_replay_v1.py",
        dofa_root / "dofa_v1.py",
        dofa_root / "wave_dynamic_layer.py",
    ]
    for path in sorted(source_files):
        artifacts[f"source:{path.resolve()}"] = bind(path)
    for case in cases:
        name = case["shard_name"]
        for kind in ("text", "visual"):
            entry = state[f"{kind}_shards"][name]
            artifacts[f"{kind}:{name}"] = bind(ROOT / entry["path"], entry["sha256"])
    visual_rows = sorted({i for case in cases for i in case["visual_rows"]})
    request_rows = sorted({i for case in cases for i in case["text_rows"]} | set(visual_rows))
    payload = {
        "schema_version": 1,
        "created_at": now(),
        "status": "REGISTERED_BEFORE_ENCODER_WORK",
        "scope": (
            "Fixed first Train request per RGB dataset; CPU numerical replay, not a quality gate"
        ),
        **BOUNDARY,
        "selection": "first_public_train_row_per_dataset_in_source_order",
        "cases": cases,
        "requests": {str(i): records[i] for i in request_rows},
        "images": {str(i): image_identity(records[i]) for i in visual_rows},
        "artifacts": artifacts,
        "runtime": runtime_identity(),
        "cpu_environment": CPU_ENV,
        "qwen_model": qwen["path"],
        "dofa_source_root": str(dofa_root),
        "output": str(output.resolve()),
        "historical_batch_sizes": {"visual": 8, "text": 16},
        "expected_completed_work": {
            "visual_forward_calls": 2 * len(cases),
            "visual_sample_encodings": sum(len(c["visual_rows"]) + 1 for c in cases),
            "qwen_embedding_forward_calls": 2 * len(cases),
            "qwen_question_encodings": sum(len(c["text_rows"]) + 1 for c in cases),
            "qwen_contextual_forward_calls": 0,
        },
        "limitations": [
            "Current source/runtime hashes do not prove the historical cache-build environment.",
            "Historical Qwen CLI arguments and preprocessed RGB tensor hashes were not locked.",
            "Supervised carriers are deserialized, but labels/concepts are not extracted "
            "or passed to encoders.",
            "Only four Train requests are compared; no full Development, other modalities "
            "or decoder replay.",
            "No tolerance selection, task scoring, checkpoint selection "
            "or automatic deployment acceptance.",
        ],
    }
    write_new_json(config, payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "config": str(config),
                "sha256": digest(config),
                "expected_completed_work": payload["expected_completed_work"],
            }
        )
    )


def verify_registration(config: Path, sha: str) -> dict[str, Any]:
    if digest(config) != sha:
        raise ValueError("Registration SHA mismatch")
    cfg = json.loads(config.read_text())
    if any(cfg.get(key) != value for key, value in BOUNDARY.items()):
        raise ValueError("Replay boundary changed")
    require_cpu_environment()
    if cfg["cpu_environment"] != CPU_ENV or cfg["runtime"] != runtime_identity():
        raise ValueError("Registered CPU environment changed")
    for entry in cfg["artifacts"].values():
        verify_bound(entry)
    records = public_records(Path(cfg["artifacts"]["train"]["path"]))
    if select_cases(records) != cfg["cases"]:
        raise ValueError("Fixed Train selection changed")
    for row, request in cfg["requests"].items():
        if records[int(row)] != request or public_record(request) != request:
            raise ValueError("Public request changed")
    for row, identity in cfg["images"].items():
        if image_identity(cfg["requests"][row]) != identity:
            raise ValueError("Original image bytes changed")
    return cfg


def cached_references(cfg: dict[str, Any], torch) -> dict[str, Any]:
    references = {}
    records = public_records(Path(cfg["artifacts"]["train"]["path"]))
    for case in cfg["cases"]:
        name, offset = case["shard_name"], case["offset"]
        text_entry, visual_entry = (
            cfg["artifacts"][f"{kind}:{name}"] for kind in ("text", "visual")
        )
        text = torch.load(text_entry["path"], map_location="cpu", weights_only=False)
        visual = torch.load(visual_entry["path"], map_location="cpu", weights_only=False)
        start = case["row_index"] - offset
        stop = min(start + 256, len(records))
        rows = records[start:stop]
        for shard in (text, visual):
            if (shard["partition"], shard["start"], shard["stop"], shard["question_ids"]) != (
                "train",
                start,
                stop,
                [r["question_id"] for r in rows],
            ):
                raise ValueError(f"Historical shard identity mismatch: {name}")
        if (
            visual["datasets"] != [r["dataset"] for r in rows]
            or visual["task_ids"] != [r["task_id"] for r in rows]
            or visual["text_shard_sha256"] != text_entry["sha256"]
        ):
            raise ValueError(f"Historical visual/text alignment mismatch: {name}")
        sample, request = visual["samples"][offset], rows[offset]
        st = sample.stage2
        if (st.sample_id, st.pair_id, st.semantics.task_id, sample.question) != (
            request["sample_id"],
            request["pair_id"],
            request["task_id"],
            request["question"],
        ):
            raise ValueError("Cached public sample identity mismatch")
        if not tensor_comparison(st.text_embedding, text["embeddings"][offset])["bitwise_equal"]:
            raise ValueError("Visual cache does not contain exact linked question embedding")
        expected = {
            "visual_tokens": st.visual_tokens.clone(),
            "modality_ids": st.modality_ids.clone(),
            "token_type_ids": st.token_type_ids.clone(),
            "token_wavelengths": st.token_wavelengths.clone(),
            "text_embedding": st.text_embedding.clone(),
        }
        for key, shape in (("visual_tokens", (196, 256)), ("text_embedding", (2048,))):
            if (
                expected[key].shape != shape
                or expected[key].dtype != torch.float32
                or not torch.isfinite(expected[key]).all()
            ):
                raise ValueError(f"Unexpected historical {key} shape/dtype/finiteness")
        references[case["dataset"]] = expected
        del text, visual, sample, st
    return references


def verify_visual_weights(model, path: Path, torch) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model", payload)
    result = {}
    for prefix in ("visual_encoder", "band_tokenizer", "alignment_projector"):
        expected = {k[len(prefix) + 1 :]: v for k, v in state.items() if k.startswith(prefix + ".")}
        actual = getattr(model, prefix).state_dict()
        if actual.keys() != expected.keys() or any(
            a.dtype != expected[k].dtype or not torch.equal(a.cpu(), expected[k])
            for k, a in actual.items()
        ):
            raise ValueError(f"Stage1 transfer is not exact: {prefix}")
        result[prefix] = {
            "tensor_count": len(actual),
            "elements": sum(t.numel() for t in actual.values()),
            "exact_stage1_values": True,
        }
    return result


def replay(cfg: dict[str, Any], out: Path, counters: Counter) -> dict[str, Any]:
    from scripts.w35_frozen_runtime import install_registered_bridge

    install_registered_bridge(Path(cfg["artifacts"]["bridge"]["path"]))
    import torch
    from safetensors import safe_open

    from agrimoe.data import MultimodalCollator, UnifiedAgriSample
    from scripts.build_stage4_resumable_cache import ImageResolver, QuestionEncoder, rgb_tensor
    from scripts.train_stage2_vlm_acceptance import build_visual_tokenizer

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU replay must not initialize CUDA")
    torch.manual_seed(0)
    refs = cached_references(cfg, torch)
    write_new_json(
        out / "preflight.json",
        {
            "status": "ALL_ARTIFACTS_PUBLIC_IDENTITIES_AND_CACHED_FEATURES_VERIFIED",
            "completed_at": now(),
            **BOUNDARY,
            "completed_work": dict(counters),
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "cuda_initialized": torch.cuda.is_initialized(),
        },
    )
    args = SimpleNamespace(
        stage1_checkpoint=Path(cfg["artifacts"]["stage1"]["path"]),
        dofa_checkpoint=Path(cfg["artifacts"]["dofa"]["path"]),
        dofa_source_root=Path(cfg["dofa_source_root"]),
    )
    model = build_visual_tokenizer(args, torch.device("cpu"))
    lineage = verify_visual_weights(model, args.stage1_checkpoint, torch)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Visual encoder must be frozen/eval")

    def visual_count(module, inputs, output):
        counters["visual_forward_calls"] += 1
        counters["visual_sample_encodings"] += len(inputs[0].sample_ids)

    hook = model.register_forward_hook(visual_count)
    resolver, collator, features, pixels = (
        ImageResolver(),
        MultimodalCollator(variable_bands="pad"),
        {},
        {},
    )
    try:
        with torch.no_grad():
            for case in cfg["cases"]:
                dataset = case["dataset"]
                features[dataset] = {"historical": refs[dataset]}
                for variant, rows in (
                    ("original_batch", case["visual_rows"]),
                    ("single", [case["row_index"]]),
                ):
                    samples = []
                    for row in rows:
                        request = cfg["requests"][str(row)]
                        pil = resolver.image(request)
                        tensor = rgb_tensor(pil)
                        pixel_identity = {
                            "rgb_size": list(pil.size),
                            "rgb_pixel_sha256": hashlib.sha256(
                                f"RGB:{pil.width}:{pil.height}:".encode() + pil.tobytes()
                            ).hexdigest(),
                            "preprocessed_tensor": tensor_identity(tensor),
                        }
                        if str(row) in pixels and pixels[str(row)] != pixel_identity:
                            raise ValueError("RGB preprocessing changed between fixed variants")
                        pixels[str(row)] = pixel_identity
                        samples.append(
                            UnifiedAgriSample(
                                sample_id=request["pair_id"],
                                rgb=tensor,
                                sensor_id=f"{request['dataset']}-RGB",
                                scale_id="stage4-formal-train",
                                pair_id=request["pair_id"],
                                metadata={"source_dataset": request["dataset"]},
                            )
                        )
                    visual = model(collator(samples).to(torch.device("cpu")))
                    offset = rows.index(case["row_index"])
                    mask = visual.mask[offset]
                    if mask.dtype != torch.bool or int(mask.sum()) != 196:
                        raise ValueError("Unexpected RGB visual mask")
                    features[dataset][variant] = {
                        key: getattr(visual, field)[offset][mask].cpu().clone()
                        for key, field in (
                            ("visual_tokens", "tokens"),
                            ("modality_ids", "modality_ids"),
                            ("token_type_ids", "token_type_ids"),
                            ("token_wavelengths", "wavelengths"),
                        )
                    }
                print(
                    json.dumps(
                        {
                            "phase": "VISUAL_REPLAY",
                            "dataset": dataset,
                            "completed_work": dict(counters),
                        }
                    ),
                    flush=True,
                )
    finally:
        hook.remove()
        resolver.close()
        del model
        gc.collect()
    encoder = QuestionEncoder(Path(cfg["qwen_model"]), torch.device("cpu"))

    def embedding_count(module, inputs, output):
        counters["qwen_embedding_forward_calls"] += 1
        counters["qwen_question_encodings"] += inputs[0].shape[0]

    def forbid_contextual(module, inputs):
        counters["qwen_contextual_forward_calls"] += 1
        raise RuntimeError("Question replay must only call the input embedding table")

    embedding = encoder.model.get_input_embeddings()
    with safe_open(
        cfg["artifacts"]["qwen:model-00001-of-00002.safetensors"]["path"],
        framework="pt",
        device="cpu",
    ) as source:
        original = source.get_tensor("model.embed_tokens.weight")
        if (
            embedding.weight.shape != (151936, 2048)
            or embedding.weight.dtype != torch.bfloat16
            or not torch.equal(embedding.weight, original)
        ):
            raise ValueError("Qwen embedding table differs from bound base checkpoint")
    lineage["qwen_embedding"] = {
        "shape": list(embedding.weight.shape),
        "dtype": str(embedding.weight.dtype),
        "exact_base_checkpoint_values": True,
    }
    hooks = [
        embedding.register_forward_hook(embedding_count),
        encoder.model.register_forward_pre_hook(forbid_contextual),
    ]
    try:
        for case in cfg["cases"]:
            for variant, rows in (
                ("original_batch", case["text_rows"]),
                ("single", [case["row_index"]]),
            ):
                encoded = encoder.encode([cfg["requests"][str(i)]["question"] for i in rows])
                features[case["dataset"]][variant]["text_embedding"] = encoded[
                    rows.index(case["row_index"])
                ].clone()
            print(
                json.dumps(
                    {
                        "phase": "QUESTION_REPLAY",
                        "dataset": case["dataset"],
                        "completed_work": dict(counters),
                    }
                ),
                flush=True,
            )
    finally:
        for handle in hooks:
            handle.remove()
        encoder.close()
    if dict(counters) != cfg["expected_completed_work"] or torch.cuda.is_initialized():
        raise ValueError("Completed work differs from the pre-registered CPU budget")
    comparisons, all_valid, all_exact, artifacts = {}, True, True, {}
    for case in cfg["cases"]:
        dataset, rows = case["dataset"], {}
        for a, b in (
            ("single", "historical"),
            ("original_batch", "historical"),
            ("single", "original_batch"),
        ):
            rows[f"{a}_vs_{b}"] = {
                key: tensor_comparison(
                    features[dataset][a][key],
                    features[dataset][b][key],
                    allow_nan=key == "token_wavelengths",
                )
                for key in refs[dataset]
            }
            all_valid &= all(r["valid"] for r in rows[f"{a}_vs_{b}"].values())
            all_exact &= all(r["bitwise_equal"] for r in rows[f"{a}_vs_{b}"].values())
        comparisons[dataset] = rows
        path = out / f"{dataset}_features.pt"
        with path.open("xb") as handle:
            torch.save(features[dataset], handle)
        artifacts[dataset] = bind(path)
    return {
        "status": (
            "COMPLETED_WITH_INVALID_FEATURES"
            if not all_valid
            else "COMPLETED_EXACT_FOR_FIXED_CPU_PROBE"
            if all_exact
            else "COMPLETED_WITH_NUMERICAL_DIFFERENCES"
        ),
        "completed_at": now(),
        **BOUNDARY,
        "completed_work": dict(counters),
        "lineage": lineage,
        "all_compared_features_valid": all_valid,
        "all_compared_features_bitwise_equal": all_exact,
        "comparisons": comparisons,
        "pixels": pixels,
        "feature_artifacts": artifacts,
        "cuda_initialized": torch.cuda.is_initialized(),
        "limitations": cfg["limitations"],
    }


def report_markdown(result: dict[str, Any], sha: str) -> str:
    lines = [
        "# RGB 原图→历史缓存 CPU 工程重放",
        "",
        f"注册 SHA：`{sha}`。",
        f"状态：`{result['status']}`。完成时间：{result['completed_at']}。",
        "",
        "固定四个数据集各第一条 Train 请求；未使用 Development/Test、答案或任务指标选模型。",
        "表中为实际最大绝对误差，不设置通过容差，不据此自动认定部署输入等价。",
        "",
        "| 数据集 | 视觉单条/缓存 | 视觉原批/缓存 | 文本单条/缓存 | 文本原批/缓存 |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset, comparisons in result["comparisons"].items():
        values = [
            comparisons[f"{variant}_vs_historical"][key]["max_abs_diff"]
            for key in ("visual_tokens", "text_embedding")
            for variant in ("single", "original_batch")
        ]
        lines.append(
            f"| {dataset} | "
            + " | ".join("N/A" if v is None else f"{v:.10g}" for v in values)
            + " |"
        )
    lines += [
        "",
        "## 实际调用与边界",
        "",
        "```json",
        json.dumps(result["completed_work"], indent=2),
        "```",
        "",
        "计数是视觉 tokenizer 与 Qwen 输入 embedding 的组件调用，不是全部内部算子的 forward 数。",
        "复用原 QuestionEncoder（BF16 masked mean、max_length=128），"
        "未改为 FP32 pooling 或替代文本模型。",
        "历史监督载体被反序列化；只提取公开身份与输入特征，"
        "未提取或传入答案、crop/disease 等概念标签。",
        "完整数值比较（含 dtype、字节 SHA、NaN 元数据、单条/原批差异）"
        "见 [result.json](result.json)。",
        "",
        "## 尚未证明",
        "",
    ]
    lines.extend(f"- {item}" for item in result["limitations"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("register", "run"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    require_cpu_environment()
    if args.mode == "register":
        if args.output is None or args.sha256:
            parser.error("register requires --output and no --sha256")
        register(args.config, args.output)
        return
    if not args.sha256 or args.output is not None:
        parser.error("run requires --sha256 and no --output override")
    cfg = verify_registration(args.config, args.sha256)
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=False)
    counters = Counter({key: 0 for key in cfg["expected_completed_work"]})
    write_new_json(
        out / "launch.json",
        {
            "started_at": now(),
            "pid": os.getpid(),
            "config_sha256": args.sha256,
            "config": str(args.config.resolve()),
        },
    )
    try:
        result = replay(cfg, out, counters)
        if verify_registration(args.config, args.sha256) != cfg:
            raise ValueError("Registration changed during replay")
        result["post_execution_artifact_verification"] = "ALL_BOUND_SHA256_AND_IMAGES_UNCHANGED"
        result["config_sha256"] = args.sha256
        write_new_json(out / "result.json", result)
        report = out / "report.md"
        with report.open("x", encoding="utf-8") as handle:
            handle.write(report_markdown(result, args.sha256))
        write_new_json(
            out / "completion.json",
            {
                "status": result["status"],
                "config_sha256": args.sha256,
                "completed_at": now(),
                "result": bind(out / "result.json"),
                "report": bind(report),
                "feature_artifacts": result["feature_artifacts"],
                "completed_work": dict(counters),
                **BOUNDARY,
            },
        )
        print(
            json.dumps(
                {"status": result["status"], "output": str(out), "completed_work": dict(counters)}
            )
        )
    except BaseException as exc:
        write_new_json(
            out / "failure.json",
            {
                "status": "FAILED_NO_AUTOMATIC_RETRY",
                "failed_at": now(),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "completed_work": dict(counters),
                "config_sha256": args.sha256,
            },
        )
        raise


if __name__ == "__main__":
    main()
