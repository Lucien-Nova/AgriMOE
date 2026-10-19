#!/usr/bin/env python3
"""Benchmark the frozen W24 v7 model under one controlled non-Test contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import numpy as np
import torch

from agrimoe.data import (
    ConceptVocabulary,
    OnlineVisionLanguageCollator,
    Stage2BOnlineDataset,
)
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.online_bridge import OnlineVisionLanguageBridge
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v5 as answer_v5
from scripts import evaluate_uft_r2s_w24_v7_development_robustness as robustness
from scripts import run_uft_r2s_w22r_composite_smoke as smoke
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts.build_uft_r2s_factor_cache import load_final_visual_tokenizer


EXPECTED_STATUS = "W24_V7_CONTROLLED_EFFICIENCY_PREREGISTERED"
RESULT_STATUS = "W24_V7_CONTROLLED_EFFICIENCY_COMPLETED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-gpu-index", type=int, required=True)
    return parser.parse_args()


def verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def verify_qwen(specification: dict[str, Any]) -> dict[str, Any]:
    root = v1.resolve_workspace_path(specification["path"])
    return {
        "path": str(root.resolve()),
        "files": {
            relative: verify(
                {"path": str(root / relative), "sha256": expected},
                f"qwen_model.{relative}",
            )
            for relative, expected in specification["files"].items()
        },
    }


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha256 = sha256_file(protocol_path)
    if protocol_sha256 != args.protocol_sha256:
        raise ValueError("W24 v7 efficiency protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W24 v7 efficiency benchmarking")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["internal_validation"]
        or boundary.get("selection_use") != "report_only"
        or boundary.get("formal_or_test_forwards") != 0
        or boundary.get("parameter_updates") != 0
        or boundary.get("post_result_selection") is not False
    ):
        raise ValueError("efficiency benchmark crossed its non-Test boundary")
    output = v1.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != output.resolve():
        raise ValueError("efficiency output differs from protocol")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite efficiency result: {output}")
    allowed = [int(value) for value in protocol["hardware"]["allowed_physical_gpu_indices"]]
    if args.physical_gpu_index not in allowed:
        raise ValueError("physical GPU index is not protocol-authorized")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha256},
        "artifacts": {},
        "runtime_inputs": {},
        "implementation": {},
        "output": str(output),
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = verify(specification, name)
    required_runtime_inputs = {
        "concept_vocabulary",
        "stage1_checkpoint",
        "dofa_checkpoint",
        "u2_checkpoint",
        "r6_run_config",
        "qwen_model",
    }
    if set(protocol.get("runtime_inputs", {})) != required_runtime_inputs:
        raise ValueError("efficiency runtime inputs differ from the formal contract")
    for name, specification in protocol["runtime_inputs"].items():
        audit["runtime_inputs"][name] = (
            verify_qwen(specification) if name == "qwen_model" else verify(specification, name)
        )
    for relative, expected in protocol["implementation_sha256"].items():
        path = v1.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"efficiency implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }
    training_protocol = json.loads(
        Path(audit["artifacts"]["training_protocol"]["path"]).read_text()
    )
    if training_protocol.get("status") != answer_v5.EXPECTED_TRAINING_STATUS:
        raise ValueError("efficiency benchmark has the wrong training protocol")
    v1.validate_non_test_boundary(training_protocol)
    training_result = json.loads(
        Path(audit["artifacts"]["training_result"]["path"]).read_text()
    )
    answer_v5.validate_training_result(
        training_result, audit["artifacts"]["checkpoint"]
    )
    return protocol, audit, training_protocol


def parse_gpu_query(output: str, physical_index: int) -> dict[str, Any]:
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 6:
            raise ValueError("unexpected nvidia-smi query shape")
        if int(fields[0]) != physical_index:
            continue
        return {
            "physical_index": int(fields[0]),
            "name": fields[1],
            "memory_total_mib": int(fields[2]),
            "memory_used_mib": int(fields[3]),
            "utilization_percent": int(fields[4]),
            "uuid": fields[5],
        }
    raise ValueError("physical GPU index is absent from nvidia-smi")


def query_gpu(physical_index: int) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,uuid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return parse_gpu_query(completed.stdout, physical_index)


def validate_idle_gpu(
    state: dict[str, Any], hardware: dict[str, Any], physical_index: int
) -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible.split(",", 1)[0].strip() != str(physical_index):
        raise ValueError("CUDA_VISIBLE_DEVICES does not start with the physical GPU index")
    if state["name"] != hardware["required_gpu_name"]:
        raise ValueError("efficiency benchmark is running on the wrong GPU model")
    if state["utilization_percent"] > int(hardware["maximum_preload_utilization_percent"]):
        raise RuntimeError("efficiency GPU is not idle enough for controlled timing")
    if state["memory_used_mib"] > int(hardware["maximum_preload_memory_used_mib"]):
        raise RuntimeError("efficiency GPU has too much external memory allocated")


def distribution_summary(values: Sequence[float]) -> dict[str, float | int]:
    values = [float(value) for value in values]
    if not values or any(not np.isfinite(value) or value <= 0 for value in values):
        raise ValueError("distribution samples must be finite and positive")
    return {
        "repeats": len(values),
        "mean": float(statistics.fmean(values)),
        "sample_std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "minimum": float(min(values)),
        "p50": float(np.quantile(values, 0.5)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": float(max(values)),
    }


def latency_summary(values_ms: Sequence[float]) -> dict[str, float | int | str]:
    return {**distribution_summary(values_ms), "unit": "milliseconds"}


def structural_parameter_counts(model: torch.nn.Module) -> dict[str, Any]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    bridge = getattr(model, "bridge", None)
    controller = getattr(bridge if bridge is not None else model, "moe_controller", None)
    if controller is None or not controller.layers:
        raise TypeError("efficiency model lacks semantic MoE layers")
    specialist_total = 0
    activated_specialists = 0
    layer_audit = []
    for position, layer in enumerate(controller.layers):
        sizes = [sum(parameter.numel() for parameter in expert.parameters()) for expert in layer.specialists]
        if len(set(sizes)) != 1:
            raise ValueError("MoE specialists do not have a common parameter count")
        top_k = int(layer.config.top_k)
        specialist_total += sum(sizes)
        activated_specialists += top_k * sizes[0]
        layer_audit.append(
            {
                "position": position,
                "specialist_count": len(sizes),
                "top_k": top_k,
                "parameters_per_specialist": sizes[0],
            }
        )
    activated_upper_bound = total - specialist_total + activated_specialists
    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "all_specialist_parameters": int(specialist_total),
        "top_k_activated_specialist_parameters": int(activated_specialists),
        "structural_activated_parameters_per_token_upper_bound": int(
            activated_upper_bound
        ),
        "structural_activated_fraction_upper_bound": float(
            activated_upper_bound / total
        ),
        "moe_layers": layer_audit,
        "interpretation": (
            "Counts every non-specialist tensor plus Top-k specialists in each sparse layer; "
            "it is a structural upper bound because capacity dropping may suppress routes."
        ),
    }


def timed_call(call: Callable[[], Any]) -> tuple[float, Any]:
    torch.cuda.synchronize()
    started = time.perf_counter()
    output = call()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000.0, output


def benchmark_simple_call(
    call: Callable[[], Any], *, warmups: int, repeats: int
) -> tuple[dict[str, float | int], float]:
    for _ in range(warmups):
        call()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    latencies = [timed_call(call)[0] for _ in range(repeats)]
    return latency_summary(latencies), float(torch.cuda.max_memory_allocated() / 1024**2)


def instrumented_generation(
    model: torch.nn.Module, batch: Any, *, generation_tokens: int
) -> dict[str, Any]:
    starts: list[torch.cuda.Event] = []
    ends: list[torch.cuda.Event] = []

    def before(_module: torch.nn.Module, _args: tuple[Any, ...], _kwargs: dict[str, Any]) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        starts.append(event)

    def after(
        _module: torch.nn.Module,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
        _output: Any,
    ) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        ends.append(event)

    language_model = model.bridge.language_model
    pre_handle = language_model.register_forward_pre_hook(before, with_kwargs=True)
    post_handle = language_model.register_forward_hook(after, with_kwargs=True)
    try:
        elapsed_ms, predictions = timed_call(
            lambda: model.generate(
                batch,
                max_new_tokens=generation_tokens,
                min_new_tokens=generation_tokens,
            )
        )
    finally:
        pre_handle.remove()
        post_handle.remove()
    if len(starts) != len(ends) or len(starts) != generation_tokens:
        raise RuntimeError(
            "fixed-length greedy generation changed its Qwen forward-call count"
        )
    qwen_call_ms = [start.elapsed_time(end) for start, end in zip(starts, ends)]
    batch_size = len(batch.answers)
    decode_tokens = (len(qwen_call_ms) - 1) * batch_size
    decode_seconds = sum(qwen_call_ms[1:]) / 1000.0
    return {
        "end_to_end_ms": float(elapsed_ms),
        "qwen_prefill_ms": float(qwen_call_ms[0]),
        "qwen_decode_ms": float(sum(qwen_call_ms[1:])),
        "qwen_forward_call_count": len(qwen_call_ms),
        "decode_token_count": int(decode_tokens),
        "decode_tokens_per_second": float(decode_tokens / decode_seconds),
        "throughput_samples_per_second": float(batch_size / (elapsed_ms / 1000.0)),
        "prediction_sha256": hashlib.sha256(
            "\n".join(str(value) for value in predictions).encode()
        ).hexdigest(),
    }


def benchmark_generation(
    model: torch.nn.Module,
    batch: Any,
    *,
    generation_tokens: int,
    warmups: int,
    repeats: int,
) -> tuple[dict[str, Any], float]:
    for _ in range(warmups):
        instrumented_generation(model, batch, generation_tokens=generation_tokens)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows = [
        instrumented_generation(model, batch, generation_tokens=generation_tokens)
        for _ in range(repeats)
    ]
    prediction_hashes = {row["prediction_sha256"] for row in rows}
    if len(prediction_hashes) != 1:
        raise RuntimeError("efficiency generation is not deterministic")
    return (
        {
            "end_to_end_latency": latency_summary(
                [row["end_to_end_ms"] for row in rows]
            ),
            "qwen_prefill_latency": latency_summary(
                [row["qwen_prefill_ms"] for row in rows]
            ),
            "qwen_decode_latency": latency_summary(
                [row["qwen_decode_ms"] for row in rows]
            ),
            "decode_tokens_per_second": {
                **distribution_summary(
                    [row["decode_tokens_per_second"] for row in rows]
                ),
                "unit": "tokens/second",
            },
            "throughput_samples_per_second": {
                **distribution_summary(
                    [row["throughput_samples_per_second"] for row in rows]
                ),
                "unit": "samples/second",
            },
            "qwen_forward_call_count": rows[0]["qwen_forward_call_count"],
            "decode_token_count_per_repeat": rows[0]["decode_token_count"],
            "prediction_sha256": next(iter(prediction_hashes)),
        },
        float(torch.cuda.max_memory_allocated() / 1024**2),
    )


def matched_online_batch(
    payload: dict[str, Any], index: int, vocabulary: ConceptVocabulary, batch_size: int
) -> Any:
    frozen_sample = smoke.StrongBaselineDataset(
        payload, [index], condition="matched"
    )[0]
    record = dict(payload["records"][index])
    record["question"] = frozen_sample.question
    record["answer"] = frozen_sample.answer
    dataset = Stage2BOnlineDataset(
        [record] * batch_size,
        verify_image_sha256=True,
    )
    return OnlineVisionLanguageCollator(vocabulary)(
        [dataset[position] for position in range(len(dataset))]
    )


def main() -> None:
    args = parse_args()
    protocol, audit, training_protocol = load_protocol(args)
    preload_gpu = query_gpu(args.physical_gpu_index)
    validate_idle_gpu(preload_gpu, protocol["hardware"], args.physical_gpu_index)

    payload = load_private_mmap_cache(Path(audit["artifacts"]["cache"]["path"]))
    candidates = [
        index
        for index in robustness.selected_indices(
            payload, protocol["execution"]["partition"]
        )
        if str(payload["records"][index]["dataset"])
        == protocol["input_contract"]["dataset"]
        and str(payload["records"][index]["task"])
        == protocol["input_contract"]["task"]
    ]
    if not candidates:
        raise ValueError("efficiency input cell is empty")
    index = candidates[int(protocol["input_contract"]["sorted_position"])]
    record = payload["records"][index]
    if (
        str(record["sample_id"]) != protocol["input_contract"]["sample_id"]
        or str(record["image_sha256"])
        != protocol["input_contract"]["image_sha256"]
    ):
        raise ValueError("efficiency input identity changed")

    device = torch.device("cuda")
    bridge, _wrappers, model_audit = robustness.build_model(
        training_protocol, audit, device
    )
    visual_args = SimpleNamespace(
        stage1_checkpoint=Path(audit["runtime_inputs"]["stage1_checkpoint"]["path"]),
        dofa_checkpoint=Path(audit["runtime_inputs"]["dofa_checkpoint"]["path"]),
        dofa_source_root=v1.resolve_workspace_path("DOFA"),
        u2_checkpoint=Path(audit["runtime_inputs"]["u2_checkpoint"]["path"]),
        r6_run_dir=Path(audit["runtime_inputs"]["r6_run_config"]["path"]).parent,
    )
    visual, adapter, visual_audit = load_final_visual_tokenizer(visual_args, device)
    model = (
        OnlineVisionLanguageBridge(
            visual, bridge, unfrozen_visual_blocks=0, rgb_adapter=adapter
        )
        .to(device)
        .requires_grad_(False)
        .eval()
    )
    model_audit["visual"] = visual_audit
    if torch.cuda.get_device_name(0) != protocol["hardware"]["required_gpu_name"]:
        raise ValueError("CUDA device name differs after model load")
    vocabulary = ConceptVocabulary.load(
        Path(audit["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    parameters = structural_parameter_counts(model)
    resident_memory_mib = float(torch.cuda.memory_allocated() / 1024**2)
    warmups = int(protocol["execution"]["warmup_repeats"])
    repeats = int(protocol["execution"]["measurement_repeats"])
    generation_tokens = int(protocol["execution"]["generation_tokens"])
    results = {}
    contracts = {}
    for batch_size in [int(value) for value in protocol["execution"]["batch_sizes"]]:
        batch = matched_online_batch(payload, index, vocabulary, batch_size).to(device)
        prompt_ids = model.bridge.tokenizer.encode(
            batch.questions[0], add_special_tokens=False
        )
        answer_ids = model.bridge.tokenizer.encode(
            batch.answers[0], add_special_tokens=False
        )
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            encoded = model.encode_batch(batch)
        visual_tokens = int(encoded.stage2.visual_mask[0].sum().item())
        del encoded
        if visual_tokens != int(protocol["input_contract"]["online_visual_tokens"]):
            raise ValueError("efficiency online visual-token count changed")
        contracts[str(batch_size)] = {
            "batch_size": batch_size,
            "online_visual_token_count_per_sample": visual_tokens,
            "raw_image_shape_per_sample": list(batch.images.rgb.shape[1:]),
            "prompt_token_count_per_sample": len(prompt_ids),
            "teacher_forced_answer_token_count_per_sample": len(answer_ids),
            "fixed_generation_token_count_per_sample": generation_tokens,
            "dtype": "bfloat16",
            "decoding": "greedy; min_new_tokens equals max_new_tokens",
        }
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            forward_latency, forward_peak = benchmark_simple_call(
                lambda: model(batch), warmups=warmups, repeats=repeats
            )
            candidates_one = tuple(("A",) for _ in range(batch_size))
            prefill_latency, prefill_peak = benchmark_simple_call(
                lambda: model.bridge.score_candidate_first_tokens(
                    model.encode_batch(batch), candidates_one
                ),
                warmups=warmups,
                repeats=repeats,
            )
            generation, generation_peak = benchmark_generation(
                model,
                batch,
                generation_tokens=generation_tokens,
                warmups=warmups,
                repeats=repeats,
            )
        results[str(batch_size)] = {
            "teacher_forced_forward_latency": forward_latency,
            "next_token_prefill_end_to_end_latency": prefill_latency,
            "generation": generation,
            "peak_memory_mib": {
                "teacher_forced_forward": forward_peak,
                "next_token_prefill": prefill_peak,
                "fixed_length_generation": generation_peak,
            },
        }

    checks = {
        "gpu_idle_gate_passed": True,
        "parameter_updates": parameters["trainable_parameters"] == 0,
        "fixed_input_contract": all(
            value["online_visual_token_count_per_sample"]
            == next(iter(contracts.values()))["online_visual_token_count_per_sample"]
            and value["raw_image_shape_per_sample"]
            == next(iter(contracts.values()))["raw_image_shape_per_sample"]
            and value["prompt_token_count_per_sample"]
            == next(iter(contracts.values()))["prompt_token_count_per_sample"]
            and value["teacher_forced_answer_token_count_per_sample"]
            == next(iter(contracts.values()))["teacher_forced_answer_token_count_per_sample"]
            for value in contracts.values()
        ),
        "deterministic_generation": all(
            bool(value["generation"]["prediction_sha256"])
            for value in results.values()
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"efficiency checks failed: {checks}")
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS,
        "protocol": audit["protocol"],
        "audit": audit,
        "hardware_preload": preload_gpu,
        "hardware_runtime": {
            "cuda_device_name": torch.cuda.get_device_name(0),
            "cuda_capability": list(torch.cuda.get_device_capability(0)),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "input_identity": {
            "sample_id": str(record["sample_id"]),
            "dataset": str(record["dataset"]),
            "task": str(record["task"]),
            "image_sha256": str(record["image_sha256"]),
        },
        "input_contracts": contracts,
        "parameters": parameters,
        "resident_model_memory_mib": resident_memory_mib,
        "measurements": results,
        "model_audit": model_audit,
        "checks": checks,
        "policy_audit": {
            "partition": "internal_validation",
            "selection_use": "report_only",
            "formal_or_test_forwards": 0,
            "parameter_updates": 0,
            "optimizer_steps": 0,
            "post_result_selection": False,
        },
    }
    Path(audit["output"]).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(Path(audit["output"]), report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
