#!/usr/bin/env python3
"""Measure frozen W24 v7 inference efficiency under a preregistered A40 contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v5 as answer_v5
from scripts import evaluate_uft_r2s_w24_v7_development_robustness as robustness
from scripts import run_uft_r2s_w22r_composite_smoke as smoke
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1


EXPECTED_STATUS = "W24_V7_FROZEN_EFFICIENCY_PREREGISTERED"
RESULT_STATUS = "W24_V7_FROZEN_EFFICIENCY_COMPLETED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def validate_boundary(boundary: dict[str, Any]) -> None:
    expected = {
        "allowed_partitions": ["internal_validation"],
        "selection_use": "report_only",
        "formal_or_test_forwards": 0,
        "parameter_updates": 0,
        "post_result_selection": False,
    }
    if boundary != expected:
        raise ValueError("W24 v7 efficiency crossed its report-only boundary")


def validate_measurement_contract(contract: dict[str, Any]) -> None:
    required = {
        "physical_gpu_index": 7,
        "cuda_visible_devices": "7",
        "gpu_name": "NVIDIA A40",
        "require_exclusive_compute_process": True,
        "dtype": "bfloat16",
        "batch_size": 1,
        "source_visual_token_count": 196,
        "prompt_token_count": 56,
        "answer_token_count_with_eos": 47,
        "max_new_tokens": 16,
        "min_new_tokens": 16,
        "warmup_repeats": 3,
        "measured_repeats": 30,
    }
    if any(contract.get(key) != value for key, value in required.items()):
        raise ValueError("W24 v7 efficiency measurement contract changed")
    if contract.get("percentiles") != [50, 90, 95]:
        raise ValueError("W24 v7 efficiency percentiles changed")


def verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha256 = sha256_file(protocol_path)
    if protocol_sha256 != args.protocol_sha256:
        raise ValueError("W24 v7 efficiency protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W24 v7 efficiency")
    validate_boundary(protocol.get("data_boundary", {}))
    validate_measurement_contract(protocol.get("measurement", {}))

    output = v1.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != output.resolve():
        raise ValueError("W24 v7 efficiency output differs from protocol")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite efficiency result: {output}")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha256},
        "artifacts": {},
        "implementation": {},
        "output": str(output),
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = verify(specification, name)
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
    return protocol, audit, training_protocol, training_result


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def sequence_sha256(values: Sequence[int | float | str]) -> str:
    return hashlib.sha256("\n".join(str(value) for value in values).encode()).hexdigest()


def latency_summary(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all() or (array <= 0).any():
        raise ValueError("latency samples must be finite and positive")
    return {
        "repeat_count": int(array.size),
        "mean_ms": float(array.mean()),
        "median_ms": float(np.percentile(array, 50)),
        "p90_ms": float(np.percentile(array, 90)),
        "p95_ms": float(np.percentile(array, 95)),
        "minimum_ms": float(array.min()),
        "maximum_ms": float(array.max()),
        "raw_ms": [float(value) for value in array],
    }


def generation_rows_are_finite(rows: Sequence[dict[str, Any]]) -> bool:
    scalar_keys = (
        "end_to_end_ms",
        "language_prefill_cuda_ms",
        "language_decode_cuda_ms",
        "language_decode_cuda_ms_per_call",
    )
    return all(
        math.isfinite(float(row[key])) and float(row[key]) > 0
        for row in rows
        for key in scalar_keys
    ) and all(
        math.isfinite(float(value)) and float(value) > 0
        for row in rows
        for value in row["language_forward_cuda_ms"]
    )


def maximum_training_parameters(training_result: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for report in training_result.get("reports", []):
        counts = report.get("phase_audit", {}).get("trainable_parameters", {})
        if not counts or any(int(value) < 0 for value in counts.values()):
            raise ValueError("training result lacks an auditable parameter phase")
        rows.append(
            {
                "phase": str(report["phase"]),
                "parameter_groups": {key: int(value) for key, value in counts.items()},
                "trainable_parameter_count": int(sum(int(value) for value in counts.values())),
            }
        )
    if not rows:
        raise ValueError("training result has no parameter phases")
    return {
        "maximum_trainable_parameter_count": max(
            row["trainable_parameter_count"] for row in rows
        ),
        "phases": rows,
    }


def parameter_audit(model: torch.nn.Module) -> dict[str, Any]:
    parameters = {id(parameter): parameter for parameter in model.parameters()}
    total = sum(parameter.numel() for parameter in parameters.values())
    inference_trainable = sum(
        parameter.numel() for parameter in parameters.values() if parameter.requires_grad
    )
    controller = getattr(model, "moe_controller", None)
    if controller is None or not controller.layers:
        raise TypeError("efficiency benchmark requires semantic MoE layers")

    specialist_ids: set[int] = set()
    active_specialist_count = 0
    layer_rows = []
    for layer_index, layer in zip(controller.layer_indices, controller.layers):
        experts = list(layer.specialists)
        top_k = int(layer.config.top_k)
        num_specialists = int(layer.config.num_specialists)
        if len(experts) != num_specialists or not 0 < top_k <= num_specialists:
            raise ValueError("semantic MoE specialist topology changed")
        expert_counts = [
            sum(parameter.numel() for parameter in expert.parameters())
            for expert in experts
        ]
        if len(set(expert_counts)) != 1:
            raise ValueError("per-token activated parameters require equal specialists")
        for expert in experts:
            specialist_ids.update(id(parameter) for parameter in expert.parameters())
        active = top_k * expert_counts[0]
        active_specialist_count += active
        layer_rows.append(
            {
                "decoder_layer_index": int(layer_index),
                "num_specialists": num_specialists,
                "top_k": top_k,
                "parameters_per_specialist": expert_counts[0],
                "activated_specialist_parameters_per_token": active,
            }
        )
    if not specialist_ids <= set(parameters):
        raise RuntimeError("specialist parameters are not owned by the benchmark model")
    specialist_total = sum(parameters[key].numel() for key in specialist_ids)
    always_active = total - specialist_total
    return {
        "total_parameter_count": int(total),
        "frozen_inference_trainable_parameter_count": int(inference_trainable),
        "always_active_parameter_count": int(always_active),
        "specialist_parameter_count": int(specialist_total),
        "activated_specialist_parameter_count_per_token": int(active_specialist_count),
        "activated_parameter_count_per_token": int(always_active + active_specialist_count),
        "moe_layer_count": len(layer_rows),
        "moe_layers": layer_rows,
        "counting_rule": (
            "unique parameters; all non-specialist parameters plus Top-k equal-width "
            "specialists in every sparse decoder layer"
        ),
    }


def _nvidia_smi(arguments: list[str]) -> list[str]:
    completed = subprocess.run(
        ["nvidia-smi", *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def gpu_hardware_audit(contract: dict[str, Any]) -> dict[str, Any]:
    index = int(contract["physical_gpu_index"])
    rows = _nvidia_smi(
        [
            f"--id={index}",
            "--query-gpu=index,uuid,name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if len(rows) != 1:
        raise RuntimeError("fixed physical GPU could not be resolved")
    fields = [value.strip() for value in rows[0].split(",")]
    if len(fields) != 5:
        raise RuntimeError("unexpected nvidia-smi GPU row")
    observed_index, uuid, name, driver, memory_mib = fields
    if int(observed_index) != index or name != contract["gpu_name"]:
        raise ValueError("fixed A40 hardware contract changed")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != contract["cuda_visible_devices"]:
        raise ValueError("CUDA_VISIBLE_DEVICES differs from the fixed efficiency GPU")
    return {
        "physical_gpu_index": index,
        "uuid": uuid,
        "name": name,
        "driver_version": driver,
        "total_memory_mib": int(memory_mib),
        "cuda_visible_devices": visible,
    }


def exclusive_process_audit(gpu: dict[str, Any]) -> dict[str, Any]:
    rows = _nvidia_smi(
        [
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    processes = []
    for row in rows:
        fields = [value.strip() for value in row.split(",", 3)]
        if len(fields) == 4 and fields[0] == gpu["uuid"]:
            processes.append(
                {
                    "pid": int(fields[1]),
                    "process_name": fields[2],
                    "used_memory_mib": int(fields[3]),
                }
            )
    foreign = [process for process in processes if process["pid"] != os.getpid()]
    return {
        "own_pid": os.getpid(),
        "processes": processes,
        "foreign_compute_process_count": len(foreign),
        "exclusive": not foreign,
    }


def fixed_batch(
    protocol: dict[str, Any], audit: dict[str, Any]
) -> tuple[Any, dict[str, Any]]:
    payload = load_private_mmap_cache(Path(audit["artifacts"]["cache"]["path"]))
    source = protocol["input"]
    partition = str(source["partition"])
    sample_id = str(source["sample_id"])
    candidates = [
        index
        for index in payload["partitions"][partition]
        if str(payload["records"][index]["sample_id"]) == sample_id
    ]
    if len(candidates) != 1:
        raise ValueError("fixed efficiency sample identity changed")
    index = candidates[0]
    vocabulary = ConceptVocabulary.load(
        Path(audit["artifacts"]["concept_vocabulary"]["path"])
    )
    batch_size = int(protocol["measurement"]["batch_size"])
    batch = smoke.intervention_batch(
        payload,
        [index] * batch_size,
        {index: index},
        vocabulary,
        "matched",
        batch_size,
    )[0]
    questions = list(batch.questions)
    answers = list(batch.answers)
    visual_counts = [int(value) for value in batch.stage2.visual_mask.sum(dim=1)]
    if (
        len(batch.answers) != batch_size
        or len(set(questions)) != 1
        or len(set(answers)) != 1
        or visual_counts
        != [int(protocol["measurement"]["source_visual_token_count"])] * batch_size
        or text_sha256(questions[0]) != source["question_sha256"]
        or text_sha256(answers[0]) != source["answer_sha256"]
    ):
        raise ValueError("fixed efficiency input content changed")
    return batch, {
        "partition": partition,
        "sample_id": sample_id,
        "dataset": str(payload["records"][index]["dataset"]),
        "task": str(payload["records"][index]["task"]),
        "batch_size": batch_size,
        "source_visual_token_counts": visual_counts,
        "question_sha256": text_sha256(questions[0]),
        "answer_sha256": text_sha256(answers[0]),
    }


class ModuleCudaTimer:
    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module
        self.starts: list[torch.cuda.Event] = []
        self.ends: list[torch.cuda.Event] = []
        self.handles: list[Any] = []

    def __enter__(self) -> ModuleCudaTimer:
        def before(_module: torch.nn.Module, _inputs: Any) -> None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.starts.append(event)

        def after(_module: torch.nn.Module, _inputs: Any, _output: Any) -> None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.ends.append(event)

        self.handles = [
            self.module.register_forward_pre_hook(before),
            self.module.register_forward_hook(after),
        ]
        return self

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        for handle in self.handles:
            handle.remove()

    def elapsed_ms(self) -> list[float]:
        if len(self.starts) != len(self.ends) or not self.starts:
            raise RuntimeError("language forward timer did not observe generation")
        return [float(start.elapsed_time(end)) for start, end in zip(self.starts, self.ends)]


def language_core(model: torch.nn.Module) -> torch.nn.Module:
    language_model = model.language_model
    return (
        language_model.get_base_model()
        if hasattr(language_model, "get_base_model")
        else language_model
    )


def timed_cuda_call(
    function: Callable[[], Any], device: torch.device
) -> tuple[float, Any]:
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output = function()
    end.record()
    torch.cuda.synchronize(device)
    return float(start.elapsed_time(end)), output


def timed_generation(
    model: torch.nn.Module,
    batch: Any,
    device: torch.device,
    *,
    max_new_tokens: int,
    min_new_tokens: int,
) -> tuple[dict[str, Any], list[str]]:
    torch.cuda.synchronize(device)
    timer = ModuleCudaTimer(language_core(model))
    started = time.perf_counter()
    with timer, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictions = model.generate(
            batch,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
        )
    torch.cuda.synchronize(device)
    end_to_end_ms = (time.perf_counter() - started) * 1000.0
    calls = timer.elapsed_ms()
    if len(calls) != max_new_tokens:
        raise RuntimeError(
            f"fixed generation expected {max_new_tokens} language calls, got {len(calls)}"
        )
    return {
        "end_to_end_ms": float(end_to_end_ms),
        "language_prefill_cuda_ms": calls[0],
        "language_decode_cuda_ms": float(sum(calls[1:])),
        "language_decode_call_count": len(calls) - 1,
        "language_decode_cuda_ms_per_call": float(np.mean(calls[1:]))
        if len(calls) > 1
        else 0.0,
        "language_forward_cuda_ms": calls,
    }, [str(value) for value in predictions]


def memory_audit(device: torch.device) -> dict[str, int]:
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def token_contract(model: torch.nn.Module, batch: Any) -> dict[str, Any]:
    prompt_ids = model._prompt_ids(batch.questions[0])
    answer_ids = model.tokenizer.encode(
        batch.answers[0], add_special_tokens=False, truncation=True, max_length=128
    ) + [model.tokenizer.eos_token_id]
    return {
        "prompt_token_count": len(prompt_ids),
        "prompt_token_ids_sha256": sequence_sha256(prompt_ids),
        "answer_token_count_with_eos": len(answer_ids),
        "answer_token_ids_sha256": sequence_sha256(answer_ids),
    }


def run_benchmark(
    protocol: dict[str, Any],
    audit: dict[str, Any],
    training_protocol: dict[str, Any],
    training_result: dict[str, Any],
) -> dict[str, Any]:
    contract = protocol["measurement"]
    gpu = gpu_hardware_audit(contract)
    exclusivity_before = exclusive_process_audit(gpu)
    if contract["require_exclusive_compute_process"] and not exclusivity_before["exclusive"]:
        raise RuntimeError("fixed efficiency GPU has another compute process")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("efficiency benchmark requires exactly one visible CUDA device")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_name(device) != contract["gpu_name"]:
        raise RuntimeError("visible CUDA device is not the preregistered A40")

    batch, input_audit = fixed_batch(protocol, audit)
    model, _wrappers, model_audit = robustness.build_model(
        training_protocol, audit, device
    )
    batch = batch.to(device)
    tokens = token_contract(model, batch)
    if (
        tokens["prompt_token_count"] != int(contract["prompt_token_count"])
        or tokens["answer_token_count_with_eos"]
        != int(contract["answer_token_count_with_eos"])
        or tokens["prompt_token_ids_sha256"]
        != protocol["input"]["prompt_token_ids_sha256"]
        or tokens["answer_token_ids_sha256"]
        != protocol["input"]["answer_token_ids_sha256"]
    ):
        raise ValueError("fixed efficiency language-token contract changed")

    parameters = parameter_audit(model)
    training_parameters = maximum_training_parameters(training_result)
    expected = protocol["parameter_contract"]
    if (
        parameters["total_parameter_count"] != int(expected["total_parameter_count"])
        or training_parameters["maximum_trainable_parameter_count"]
        != int(expected["maximum_trainable_parameter_count"])
        or parameters["frozen_inference_trainable_parameter_count"] != 0
    ):
        raise ValueError("W24 v7 parameter contract changed")

    warmups = int(contract["warmup_repeats"])
    repeats = int(contract["measured_repeats"])
    max_new_tokens = int(contract["max_new_tokens"])
    min_new_tokens = int(contract["min_new_tokens"])
    versions_before = robustness.parameter_versions(model)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(warmups):
            model(batch)
            model.generate(
                batch,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
            )
    torch.cuda.synchronize(device)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    forward_ms = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(repeats):
            elapsed, output = timed_cuda_call(lambda: model(batch), device)
            if not math.isfinite(float(output["language_loss"])):
                raise RuntimeError("efficiency teacher-forced loss is not finite")
            forward_ms.append(elapsed)
    forward_memory = memory_audit(device)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    generation_rows = []
    prediction_hashes = []
    for _ in range(repeats):
        row, predictions = timed_generation(
            model,
            batch,
            device,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
        )
        generation_rows.append(row)
        prediction_hashes.append(sequence_sha256(predictions))
    generation_memory = memory_audit(device)
    exclusivity_after = exclusive_process_audit(gpu)
    if contract["require_exclusive_compute_process"] and not exclusivity_after["exclusive"]:
        raise RuntimeError("fixed efficiency GPU lost exclusivity during measurement")

    versions_after = robustness.parameter_versions(model)
    gradient_count = sum(
        parameter.grad is not None for parameter in model.parameters()
    )
    end_to_end = latency_summary(
        [row["end_to_end_ms"] for row in generation_rows]
    )
    prefill = latency_summary(
        [row["language_prefill_cuda_ms"] for row in generation_rows]
    )
    decode = latency_summary(
        [row["language_decode_cuda_ms"] for row in generation_rows]
    )
    decode_per_call = latency_summary(
        [row["language_decode_cuda_ms_per_call"] for row in generation_rows]
    )
    median_seconds = end_to_end["median_ms"] / 1000.0
    generated_tokens = int(contract["batch_size"]) * max_new_tokens
    return {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS,
        "protocol": audit["protocol"],
        "audit": audit,
        "model_audit": model_audit,
        "input_audit": {**input_audit, **tokens},
        "parameter_audit": {**parameters, "training": training_parameters},
        "hardware_audit": {
            **gpu,
            "exclusive_before": exclusivity_before,
            "exclusive_after": exclusivity_after,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "python_version": platform.python_version(),
        },
        "measurement": {
            "dtype": contract["dtype"],
            "warmup_repeats": warmups,
            "measured_repeats": repeats,
            "teacher_forced_forward_cuda": latency_summary(forward_ms),
            "language_prefill_cuda": prefill,
            "language_decode_cuda": decode,
            "language_decode_cuda_per_call": decode_per_call,
            "generation_end_to_end": end_to_end,
            "throughput": {
                "samples_per_second_at_median": float(
                    int(contract["batch_size"]) / median_seconds
                ),
                "generated_tokens_per_second_at_median": float(
                    generated_tokens / median_seconds
                ),
                "fixed_generated_tokens_per_repeat": generated_tokens,
            },
            "teacher_forced_memory": forward_memory,
            "generation_memory": generation_memory,
            "generation_rows": generation_rows,
            "prediction_sha256_per_repeat": prediction_hashes,
        },
        "checks": {
            "parameter_versions_unchanged": versions_before == versions_after,
            "parameter_gradients_created": gradient_count == 0,
            "frozen_inference_parameters": parameters[
                "frozen_inference_trainable_parameter_count"
            ]
            == 0,
            "fixed_prediction_across_repeats": len(set(prediction_hashes)) == 1,
            "exclusive_gpu_before_and_after": exclusivity_before["exclusive"]
            and exclusivity_after["exclusive"],
            "all_latency_samples_finite": generation_rows_are_finite(
                generation_rows
            ),
        },
        "policy_audit": {
            "partition": "internal_validation",
            "selection_use": "report_only",
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "formal_or_test_forwards": 0,
            "post_result_selection": False,
        },
    }


def main() -> None:
    args = parse_args()
    protocol, audit, training_protocol, training_result = load_protocol(args)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "W24_V7_FROZEN_EFFICIENCY_PROTOCOL_VALID",
                    "protocol": audit["protocol"],
                    "output": audit["output"],
                },
                indent=2,
            )
        )
        return
    result = run_benchmark(protocol, audit, training_protocol, training_result)
    if not all(result["checks"].values()):
        raise RuntimeError(f"W24 v7 efficiency checks failed: {result['checks']}")
    output = Path(audit["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
