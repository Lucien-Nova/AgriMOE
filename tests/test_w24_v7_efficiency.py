from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from scripts import evaluate_uft_r2s_w24_v7_efficiency as efficiency


def measurement_contract() -> dict:
    return {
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
        "percentiles": [50, 90, 95],
    }


def test_boundary_and_measurement_contract_are_exact() -> None:
    boundary = {
        "allowed_partitions": ["internal_validation"],
        "selection_use": "report_only",
        "formal_or_test_forwards": 0,
        "parameter_updates": 0,
        "post_result_selection": False,
    }
    efficiency.validate_boundary(boundary)
    efficiency.validate_measurement_contract(measurement_contract())
    changed = measurement_contract()
    changed["measured_repeats"] = 1
    with pytest.raises(ValueError, match="measurement contract changed"):
        efficiency.validate_measurement_contract(changed)
    boundary["selection_use"] = "selection"
    with pytest.raises(ValueError, match="report-only boundary"):
        efficiency.validate_boundary(boundary)


def test_latency_summary_retains_raw_values_and_percentiles() -> None:
    result = efficiency.latency_summary([1.0, 2.0, 3.0, 4.0])
    assert result["repeat_count"] == 4
    assert result["median_ms"] == 2.5
    assert result["p90_ms"] == pytest.approx(3.7)
    assert result["p95_ms"] == pytest.approx(3.85)
    assert result["raw_ms"] == [1.0, 2.0, 3.0, 4.0]
    with pytest.raises(ValueError, match="finite and positive"):
        efficiency.latency_summary([0.0])


def test_generation_finiteness_checks_scalars_and_each_language_call() -> None:
    row = {
        "end_to_end_ms": 5.0,
        "language_prefill_cuda_ms": 2.0,
        "language_decode_cuda_ms": 3.0,
        "language_decode_cuda_ms_per_call": 1.0,
        "language_forward_cuda_ms": [2.0, 1.0, 1.0, 1.0],
    }
    assert efficiency.generation_rows_are_finite([row])
    row["language_forward_cuda_ms"][2] = float("nan")
    assert not efficiency.generation_rows_are_finite([row])


def test_maximum_training_parameters_reports_every_phase() -> None:
    result = efficiency.maximum_training_parameters(
        {
            "reports": [
                {
                    "phase": "a",
                    "phase_audit": {"trainable_parameters": {"x": 2, "y": 3}},
                },
                {
                    "phase": "b",
                    "phase_audit": {"trainable_parameters": {"z": 7}},
                },
            ]
        }
    )
    assert result["maximum_trainable_parameter_count"] == 7
    assert [row["trainable_parameter_count"] for row in result["phases"]] == [5, 7]


class _Layer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.specialists = torch.nn.ModuleList(
            [torch.nn.Linear(2, 2, bias=False) for _ in range(4)]
        )
        self.config = SimpleNamespace(top_k=2, num_specialists=4)


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared = torch.nn.Linear(2, 3, bias=False)
        self.layers = torch.nn.ModuleList([_Layer(), _Layer()])
        self.moe_controller = SimpleNamespace(
            layers=list(self.layers), layer_indices=(10, 11)
        )


def test_parameter_audit_counts_only_top_k_specialists_per_token() -> None:
    model = _Model().requires_grad_(False)
    result = efficiency.parameter_audit(model)
    assert result["total_parameter_count"] == 38
    assert result["always_active_parameter_count"] == 6
    assert result["specialist_parameter_count"] == 32
    assert result["activated_specialist_parameter_count_per_token"] == 16
    assert result["activated_parameter_count_per_token"] == 22
    assert result["frozen_inference_trainable_parameter_count"] == 0


def test_benchmark_source_retains_full_semantics_and_zero_updates() -> None:
    source = inspect.getsource(efficiency.run_benchmark)
    assert "robustness.build_model" in source
    assert "shared_dense_only" not in source
    assert ".backward(" not in source
    assert "parameter_versions" in source
    assert "parameter.grad is not None" in source
