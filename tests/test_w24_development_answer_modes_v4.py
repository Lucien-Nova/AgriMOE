from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from scripts import evaluate_uft_r2s_w24_development_answer_modes_v4 as answer_v4


class _Router(torch.nn.Linear):
    def __init__(self) -> None:
        super().__init__(2, 2, bias=False)
        self.active_noise = 0.25
        self.semantic_progress = 0.0


class _Layer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.router = _Router()
        self.condition_encoder = torch.nn.Linear(2, 2, bias=False)

    def set_semantic_enabled(self, enabled: bool) -> None:
        self.router.semantic_progress = 1.0 if enabled else 0.0


class _Controller(torch.nn.Module):
    def __init__(self, layer_count: int = 12) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer() for _ in range(layer_count)])
        self.router_locked = False


class _Model(torch.nn.Module):
    def __init__(self, layer_count: int = 12) -> None:
        super().__init__()
        self.moe_controller = _Controller(layer_count)


def _checkpoint_audit() -> dict[str, str]:
    return {"path": "/tmp/checkpoint.pt", "sha256": "checkpoint-sha"}


def _training_result() -> dict[str, object]:
    required = (
        "semantic_progress_active_all_phases",
        "router_phase_task_mi_eligible",
        "router_phase_moe_auxiliary_finite",
        "router_phase_moe_auxiliary_nonzero",
        "router_phase_has_trainable_semantic_parameters",
        "top_decoder_phase_router_frozen",
        "evaluation_full_semantic_progress",
        "development_task_mi_not_below_legacy",
    )
    return {
        "format_version": 4,
        "status": answer_v4.EXPECTED_RESULT_STATUS,
        "mode": "development",
        "checks": {name: True for name in required},
        "policy_audit": {
            "formal_test_forwards": 0,
            "retained_or_test_forwards": 0,
            "parameter_selection_from_test": False,
        },
        "checkpoint": _checkpoint_audit(),
    }


def _aligned_row(sample_id: str = "sample") -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "dataset": "CDDM",
        "task_category": "generation",
        "task_id": 0,
        "answer_mode": "generation",
        "reference": "reference",
        "options": [],
        "valid_letters": [],
        "prompt_sha256": "prompt-sha",
        "max_new_tokens": 64,
    }


def test_enable_frozen_full_semantics_locks_every_router() -> None:
    model = _Model()

    audit = answer_v4.enable_frozen_full_semantics(model)

    assert audit["layer_count"] == 12
    assert audit["semantic_progress_min"] == 1.0
    assert audit["semantic_progress_max"] == 1.0
    assert audit["routing_noise_min"] == 0.0
    assert audit["routing_noise_max"] == 0.0
    assert audit["router_locked"] is True
    assert audit["router_parameter_count"] > 0
    assert audit["trainable_router_parameter_count"] == 0
    assert all(not parameter.requires_grad for parameter in model.parameters())


def test_enable_frozen_full_semantics_requires_twelve_layers() -> None:
    with pytest.raises(TypeError, match="twelve semantic MoE layers"):
        answer_v4.enable_frozen_full_semantics(_Model(layer_count=11))


def test_validate_training_result_requires_full_semantic_and_zero_test() -> None:
    result = _training_result()
    answer_v4.validate_training_result(result, _checkpoint_audit())

    missing_semantics = deepcopy(result)
    missing_semantics["checks"]["evaluation_full_semantic_progress"] = False
    with pytest.raises(ValueError, match="every frozen Development gate"):
        answer_v4.validate_training_result(missing_semantics, _checkpoint_audit())

    leaked_test = deepcopy(result)
    leaked_test["policy_audit"]["formal_test_forwards"] = 1
    with pytest.raises(ValueError, match="Test boundary"):
        answer_v4.validate_training_result(leaked_test, _checkpoint_audit())


def test_validate_training_result_requires_exact_checkpoint_identity() -> None:
    changed = _checkpoint_audit()
    changed["sha256"] = "different"
    with pytest.raises(ValueError, match="checkpoint differ"):
        answer_v4.validate_training_result(_training_result(), changed)


def test_validate_frozen_controls_requires_aligned_parent_and_v2_rows() -> None:
    rows = [_aligned_row(str(index)) for index in range(4867)]
    result = {
        "format_version": 2,
        "status": answer_v4.EXPECTED_FROZEN_CONTROL_STATUS,
        "sample_count": 4867,
        "policy_audit": {
            "formal_test_forwards": 0,
            "retained_or_test_forwards": 0,
            "parameter_updates": 0,
        },
        "predictions": {
            "parent": rows,
            "diagnostic_v2": deepcopy(rows),
        },
    }
    answer_v4.validate_frozen_controls(result)

    result["predictions"]["diagnostic_v2"][321]["prompt_sha256"] = "changed"
    with pytest.raises(ValueError, match="prompt/scorer contract differs"):
        answer_v4.validate_frozen_controls(result)
