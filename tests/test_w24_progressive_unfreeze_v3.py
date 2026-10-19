from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from agrimoe.models.language.qwen_revision5_bridge import (
    QwenRevision5VisionLanguageBridge,
)
from scripts.train_uft_r2s_w24_progressive_unfreeze_v3 import (
    bind_context_safe_forward,
    finalize_result,
    router_auxiliary_audit,
)


class TinyRevision5Bridge(QwenRevision5VisionLanguageBridge):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.used_context_safe_forward = False

    def forward(self, batch: Any) -> dict[str, torch.Tensor]:
        del batch
        return {"moe_loss": torch.tensor(0.0)}

    def forward_with_answer_logits(self, batch: Any) -> dict[str, torch.Tensor]:
        del batch
        self.used_context_safe_forward = True
        return {"moe_loss": torch.tensor(0.25)}


def report(moe_loss: float) -> dict[str, object]:
    return {
        "phase": "router_top4_joint",
        "phase_audit": {"roles": ["router", "top_decoder"]},
        "mean_losses": {"moe_loss": moe_loss},
    }


def test_context_safe_binding_replaces_zero_base_forward() -> None:
    model = TinyRevision5Bridge()
    assert float(model(object())["moe_loss"]) == 0.0

    bind_context_safe_forward(model)
    output = model(object())

    assert float(output["moe_loss"]) == 0.25
    assert model.used_context_safe_forward is True


def test_router_auxiliary_audit_requires_finite_nonzero_router_phase() -> None:
    assert router_auxiliary_audit([report(0.25)])["nonzero"] is True
    assert router_auxiliary_audit([report(0.0)])["nonzero"] is False
    assert router_auxiliary_audit([])["finite"] is False


def test_finalize_result_promotes_auxiliary_to_hard_gate(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    result_path = output_dir / "result.json"
    result_path.write_text(
        json.dumps(
            {
                "format_version": 2,
                "status": "W24_V2_DEVELOPMENT_COMPLETED",
                "mode": "development",
                "reports": [report(0.25)],
                "checks": {"base_gate": True},
            }
        )
    )

    result = finalize_result(output_dir, "development")

    assert result is not None
    assert result["status"] == "W24_V3_DEVELOPMENT_COMPLETED"
    assert result["format_version"] == 3
    assert result["checks"]["router_phase_moe_auxiliary_nonzero"] is True
    assert json.loads(result_path.read_text()) == result


def test_finalize_result_fails_zero_auxiliary(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    (output_dir / "result.json").write_text(
        json.dumps(
            {
                "reports": [report(0.0)],
                "checks": {"base_gate": True},
            }
        )
    )

    result = finalize_result(output_dir, "development")

    assert result is not None
    assert result["status"] == "W24_V3_GATES_FAILED"
    assert result["checks"]["router_phase_moe_auxiliary_nonzero"] is False
