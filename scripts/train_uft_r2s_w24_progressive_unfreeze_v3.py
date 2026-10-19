#!/usr/bin/env python3
"""Replay W24 with the Revision-5 context-safe MoE auxiliary forward.

The frozen v2 runner called the inherited base ``forward`` method, which asks
Revision-2+ MoE layers for their auxiliary loss only after the route context is
cleared.  This wrapper preserves the complete v2 data, schedule, resume, and
checkpoint implementation while binding model calls to
``forward_with_answer_logits``.  It also promotes a finite, non-zero Router-phase
MoE auxiliary loss to a hard result gate.  Only Train and Development remain
accepted by the inherited runner.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import MethodType
from typing import Any

import torch

from agrimoe.models.language.qwen_revision5_bridge import (
    QwenRevision5VisionLanguageBridge,
)
from scripts import train_uft_r2s_w24_progressive_unfreeze_v2 as v2

EXPECTED_STATUS = "W24_V3_CONTEXT_SAFE_MOE_AUXILIARY_PREREGISTERED"
V2_BUILD_COMPOSITE_MODEL = v2.build_composite_model


def bind_context_safe_forward(model: torch.nn.Module) -> None:
    """Route ordinary module calls through Revision 5's in-context loss path."""

    if not isinstance(model, QwenRevision5VisionLanguageBridge):
        raise TypeError("W24 v3 requires QwenRevision5VisionLanguageBridge")

    def context_safe_forward(
        self: QwenRevision5VisionLanguageBridge, batch: Any
    ) -> dict[str, Any]:
        return self.forward_with_answer_logits(batch)

    model.forward = MethodType(context_safe_forward, model)


def build_context_safe_composite_model(
    w22o_protocol: dict[str, Any], adapter_path: Path, device: torch.device
) -> tuple[torch.nn.Module, list[torch.nn.Module], dict[str, Any]]:
    """Build the immutable composite parent and install only the v3 call binding."""

    model, wrappers, audit = V2_BUILD_COMPOSITE_MODEL(
        w22o_protocol, adapter_path, device
    )
    bind_context_safe_forward(model)
    return model, wrappers, {
        **audit,
        "training_forward": "Revision5 forward_with_answer_logits inside route context",
        "moe_auxiliary_context_safe": True,
    }


def router_auxiliary_audit(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize the registered Router phase without weakening the pass rule."""

    selected = [
        report
        for report in reports
        if "router" in report.get("phase_audit", {}).get("roles", [])
    ]
    values = [float(report["mean_losses"]["moe_loss"]) for report in selected]
    finite = bool(values) and all(math.isfinite(value) for value in values)
    nonzero = finite and all(abs(value) > 1e-12 for value in values)
    return {
        "router_phase_count": len(selected),
        "router_phase_mean_moe_losses": values,
        "finite": finite,
        "nonzero": nonzero,
    }


def finalize_result(output_dir: Path, mode: str) -> dict[str, Any] | None:
    """Replace v2's provisional status with the stronger v3 auxiliary gate."""

    result_path = output_dir / "result.json"
    if not result_path.is_file():
        return None
    result = json.loads(result_path.read_text())
    auxiliary = router_auxiliary_audit(list(result.get("reports", [])))
    checks = dict(result.get("checks", {}))
    checks.update(
        {
            "router_phase_moe_auxiliary_finite": auxiliary["finite"],
            "router_phase_moe_auxiliary_nonzero": auxiliary["nonzero"],
        }
    )
    passed = bool(checks) and all(checks.values())
    if mode == "smoke" and passed:
        status = "W24_V3_SMOKE_PASSED"
    elif mode == "development" and passed:
        status = "W24_V3_DEVELOPMENT_COMPLETED"
    else:
        status = "W24_V3_GATES_FAILED"
    result.update(
        {
            "format_version": 3,
            "status": status,
            "checks": checks,
            "moe_auxiliary_audit": auxiliary,
            "runner_revision": 3,
        }
    )
    v2.atomic_write_json(result_path, result)
    return result


def main() -> None:
    args = v2.parse_args()
    original_status = v2.EXPECTED_STATUS
    original_builder = v2.build_composite_model
    v2.EXPECTED_STATUS = EXPECTED_STATUS
    v2.build_composite_model = build_context_safe_composite_model
    try:
        v2.main()
    finally:
        v2.EXPECTED_STATUS = original_status
        v2.build_composite_model = original_builder

    result = finalize_result(args.output_dir, args.mode)
    if result is not None:
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "checks": result["checks"],
                    "moe_auxiliary_audit": result["moe_auxiliary_audit"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
