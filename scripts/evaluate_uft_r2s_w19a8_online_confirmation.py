#!/usr/bin/env python3
"""Run corrected W19-A8 confirmation while preserving the failed W19-A6 runner."""

from __future__ import annotations

from typing import Any

import torch

from scripts import evaluate_uft_r2s_w19a6_online_confirmation as base


EXPECTED_STATUS = "W19A8_THREE_D3_SEED_ONLINE_CONFIRMATION_PREREGISTERED"
_ORIGINAL_BUILD_UNIFIED_MODEL = base.build_unified_model


def build_unified_model_compatible(
    protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, Any, dict[str, Any]]:
    """Translate the registered model_seed into the legacy shared-loader field."""

    compatible = dict(protocol)
    compatible["execution"] = dict(protocol["execution"])
    compatible["execution"]["seed"] = int(protocol["execution"]["model_seed"])
    return _ORIGINAL_BUILD_UNIFIED_MODEL(compatible, device)


def main() -> None:
    base.EXPECTED_STATUS = EXPECTED_STATUS
    base.build_unified_model = build_unified_model_compatible
    base.main()


if __name__ == "__main__":
    main()
