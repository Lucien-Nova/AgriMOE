#!/usr/bin/env python3
"""Evaluate the frozen PlantExpertVQA-80k AgriMoE candidate on Development."""

from __future__ import annotations

from scripts import evaluate_qwen25_vl7b_development as evaluator
from scripts import train_qwen25_vl7b_rgb_warmstart_screen as warmstart
from scripts.train_qwen25_vl7b_rgb_plantexpert80k import EXPECTED_PROTOCOL_STATUS


def main() -> None:
    warmstart.EXPECTED_STATUS = EXPECTED_PROTOCOL_STATUS
    evaluator.ARM_TO_TRAINING_ARM = {
        "b1_warm_moe": "b1_warm_moe",
        "b2_warm_moe_gate": "b2_warm_moe_gate",
    }
    evaluator.main()


if __name__ == "__main__":
    main()
