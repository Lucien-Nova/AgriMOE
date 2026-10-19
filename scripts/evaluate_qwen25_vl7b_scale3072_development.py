#!/usr/bin/env python3
"""Evaluate the Scale3072 B1/B2 arms with the frozen Development runner."""

from __future__ import annotations

from scripts import evaluate_qwen25_vl7b_development as evaluator

SCALE_ARM_TO_TRAINING_ARM = {
    "b1_warm_moe": "b1_warm_moe",
    "b2_warm_moe_gate": "b2_warm_moe_gate",
}


def main() -> None:
    evaluator.ARM_TO_TRAINING_ARM = SCALE_ARM_TO_TRAINING_ARM
    evaluator.main()


if __name__ == "__main__":
    main()
