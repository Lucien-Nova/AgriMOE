from scripts.aggregate_stage3_revision4_calibration import assess_calibration_gate


def _validation(macro: float, task_values: list[float], entropy: float, task_mi: float):
    return {
        "macro_dataset_task_token_f1": macro,
        "dataset_task_metrics": {
            f"PlantExpertVQA::task_{index}": {"token_f1": value}
            for index, value in enumerate(task_values)
        },
        "routing": {
            "normalized_entropy": entropy,
            "task_expert_mutual_information": task_mi,
        },
    }


def test_calibration_gate_passes_only_when_all_registered_thresholds_hold():
    baseline = {"validation": _validation(0.30, [0.30] * 6, 0.8, 0.01)}
    seeds = [
        {"validation": _validation(0.31, [0.31] * 6, 0.9, 0.02)},
        {"validation": _validation(0.305, [0.305] * 6, 0.8, 0.03)},
        {"validation": _validation(0.299, [0.299] * 6, 0.7, 0.02)},
    ]

    gate, comparison = assess_calibration_gate(seeds, baseline)

    assert gate["passed"] is True
    assert comparison["seed_wins"] == 2
    assert comparison["worst_task_mean_delta"] > -0.010


def test_calibration_gate_rejects_safety_task_regression():
    baseline = {"validation": _validation(0.30, [0.30] * 6, 0.8, 0.01)}
    task_values = [0.32, 0.32, 0.32, 0.29, 0.32, 0.32]
    seeds = [
        {"validation": _validation(0.315, task_values, 0.9, 0.02)}
        for _ in range(3)
    ]

    gate, _ = assess_calibration_gate(seeds, baseline)

    assert gate["passed"] is False
    assert gate["checks"]["disease_identification_delta_safe"] is False
