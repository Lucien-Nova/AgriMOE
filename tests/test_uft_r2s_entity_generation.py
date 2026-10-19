from scripts.train_uft_r2s_strong_baseline_seed import (
    entity_generation_answer,
    entity_generation_sample_weights,
)


def test_entity_generation_answer_uses_fixed_two_field_contract() -> None:
    answer = entity_generation_answer(
        {"crop": "bell_pepper", "disease": "bacterial_spot"}
    )
    assert answer == "Crop: bell pepper. Disease: bacterial spot."


def test_entity_generation_weights_cover_all_tasks_and_normalize() -> None:
    payload = {
        "records": [
            {
                "sample_id": "a",
                "task": "visual_description",
                "crop": "corn",
                "disease": "rust",
            },
            {
                "sample_id": "b",
                "task": "diagnostic_reasoning",
                "crop": "corn",
                "disease": "rust",
            },
            {
                "sample_id": "c",
                "task": "health_assessment",
                "crop": "rice",
                "disease": "blast",
            },
        ]
    }
    protocol = {
        "training": {"entity_balance_power": 0.5, "maximum_entity_weight": 3.0}
    }
    weights = entity_generation_sample_weights(payload, [0, 1, 2], protocol)
    assert set(weights) == {"a", "b", "c"}
    assert abs(sum(weights.values()) / len(weights) - 1.0) < 1e-7
    assert weights["c"] > weights["a"]
