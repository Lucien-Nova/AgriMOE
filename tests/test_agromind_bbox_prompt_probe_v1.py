from scripts.run_agromind_bbox_prompt_probe_v1 import box_metrics


def test_box_metrics_separate_format_from_correctness():
    rows = [
        dict(
            sample_id=str(i),
            dataset="AgroMind",
            task_category="BD",
            answer_mode="bbox",
            reference="0.1, 0.2, 0.4, 0.6",
            prediction=answer,
        )
        for i, answer in enumerate(
            ("0.1, 0.2, 0.4, 0.6", "0.6, 0.6, 0.9, 0.9", "a box")
        )
    ]
    assert box_metrics(rows) == {
        "sample_count": 3,
        "parsed_count": 2,
        "mean_iou": 1 / 3,
        "accuracy_iou_0_5": 1 / 3,
    }


def test_candidate_replaces_old_format_instruction():
    from scripts.run_agromind_bbox_prompt_probe_v1 import (
        ORIGINAL_FORMAT,
        decimal_prompt,
    )

    prompt = decimal_prompt("Locate the object.\n\n" + ORIGINAL_FORMAT)
    assert prompt.startswith("Locate the object.\n\n")
    assert ORIGINAL_FORMAT not in prompt and "without brackets" in prompt
