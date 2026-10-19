from scripts.prepare_plantdoc_head_confirmation import crop_balanced


def test_selection_uses_source_crop_group_and_content_not_model_scores():
    rows = [
        {"crop_id": c, "sha256": f"{c}{i}", "relative_path": f"{c}/{i}", "answer": "unread"}
        for c in ("apple", "tomato")
        for i in range(5)
    ]
    used = set()
    selected = crop_balanced(rows, 6, "seed", used)
    assert len(selected) == len(used) == 6
    assert sum(r["crop_id"] == "apple" for r in selected) == 3
    assert sum(r["crop_id"] == "tomato" for r in selected) == 3
    for r in rows:
        r["answer"] = "changed"
    assert [r["sha256"] for r in selected] == [
        r["sha256"] for r in crop_balanced(rows, 6, "seed", set())
    ]
