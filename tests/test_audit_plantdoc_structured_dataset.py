import pytest

from scripts.audit_plantdoc_structured_dataset import class_metadata, exact_groups


def test_author_label_preserved_without_inventing_healthy_state():
    apple = class_metadata("Apple leaf")
    assert apple["crop_id"] == "apple"
    assert apple["class_kind"] == "generic_leaf_class_health_unspecified"
    assert apple["healthy_label_certified"] is False
    disease = class_metadata("Apple Scab Leaf")
    assert disease["crop_id"] == "apple" and disease["condition_text_from_directory"] == "scab leaf"
    assert disease["class_kind"] == "named_disease_condition"
    pest = class_metadata("Tomato two spotted spider mites leaf")
    assert pest["class_kind"] == "named_pest_condition"
    assert class_metadata("Soyabean leaf")["spelling_alias_applied"] is True
    with pytest.raises(ValueError):
        class_metadata("Unknown leaf")


def test_exact_duplicates_flag_split_and_label_conflicts():
    rows = [
        {"sha256": "same", "relative_path": "train/a/1.jpg", "split": "train", "class": "a"},
        {"sha256": "same", "relative_path": "test/b/2.jpg", "split": "test", "class": "b"},
    ]
    groups = exact_groups(rows)
    assert len(groups) == 1 and groups[0]["cross_split"] and groups[0]["conflicting_author_labels"]
