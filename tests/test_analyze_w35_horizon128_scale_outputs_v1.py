import pytest

from scripts.analyze_w35_horizon128_scale_outputs_v1 import surface_relation


@pytest.mark.parametrize(
    "parent,candidate,expected",
    [
        ("Apple", "apple", {"changed": True, "case_only": True, "punctuation_or_case_only": True}),
        ("red apple.", "red apple!", {"case_only": False, "punctuation_or_case_only": True}),
        ("red apple", "red apple tree", {"prefix_boundary_compatible": True}),
        ("red apple", "yellow banana", {"punctuation_or_case_only": False, "prefix_boundary_compatible": False}),
    ],
)
def test_surface_relation_classifies_decoded_changes(parent, candidate, expected):
    result = surface_relation(parent, candidate)
    for key, value in expected.items():
        assert result[key] is value


def test_surface_relation_counts_words_without_treating_punctuation_as_content():
    result = surface_relation("A red apple.", "A red, ripe apple!")
    assert result["parent_word_count"] == 3
    assert result["candidate_word_count"] == 4
    assert result["changed"] is True
    assert result["punctuation_or_case_only"] is False
