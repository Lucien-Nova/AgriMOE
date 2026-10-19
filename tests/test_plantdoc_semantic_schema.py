import pytest

from scripts.plantdoc_semantic_schema import crop_prediction, health_prediction, semantic_prediction


def test_semantic_crop_surface_equivalence_and_conservative_unknowns():
    assert crop_prediction("This is a tomato plant.") == "tomato"
    assert crop_prediction("Soyabean leaf") == "soybean"
    assert crop_prediction("Maybe a tomato") == "unknown"
    assert crop_prediction("A tomato or potato plant") == "unknown"
    assert crop_prediction("This is not tomato, this is grape.") == "grape"
    assert crop_prediction("This is rice.") == "unknown"


def test_health_sentence_not_reference_template_and_no_unjustified_polarity():
    assert health_prediction("This leaf is healthy.") == "healthy"
    assert health_prediction("Diseased") == "diseased"
    assert health_prediction("This leaf is not healthy.") == "diseased"
    assert health_prediction("No") == "unknown"
    assert health_prediction("Not infected") == "unknown"
    assert health_prediction("It might be diseased") == "unknown"
    assert health_prediction("Healthy but diseased") == "unknown"


def test_named_uses_only_public_asked_crop_not_target():
    row = {"public_subtype": "named", "asked_crop": "cherry"}
    assert semantic_prediction("This is a cherry leaf.", row) == "yes"
    assert semantic_prediction("Grape", row) == "no"
    assert semantic_prediction("Yes, this is cherry.", row) == "yes"
    assert semantic_prediction("Yes, this is grape.", row) == "unknown"
    assert semantic_prediction("No, this is cherry.", row) == "unknown"
    with pytest.raises(ValueError):
        semantic_prediction("apple", {"public_subtype": "not_registered"})
