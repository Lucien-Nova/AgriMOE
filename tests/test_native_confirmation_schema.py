from scripts.native_confirmation_schema import parsed_crop, semantic_prediction


def test_negated_crop_is_not_counted_as_positive_evidence():
    row = {"public_subtype": "named", "asked_crop": "potato"}
    assert semantic_prediction("No, the leaf is not from a potato plant.", row) == "no"
    assert semantic_prediction("No, it is a potato leaf.", row) == "unknown"
    assert semantic_prediction("No, it is a rice plant.", row) == "no"
    assert parsed_crop("Not cherry but tomato") == "tomato"


def test_new_uniform_parser_preserves_unsupported_direct_predictions_as_wrong_labels():
    assert semantic_prediction("Rice", {"public_subtype": "direct"}) == "rice"
    assert semantic_prediction("Maybe tomato", {"public_subtype": "direct"}) == "unknown"
    assert semantic_prediction("Healthy", {"public_subtype": "health"}) == "healthy"
    assert semantic_prediction("Yes", {"public_subtype": "health"}) == "unknown"
