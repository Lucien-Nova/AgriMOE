import pytest
from scripts import seal_native_gpu2_isolated_replay as worker


def test_receipts_must_match_registered_archive_and_full_weight_fingerprint():
    expected = {str(i): "archived" for i in range(5)}
    value = {
        "arm": "native_lora",
        "config_sha256": worker.registration.REPLAY_CONFIG_SHA,
        "n": 5,
        "exact_matches": 5,
        "frozen_weights_unchanged": True,
        "frozen_weight_fingerprint_sha256": "a" * 64,
        "reference_answers_read": False,
        "new_confirmation_cohort_consumed": False,
        "rows": [
            {
                "sample_id": k,
                "prediction": v,
                "archived_prediction": v,
                "exact_match_to_archived": True,
            }
            for k, v in expected.items()
        ],
    }
    worker.validate_result("native_lora", value, expected, "a" * 64)
    value["rows"][0]["prediction"] = "different"
    with pytest.raises(ValueError, match="does not match"):
        worker.validate_result("native_lora", value, expected, "a" * 64)
    value["rows"][0]["prediction"] = "archived"
    value["frozen_weight_fingerprint_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="contract differs"):
        worker.validate_result("native_lora", value, expected, "a" * 64)
