from scripts.audit_w35_head_confirmation_pool import sampling_stratum


def test_strata_are_public_question_and_train_metadata_not_predictions():
    assert (
        sampling_stratum("General Health Assessment", "Is this healthy?", "healthy")
        == "health_healthy"
    )
    assert (
        sampling_stratum("General Health Assessment", "Is this healthy?", "disease")
        == "health_diseased"
    )
    assert (
        sampling_stratum("General Health Assessment", "Is this healthy?", "unknown")
        == "health_other"
    )
    assert (
        sampling_stratum("Plant Species Identification", "What crop is this?", "healthy")
        == "species_direct"
    )
    assert (
        sampling_stratum("Plant Species Identification", "Is this a Cherry leaf?", "disease")
        == "species_named_judgment"
    )
