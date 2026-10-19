from scripts.audit_w35_supplement_annotation_schema import (
    answer_surface,
    explicit_health_annotation,
    first_pair,
    question_schema,
)


def test_first_pair_never_uses_later_assistant_context():
    record = {
        "conversations": [
            {"from": "human", "value": "What crop is this?<image>"},
            {"from": "gpt", "value": "Tomato."},
            {"from": "human", "value": "Is it healthy?"},
            {"from": "gpt", "value": "Yes."},
        ]
    }
    assert first_pair(record) == ("What crop is this?", "Tomato.")


def test_conservative_health_text_is_not_automatically_verified_truth():
    assert explicit_health_annotation("This leaf is healthy.") == "explicit_healthy_text"
    assert explicit_health_annotation("This leaf is not healthy.") == "explicit_diseased_text"
    assert explicit_health_annotation("This leaf is infected.") == "explicit_diseased_text"
    assert explicit_health_annotation("This leaf might be unhealthy.") == "uncertain_source_text"
    assert (
        explicit_health_annotation("It looks healthy but is infected.") == "conflicting_source_text"
    )
    assert explicit_health_annotation("Keep the plant healthy.") == "advice_not_state"
    assert explicit_health_annotation("Yes.") == "unresolved_source_text"


def test_question_schema_rejects_management_and_long_description_as_species():
    assert question_schema("What plant is this?") == "species_direct"
    assert question_schema("How is the overall health of the leaves?") == "health_status"
    assert question_schema("Is this a Cherry leaf?") == "potential_species_named_judgment"
    assert question_schema("What disease is affecting this plant?") == "other_or_descriptive"
    assert (
        question_schema("What crop management measures should be used?") == "other_or_descriptive"
    )
    assert answer_surface("Yes.") == "yes_no_only"


def test_negated_disease_is_not_automatically_positive_disease():
    assert (
        explicit_health_annotation("This leaf is not infected.") == "negated_state_requires_review"
    )
