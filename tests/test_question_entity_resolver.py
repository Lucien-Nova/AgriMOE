from agrimoe.models.language.question_entity_resolver import QuestionEntityRoleResolver


def make_resolver() -> QuestionEntityRoleResolver:
    return QuestionEntityRoleResolver(
        crops=("corn", "tomato", "citrus"),
        diseases=(
            "blight",
            "common_rust",
            "healthy",
            "leaf_blight",
            "maize_lethal_necrosis",
            "mosaic_virus",
            "northern_leaf_blight",
            "phyllosticta_leaf_spot",
        ),
    )


def test_safe_task_resolves_unique_crop_and_disease_targets() -> None:
    resolution = make_resolver().resolve(
        "Why do leaves on this corn plant indicate Common Rust?",
        "Causal Reasoning",
    )

    assert resolution.role_for("crop") == "target"
    assert resolution.role_for("disease") == "target"
    assert [item.canonical_term for item in resolution.mentions] == ["corn", "common_rust"]


def test_longest_match_suppresses_generic_disease_suffixes() -> None:
    resolution = make_resolver().resolve(
        "What confirms Northern Leaf Blight?",
        "Specific Disease Identification",
    )

    diseases = resolution.mentions_for("disease")
    assert len(diseases) == 1
    assert diseases[0].canonical_term == "northern_leaf_blight"
    assert diseases[0].role == "target"


def test_candidate_question_is_comparison_not_target() -> None:
    resolution = make_resolver().resolve(
        "Could this be mosaic virus instead?",
        "Detailed Verification",
    )

    assert resolution.role_for("disease") == "comparison"
    assert resolution.mentions_for("disease")[0].canonical_term == "mosaic_virus"
    assert set(resolution.comparison_cues) == {"could_this_be", "instead"}


def test_difference_question_keeps_both_entities_as_comparisons() -> None:
    resolution = make_resolver().resolve(
        "How does Common Rust differ from Northern Leaf Blight?",
        "Detailed Verification",
    )

    diseases = resolution.mentions_for("disease")
    assert [item.canonical_term for item in diseases] == [
        "common_rust",
        "northern_leaf_blight",
    ]
    assert {item.role for item in diseases} == {"comparison"}
    assert "differ_from" in resolution.comparison_cues


def test_health_alternative_cannot_override_visual_evidence() -> None:
    resolution = make_resolver().resolve(
        "Is this leaf healthy or diseased?",
        "General Health Assessment",
    )

    assert resolution.role_for("disease") == "comparison"
    assert resolution.mentions_for("disease")[0].canonical_term == "healthy"
    assert "health_alternative" in resolution.comparison_cues


def test_counterfactual_entity_remains_ambiguous_without_comparison_cue() -> None:
    resolution = make_resolver().resolve(
        "If this Phyllosticta leaf spot had been treated earlier, how would it look?",
        "Counterfactual Reasoning",
    )

    assert resolution.role_for("disease") == "ambiguous"
    assert resolution.mentions_for("disease")[0].evidence == "task_not_target_safe"


def test_local_negation_blocks_target_role() -> None:
    resolution = make_resolver().resolve(
        "What indicates this is not common rust?",
        "Specific Disease Identification",
    )

    assert resolution.role_for("disease") == "comparison"
    assert resolution.mentions_for("disease")[0].evidence == "local_negation"


def test_missing_category_is_reported_as_absent() -> None:
    resolution = make_resolver().resolve(
        "What disease is visible in the image?",
        "Specific Disease Identification",
    )

    assert resolution.role_for("crop") == "absent"
    assert resolution.role_for("disease") == "absent"
    assert resolution.to_dict()["mentions"] == []
