"""No-reference, mode-preserving rescue rule tests."""

import pytest

from scripts.evaluate_w35_mode_contract_rescue import choose_prediction


def choose(mode, generated, fallback="no", ranked="no", candidates=()):
    return choose_prediction(
        answer_mode=mode,
        generated=generated,
        fallback=fallback,
        ranked=ranked,
        candidates=candidates,
    )


def test_no_reference_argument_and_generation_choice_unchanged():
    with pytest.raises(TypeError):
        choose_prediction(
            answer_mode="short",
            generated="yes",
            fallback="no",
            ranked="no",
            candidates=("yes", "no"),
            reference="yes",
        )
    assert choose("generation", "yes", "original", "original") == ("original", "unchanged")
    assert choose("choice", "A", "B", "B") == ("B", "unchanged")
    with pytest.raises(ValueError):
        choose("choice", "A", "B", "A")


def test_free_generation_trims_only_explicit_role_boundary():
    assert choose("short", "No\nHuman: hello", "old", "old") == ("No", "trimmed_free_generation")
    assert choose("short", "No known disease", "old", "old") == (
        "No known disease",
        "trimmed_free_generation",
    )
    assert choose("numeric", "not a number", "old", "old") == ("old", "unparsed_fallback")


def test_valid_train_candidate_generation_beats_ranked_without_label():
    assert choose("short", "Yesuser\n", "no", "no", ("yes", "no")) == (
        "yes",
        "generated_valid_train_candidate",
    )
    assert choose("numeric_range", "20%-30%", "10%-20%", "10%-20%", ("10%-20%", "20%-30%")) == (
        "20%-30%",
        "generated_valid_train_candidate",
    )
    assert choose("short", "unrecognized", "no", "yes", ("yes", "no")) == (
        "yes",
        "train_aligned_candidate_ranking",
    )
    with pytest.raises(ValueError):
        choose("short", "yes", "no", "invented", ("yes", "no"))


def test_candidate_cannot_be_duplicated_or_ambiguous():
    with pytest.raises(ValueError):
        choose("short", "yes", "no", "yes", ("yes", "yes"))
    assert choose("short", "yes", "yes", "yes", ("Yes", "yes")) == (
        "yes",
        "train_aligned_candidate_ranking",
    )
