import inspect

import pytest

from scripts.w35_development_decoder_revision import revise_prediction, trim_dialogue_tail


@pytest.mark.parametrize("text,expected", [
    ("No\nHuman: Next question", "No"), ("Yesuser\nAnother question", "Yes"),
    ("Rice\nuser\nNext question", "Rice"), ("Rice<|im_end|>", "Rice"),
    ("This is a rice plant.", "This is a rice plant."),
    ("Corn (Zea mays)", "Corn (Zea mays)"),
])
def test_only_explicit_boundaries_are_trimmed(text, expected):
    assert trim_dialogue_tail(text) == expected


def test_no_reference_or_reference_loss_input():
    assert set(inspect.signature(revise_prediction).parameters) == {
        "generated", "fallback", "answer_mode", "candidates", "strategy",
    }


def test_trim_only_keeps_frozen_candidate_selection():
    assert revise_prediction(generated="No\nHuman: Q", fallback="yes", answer_mode="short",
                             candidates=["yes", "no"], strategy="trim_only") == "yes"


def test_covered_generation_can_override_likelihood_without_gold():
    assert revise_prediction(generated="No\nHuman: Q", fallback="yes", answer_mode="short",
                             candidates=["yes", "no"], strategy="trim_train_covered") == "no"


def test_out_of_candidate_generation_falls_back():
    assert revise_prediction(generated="Maybe", fallback="yes", answer_mode="short",
                             candidates=["yes", "no"], strategy="trim_train_covered") == "yes"


@pytest.mark.parametrize("mode", ["generation", "choice", "bbox"])
def test_untargeted_outputs_are_byte_unchanged(mode):
    assert revise_prediction(generated="No\nHuman: Q", fallback=" original\n", answer_mode=mode,
                             strategy="trim_train_covered") == " original\n"


def test_empty_or_invalid_range_not_used():
    for text in ("", "unknown", "120%-150%"):
        assert revise_prediction(generated=text, fallback="0%-10%", answer_mode="numeric_range",
                                 strategy="trim_train_covered") == "0%-10%"


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        revise_prediction(generated="x", fallback="x", answer_mode="short", strategy="gold")
