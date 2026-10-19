from __future__ import annotations

import pytest

from agrimoe.models.language.answer_mode_router import answer_mode_spec


def test_answer_modes_select_explicit_decoder_contracts() -> None:
    assert answer_mode_spec(
        "choice", options=("yes", "no"), valid_letters=("A", "B")
    ).decoder == "constrained_first_token"
    assert answer_mode_spec("bbox").output_constraint == "four_coordinates"
    assert answer_mode_spec("generation").output_constraint == "free_text"


def test_choice_contract_rejects_missing_or_duplicate_candidates() -> None:
    with pytest.raises(ValueError, match="requires"):
        answer_mode_spec("choice")
    with pytest.raises(ValueError, match="unique"):
        answer_mode_spec("multi_choice", options=("a", "b"), valid_letters=("A", "A"))


def test_unknown_answer_mode_fails_at_routing_boundary() -> None:
    with pytest.raises(ValueError, match="unsupported answer mode"):
        answer_mode_spec("unknown")


def test_training_contract_can_validate_mode_without_candidate_metadata() -> None:
    assert answer_mode_spec("choice", validate_candidates=False).name == "choice"
