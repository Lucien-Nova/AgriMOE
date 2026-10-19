from scripts.aggregate_stage2b_revision2_candidates import choose_candidate

CONFIGURATIONS = {
    "R2-A": {"visual_lr": 2e-6, "retention_interval": 16},
    "R2-B": {"visual_lr": 2e-6, "retention_interval": 8},
    "R2-C": {"visual_lr": 1e-6, "retention_interval": 8},
}


def test_candidate_selection_uses_highest_qualified_f1() -> None:
    records = {
        "R2-A": {"qualified": True, "macro_token_f1": 0.72},
        "R2-B": {"qualified": True, "macro_token_f1": 0.73},
        "R2-C": {"qualified": False, "macro_token_f1": 0.74},
    }

    assert choose_candidate(records, CONFIGURATIONS) == "R2-B"


def test_candidate_near_tie_prefers_lower_visual_lr() -> None:
    records = {
        "R2-A": {"qualified": True, "macro_token_f1": 0.73000},
        "R2-B": {"qualified": True, "macro_token_f1": 0.73005},
        "R2-C": {"qualified": True, "macro_token_f1": 0.73001},
    }

    assert choose_candidate(records, CONFIGURATIONS) == "R2-C"


def test_candidate_selection_stops_when_none_qualify() -> None:
    records = {
        name: {"qualified": False, "macro_token_f1": 0.75}
        for name in CONFIGURATIONS
    }

    assert choose_candidate(records, CONFIGURATIONS) is None
