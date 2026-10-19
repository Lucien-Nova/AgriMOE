from scripts.aggregate_stage2b_revision3_candidates import choose_candidate

CONFIGURATIONS = {
    "R3-A": {
        "adapter_bottleneck": 64,
        "adapter_lr": 2e-4,
        "language_objective": "standard",
    },
    "R3-B": {
        "adapter_bottleneck": 128,
        "adapter_lr": 2e-4,
        "language_objective": "standard",
    },
    "R3-C": {
        "adapter_bottleneck": 128,
        "adapter_lr": 5e-4,
        "language_objective": "sample-balanced",
    },
}


def test_revision3_selection_uses_highest_qualified_f1() -> None:
    records = {
        "R3-A": {"qualified": True, "macro_token_f1": 0.721},
        "R3-B": {"qualified": True, "macro_token_f1": 0.731},
        "R3-C": {"qualified": False, "macro_token_f1": 0.741},
    }

    assert choose_candidate(records, CONFIGURATIONS) == "R3-B"


def test_revision3_near_tie_prefers_smaller_adapter() -> None:
    records = {
        "R3-A": {"qualified": True, "macro_token_f1": 0.73000},
        "R3-B": {"qualified": True, "macro_token_f1": 0.73005},
        "R3-C": {"qualified": True, "macro_token_f1": 0.73006},
    }

    assert choose_candidate(records, CONFIGURATIONS) == "R3-A"


def test_revision3_selection_stops_when_none_qualify() -> None:
    records = {
        name: {"qualified": False, "macro_token_f1": 0.75}
        for name in CONFIGURATIONS
    }

    assert choose_candidate(records, CONFIGURATIONS) is None
