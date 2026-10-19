from __future__ import annotations

import pytest

from scripts import aggregate_uft_r2s_w24_v7_paper_evidence_v2 as aggregate_v2


def test_efficiency_redirect_is_exact_and_does_not_accept_other_inputs() -> None:
    calls: list[str] = []

    def loader(path: str) -> dict[str, str]:
        calls.append(path)
        return {"path": path}

    result = aggregate_v2.redirect_efficiency_state(
        aggregate_v2.V1_EFFICIENCY_PATH, loader
    )
    assert result == {"path": aggregate_v2.V2_EFFICIENCY_PATH}
    assert calls == [aggregate_v2.V2_EFFICIENCY_PATH]
    with pytest.raises(ValueError, match="unexpected efficiency path"):
        aggregate_v2.redirect_efficiency_state("other.json", loader)
