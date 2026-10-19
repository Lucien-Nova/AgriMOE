from __future__ import annotations

import json
from pathlib import Path

from scripts import materialize_w35_accum32_horizon128_half_delta_v1 as common
from scripts import materialize_w35_accum32_horizon128_three_eighths_v1 as scaled


ROOT = Path(__file__).resolve().parents[1]


def test_registered_scale_is_between_safe_structured_crossings() -> None:
    assert 0.276935 < scaled.SCALE < 0.399995


def test_actual_endpoint_projection_has_one_numeric_improvement() -> None:
    completion = json.loads(
        (ROOT / "outputs/w35_accum32_horizon128_monitor_outputs_gpu5_20260911_v2/completion.json").read_text()
    )
    parent = common.load_rows(completion, "parent")
    candidate = common.load_rows(completion, common.SOURCE_CASE)
    result = common.projected_structured_decisions(parent, candidate, scaled.SCALE)
    assert result["transition_count"] == 1
    assert result["effects"] == {"numeric::improved": 1}
