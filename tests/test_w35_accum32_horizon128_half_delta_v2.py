from __future__ import annotations

import json
from pathlib import Path

from scripts import materialize_w35_accum32_horizon128_half_delta_v2 as half


def test_path_safe_json_writer_is_atomic_and_serializes_paths(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    half.write_json_path_safe(output, {"path": tmp_path / "input.json"})
    assert json.loads(output.read_text()) == {"path": str(tmp_path / "input.json")}
    assert not output.with_suffix(".json.tmp").exists()
