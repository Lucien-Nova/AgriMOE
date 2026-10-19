"""Path-safe publication wrapper for the v1 half-delta materializer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts import materialize_w35_accum32_horizon128_half_delta_v1 as original
from scripts.w35_frozen_runtime import ROOT


OUTPUT = ROOT / "outputs/w35_accum32_horizon128_half_delta_20260911_v2"
SCRIPT = ROOT / "scripts/materialize_w35_accum32_horizon128_half_delta_v2.py"
TEST = ROOT / "tests/test_w35_accum32_horizon128_half_delta_v2.py"


def write_json_path_safe(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n"
    )
    temporary.replace(path)


def main() -> None:
    original.OUTPUT = OUTPUT
    original.SCRIPT = SCRIPT
    original.TEST = TEST
    original.write_json = write_json_path_safe
    original.main()


if __name__ == "__main__":
    main()
