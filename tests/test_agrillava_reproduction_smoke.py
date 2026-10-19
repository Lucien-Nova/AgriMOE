"""Static checks for the final Agri-LLaVA reproduction Smoke entry point."""

from __future__ import annotations

import ast
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "smoke_agrillava_reproduction.py"


def test_smoke_script_is_valid_python() -> None:
    tree = ast.parse(SCRIPT.read_text())
    function_names = {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    assert {"sha256_file", "parse_checksum_manifest", "main"} <= function_names


def test_smoke_refuses_existing_output() -> None:
    source = SCRIPT.read_text()
    assert "refusing to overwrite Smoke output" in source
    assert '"sealed_test_used": False' in source
    assert '"quality_claim_authorized": False' in source
