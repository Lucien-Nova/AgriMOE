from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from agrimoe.evaluation import file_sha256

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/evaluate_track_a_common_decoder_sealed.py"
)
SPEC = importlib.util.spec_from_file_location("common_decoder_sealed", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_lock(path: Path, *, status: str, protocol_sha256: str) -> str:
    path.write_text(
        json.dumps(
            {
                "status": status,
                "sealed_test_allowed": status == "frozen-sealed-test-authorized",
                "common_decoder_sealed_protocol_sha256": protocol_sha256,
                "code_sha256": {
                    "common_decoder_sealed_evaluator": file_sha256(SCRIPT),
                },
            }
        )
    )
    return file_sha256(path)


def test_common_decoder_sealed_rejects_unfrozen_lock(tmp_path: Path) -> None:
    protocol_sha256 = "a" * 64
    lock_path = tmp_path / "lock.json"
    lock_sha256 = write_lock(
        lock_path,
        status="development",
        protocol_sha256=protocol_sha256,
    )

    with pytest.raises(PermissionError, match="does not authorize"):
        MODULE.verify_comparison_lock(lock_path, lock_sha256, protocol_sha256)


def test_common_decoder_sealed_rejects_protocol_mismatch(tmp_path: Path) -> None:
    lock_path = tmp_path / "lock.json"
    lock_sha256 = write_lock(
        lock_path,
        status="frozen-sealed-test-authorized",
        protocol_sha256="a" * 64,
    )

    with pytest.raises(RuntimeError, match="protocol differ"):
        MODULE.verify_comparison_lock(lock_path, lock_sha256, "b" * 64)
