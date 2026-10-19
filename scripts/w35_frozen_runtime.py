"""Restore the registered W35 bridge bytes and load them without editing shared code."""

from __future__ import annotations

import argparse
import hashlib
import importlib.abc
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = "agrimoe.models.language.qwen_bridge"
CURRENT_SHA256 = "7111b0e424b39deb89165d391cfbfd256ddcee911d638544ab54f3ab4feb9651"
W35_SHA256 = "5c6b51216e72e64108cedce75f1ff8a4b8737f73504eb9cbb2699b41cf11b59d"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registered_bridge_bytes(current: bytes) -> bytes:
    if hashlib.sha256(current).hexdigest() != CURRENT_SHA256:
        raise ValueError("Shared bridge differs from the inspected post-W35 source")
    source = current.decode("utf-8")
    replacements = [
        ("        max_answer_tokens: int = 128,\n", "", 2),
        ("        max_sequence_tokens: int = 1024,\n", "", 2),
        (
            "        if max_answer_tokens <= 0 or max_sequence_tokens <= 0:\n"
            '            raise ValueError("token limits must be positive")\n'
            "        if max_answer_tokens >= max_sequence_tokens:\n"
            '            raise ValueError("max_answer_tokens must be smaller than '
            'max_sequence_tokens")\n',
            "",
            1,
        ),
        (
            "        self.max_answer_tokens = int(max_answer_tokens)\n"
            "        self.max_sequence_tokens = int(max_sequence_tokens)\n",
            "",
            1,
        ),
        (
            "            max_answer_tokens=max_answer_tokens,\n"
            "            max_sequence_tokens=max_sequence_tokens,\n",
            "",
            1,
        ),
        ("                    max_length=self.max_answer_tokens,\n",
         "                    max_length=128,\n", 1),
        (
            "        if max_length > self.max_sequence_tokens:\n"
            "            raise ValueError(\n"
            '                "visual-language sequence exceeds the registered maximum: "\n'
            '                f"observed={max_length} maximum={self.max_sequence_tokens}"\n'
            "            )\n",
            "",
            1,
        ),
    ]
    for old, new, count in replacements:
        if source.count(old) != count:
            raise ValueError("Historical token-limit patch context no longer matches")
        source = source.replace(old, new)
    restored = source.encode("utf-8")
    if hashlib.sha256(restored).hexdigest() != W35_SHA256:
        raise ValueError("Restored source is not byte-identical to W35 registration")
    return restored


class FrozenBridgeFinder(importlib.abc.MetaPathFinder):
    def __init__(self, path: Path) -> None:
        self.path = path

    def find_spec(self, fullname, path=None, target=None):
        if fullname == MODULE:
            return importlib.util.spec_from_file_location(fullname, self.path)
        return None


def install_registered_bridge(path: Path) -> FrozenBridgeFinder:
    if MODULE in sys.modules:
        raise RuntimeError("Install W35 isolation before importing any bridge-dependent module")
    if digest(path) != W35_SHA256:
        raise ValueError("Isolated bridge does not match W35 registration")
    finder = FrozenBridgeFinder(path.resolve())
    sys.meta_path.insert(0, finder)
    return finder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    current = ROOT / "agrimoe/models/language/qwen_bridge.py"
    restored = registered_bridge_bytes(current.read_bytes())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    snapshot = args.output_dir / "qwen_bridge.py"
    snapshot.write_bytes(restored)
    report = {
        "status": "REGISTERED_W35_BRIDGE_BYTES_RESTORED",
        "shared_source": {"path": str(current), "sha256": digest(current)},
        "isolated_source": {"path": str(snapshot.resolve()), "sha256": digest(snapshot)},
        "provenance": {
            "reversed_edit_timestamp": "2026-08-31T05:40:47.202Z",
            "change": "Configurable answer/sequence token limits added after W35 evaluation",
            "verification": (
                "Byte-identical SHA-256 to W35 training registration, not approximation"
            ),
        },
        "shared_source_unchanged": digest(current) == CURRENT_SHA256,
        "model_forwards": 0,
        "parameter_updates": 0,
        "test_forwards": 0,
    }
    (args.output_dir / "restoration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
