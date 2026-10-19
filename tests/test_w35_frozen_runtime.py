import hashlib
import os
import subprocess
import sys

import pytest

from scripts.w35_frozen_runtime import (
    ROOT,
    W35_SHA256,
    install_registered_bridge,
    registered_bridge_bytes,
)


def test_reconstruction_is_exact_and_does_not_edit_shared_source():
    path = ROOT / "agrimoe/models/language/qwen_bridge.py"
    current = path.read_bytes()
    restored = registered_bridge_bytes(current)
    assert hashlib.sha256(restored).hexdigest() == W35_SHA256
    assert path.read_bytes() == current
    with pytest.raises(ValueError, match="Shared bridge"):
        registered_bridge_bytes(current + b"\n")


def test_bad_snapshot_is_never_installed(tmp_path):
    snapshot = tmp_path / "qwen_bridge.py"
    snapshot.write_text("not the registered source\n")
    with pytest.raises((ValueError, RuntimeError)):
        install_registered_bridge(snapshot)


def test_fresh_process_import_uses_only_the_registered_snapshot(tmp_path):
    snapshot = tmp_path / "qwen_bridge.py"
    snapshot.write_bytes(registered_bridge_bytes(
        (ROOT / "agrimoe/models/language/qwen_bridge.py").read_bytes()
    ))
    code = """
import inspect
import sys
from pathlib import Path
from scripts.w35_frozen_runtime import install_registered_bridge
p = Path(sys.argv[1])
install_registered_bridge(p)
from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
assert Path(inspect.getfile(QwenVisionLanguageBridge)).resolve() == p.resolve()
assert 'max_sequence_tokens' not in inspect.signature(QwenVisionLanguageBridge.__init__).parameters
try:
    install_registered_bridge(p)
except RuntimeError:
    pass
else:
    raise AssertionError('Late runtime replacement was allowed')
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(snapshot)],
        cwd=ROOT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT),
             "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
