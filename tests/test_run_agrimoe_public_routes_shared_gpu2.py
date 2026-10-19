from pathlib import Path
import pytest
from scripts import run_agrimoe_public_routes_shared_gpu2 as launcher


def test_shared_launcher_pin_rejects_changes_and_symlinks(tmp_path):
    p = tmp_path / "file.json"
    p.write_text("{}")
    spec = {"path": str(p), "sha256": launcher.digest(p)}
    assert launcher.checked(spec) == p
    p.write_text('{"changed":true}')
    with pytest.raises(ValueError):
        launcher.checked(spec)
    alias = tmp_path / "alias"
    alias.symlink_to(p)
    with pytest.raises(ValueError):
        launcher.checked({"path": str(alias), "sha256": launcher.digest(p)})
