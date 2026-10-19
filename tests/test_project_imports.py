"""Import-path regression for repository-local CLI modules."""

import os
import subprocess
import sys
from pathlib import Path


def test_repository_scripts_package_resolves_from_project_root(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", "import scripts; print(scripts.__file__)"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(result.stdout.strip()).resolve() == root / "scripts" / "__init__.py"
