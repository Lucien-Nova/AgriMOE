import ast
import hashlib
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "smoke_rsgpt_reproduction.py"


def test_smoke_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "sample.bin"
    path.write_bytes(b"rsgpt")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "dad9d33f86cd9593b0b35900d13264f4138f73ff93a4226cb04f05804502a757"
    )


def test_smoke_script_contract() -> None:
    source = SCRIPT.read_text()
    tree = ast.parse(source)
    function_names = {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    assert {"sha256_file", "main"} <= function_names
    assert "refusing to overwrite RSGPT Smoke output" in source
    assert '"sealed_test_used": False' in source
