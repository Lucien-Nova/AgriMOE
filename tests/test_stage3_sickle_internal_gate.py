from pathlib import Path

from scripts.evaluate_stage3_sickle_internal_gate import file_sha256


def test_internal_gate_sha256_is_stable(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"frozen-checkpoint")

    assert file_sha256(checkpoint) == (
        "eb34e0c243f4f0947df3c07e185e05a43b87b3f353a31fb5c018293d2ff2f138"
    )
