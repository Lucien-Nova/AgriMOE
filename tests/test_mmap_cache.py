from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest
import torch

from agrimoe.data.mmap_cache import load_private_mmap_cache
from scripts import train_stage3_revision1_formal_mmap as formal_mmap


def test_private_mmap_load_preserves_payload_and_source_file(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.pt"
    torch.save({"format_version": 2, "tensor": torch.arange(8)}, cache_path)
    source_bytes = cache_path.read_bytes()

    payload = load_private_mmap_cache(cache_path)
    assert payload["tensor"].tolist() == list(range(8))

    # MAP_PRIVATE permits local writes but must never persist them to the shared archive.
    payload["tensor"][0] = 99
    assert cache_path.read_bytes() == source_bytes
    reloaded = torch.load(cache_path, map_location="cpu", weights_only=False)
    assert reloaded["tensor"][0].item() == 0


def test_private_mmap_load_rejects_missing_cache(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_private_mmap_cache(tmp_path / "missing.pt")


def test_formal_mmap_wrapper_preserves_provenance_and_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_path = tmp_path / "formal-cache.pt"
    expected_provenance = {"format_version": 1, "source": "accepted-cache"}
    torch.save(
        {
            "format_version": 2,
            "provenance": expected_provenance,
            "train": ["train-sample"],
            "val": ["development-sample"],
        },
        cache_path,
    )
    monkeypatch.setattr(
        formal_mmap,
        "build_cache_provenance",
        lambda args: expected_provenance,
    )
    args = Namespace(cache_path=cache_path, rebuild_cache=False)

    train, development, provenance = formal_mmap.prepare_mmap_cache(
        args,
        torch.device("cpu"),
    )

    assert train == ["train-sample"]
    assert development == ["development-sample"]
    assert provenance["source"] == "accepted-cache"
    assert provenance["runtime_cache_loading"]["copy_policy"] == "copy-on-write"
