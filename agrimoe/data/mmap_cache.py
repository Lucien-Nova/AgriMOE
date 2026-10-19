"""Memory-efficient loading for immutable PyTorch tensor caches."""

from __future__ import annotations

import mmap
import os
from pathlib import Path
from typing import Any

import torch


def load_private_mmap_cache(path: str | Path) -> Any:
    """Load an uncompressed PyTorch archive through a private file mapping.

    ``MAP_PRIVATE`` lets concurrent workers share clean file-backed pages while
    keeping any accidental in-process tensor mutation copy-on-write. Changes
    therefore cannot alter the cache file or leak into another Seed process.
    """

    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    if os.name != "posix":
        raise RuntimeError("private mmap cache loading currently requires POSIX")
    with torch.serialization.set_default_mmap_options(mmap.MAP_PRIVATE):
        return torch.load(
            resolved,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
