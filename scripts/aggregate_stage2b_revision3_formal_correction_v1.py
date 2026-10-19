#!/usr/bin/env python3
"""Run the frozen Revision 3 aggregator with a corrected per-epoch checkpoint audit."""

from __future__ import annotations

import re
from pathlib import Path

import torch

from agrimoe.data.stage4_cache import sha256_file
from scripts import aggregate_stage2b_revision3_formal as frozen_aggregator

EPOCH_CHECKPOINT = re.compile(r"checkpoint_epoch_(\d{3})\.pt$")


def corrected_validate_checkpoint(path: Path) -> str:
    """Require each epoch artifact to report its own epoch, while final reports five."""

    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"formal checkpoint is missing: {path}")
    match = EPOCH_CHECKPOINT.search(path.name)
    expected_next_epoch = int(match.group(1)) if match else 5
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if int(payload.get("next_epoch", -1)) != expected_next_epoch:
        raise ValueError(
            f"formal checkpoint epoch mismatch: {path}; "
            f"expected={expected_next_epoch}, actual={payload.get('next_epoch')}"
        )
    state = payload.get("trainable_model")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"formal checkpoint has no trainable state: {path}")
    for name, value in state.items():
        if (
            torch.is_tensor(value)
            and value.is_floating_point()
            and not torch.isfinite(value).all()
        ):
            raise ValueError(f"non-finite checkpoint tensor: {path}:{name}")
    return sha256_file(path)


def main() -> None:
    # Patch only the faulty audit function; all gates and report logic remain frozen V1 code.
    frozen_aggregator.validate_checkpoint = corrected_validate_checkpoint
    frozen_aggregator.main()


if __name__ == "__main__":
    main()
