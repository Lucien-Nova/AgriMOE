#!/usr/bin/env python3
"""Run a bounded same-node NCCL collective before launching expensive DDP training."""

from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as distributed


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    distributed.init_process_group(backend="nccl", timeout=timedelta(seconds=60))
    value = torch.tensor(float(distributed.get_rank() + 1), device=f"cuda:{local_rank}")
    distributed.all_reduce(value)
    torch.cuda.synchronize()
    expected = distributed.get_world_size() * (distributed.get_world_size() + 1) / 2
    if value.item() != expected:
        raise RuntimeError(f"unexpected all-reduce value: {value.item()} != {expected}")
    if distributed.get_rank() == 0:
        print(f"NCCL_COLLECTIVE_OK world_size={distributed.get_world_size()} value={value.item()}")
    distributed.destroy_process_group()


if __name__ == "__main__":
    main()
