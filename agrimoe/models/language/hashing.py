"""Dependency-free text feature hashing used only for Stage 2 interface smoke tests."""

from __future__ import annotations

import hashlib
import re

import torch
import torch.nn.functional as functional


class HashedTextEncoder:
    """Map text deterministically to fixed features; not a replacement for a pretrained LM."""

    def __init__(self, output_dim: int = 256) -> None:
        if output_dim <= 0:
            raise ValueError("output_dim must be positive")
        self.output_dim = output_dim

    def __call__(self, text: str) -> torch.Tensor:
        if not text.strip():
            raise ValueError("text must be non-empty")
        vector = torch.zeros(self.output_dim, dtype=torch.float32)
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:8], "little") % self.output_dim
            sign = 1.0 if digest[8] % 2 == 0 else -1.0
            vector[index] += sign
        return functional.normalize(vector, dim=0)
