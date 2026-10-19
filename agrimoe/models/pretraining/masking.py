"""Mask generators for spatial, spectral, and modality pretraining."""

from __future__ import annotations

import torch


def _validate_ratio(mask_ratio: float) -> None:
    if not 0.0 <= mask_ratio <= 1.0:
        raise ValueError(f"mask_ratio must be in [0, 1], got {mask_ratio}")


def _random_exact_mask(
    batch_size: int,
    item_count: int,
    mask_ratio: float,
    *,
    generator: torch.Generator | None,
    device: torch.device | str | None,
) -> torch.Tensor:
    _validate_ratio(mask_ratio)
    if batch_size <= 0 or item_count <= 0:
        raise ValueError("batch_size and item_count must be positive")
    mask_count = round(item_count * mask_ratio)
    mask = torch.zeros((batch_size, item_count), dtype=torch.bool, device=device)
    if mask_count == 0:
        return mask
    if mask_count == item_count:
        return ~mask
    for batch_index in range(batch_size):
        indices = torch.randperm(item_count, generator=generator)[:mask_count].to(mask.device)
        mask[batch_index, indices] = True
    return mask


class SpatialPatchMaskGenerator:
    """Generate exact-count random masks over a two-dimensional patch grid."""

    def __init__(self, mask_ratio: float) -> None:
        _validate_ratio(mask_ratio)
        self.mask_ratio = mask_ratio

    def __call__(
        self,
        batch_size: int,
        grid_size: tuple[int, int],
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        grid_height, grid_width = grid_size
        if grid_height <= 0 or grid_width <= 0:
            raise ValueError(f"grid_size must be positive, got {grid_size}")
        return _random_exact_mask(
            batch_size,
            grid_height * grid_width,
            self.mask_ratio,
            generator=generator,
            device=device,
        )


class RandomBandMaskGenerator:
    """Generate exact-count independent band masks."""

    def __init__(self, mask_ratio: float) -> None:
        _validate_ratio(mask_ratio)
        self.mask_ratio = mask_ratio

    def __call__(
        self,
        batch_size: int,
        num_bands: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        return _random_exact_mask(
            batch_size,
            num_bands,
            self.mask_ratio,
            generator=generator,
            device=device,
        )


class SpectralSpanMaskGenerator:
    """Mask contiguous spectral spans until the target band count is reached."""

    def __init__(self, mask_ratio: float, span_length: int) -> None:
        _validate_ratio(mask_ratio)
        if span_length <= 0:
            raise ValueError(f"span_length must be positive, got {span_length}")
        self.mask_ratio = mask_ratio
        self.span_length = span_length

    def __call__(
        self,
        batch_size: int,
        num_bands: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        if batch_size <= 0 or num_bands <= 0:
            raise ValueError("batch_size and num_bands must be positive")
        target_count = round(num_bands * self.mask_ratio)
        mask = torch.zeros((batch_size, num_bands), dtype=torch.bool)
        if target_count == 0:
            return mask.to(device=device)
        if target_count == num_bands:
            return torch.ones_like(mask, device=device)

        for batch_index in range(batch_size):
            remaining = target_count
            attempts = 0
            while remaining > 0 and attempts < num_bands * 4:
                start = int(torch.randint(num_bands, (1,), generator=generator).item())
                end = min(start + min(self.span_length, remaining), num_bands)
                before = int(mask[batch_index, start:end].sum().item())
                mask[batch_index, start:end] = True
                remaining -= (end - start) - before
                attempts += 1
            if remaining > 0:
                available = (~mask[batch_index]).nonzero(as_tuple=False).flatten()
                mask[batch_index, available[:remaining]] = True
        return mask.to(device=device)


class ModalityDropoutMask:
    """Select present modalities for dropout while retaining at least one per sample."""

    def __init__(self, dropout_probability: float) -> None:
        _validate_ratio(dropout_probability)
        self.dropout_probability = dropout_probability

    def __call__(
        self,
        modality_mask: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if modality_mask.ndim != 2 or modality_mask.dtype != torch.bool:
            raise ValueError("modality_mask must be a bool tensor with shape [B, M]")
        if not modality_mask.any(dim=1).all():
            raise ValueError("every sample must contain at least one present modality")
        random_values = torch.rand(
            modality_mask.shape,
            generator=generator,
            device="cpu",
        ).to(modality_mask.device)
        dropout_mask = (random_values < self.dropout_probability) & modality_mask
        fully_dropped = (dropout_mask == modality_mask).all(dim=1)
        for batch_index in fully_dropped.nonzero(as_tuple=False).flatten().tolist():
            keep_candidates = modality_mask[batch_index].nonzero(as_tuple=False).flatten()
            selected = int(
                torch.randint(len(keep_candidates), (1,), generator=generator).item()
            )
            dropout_mask[batch_index, keep_candidates[selected]] = False
        return dropout_mask


def patch_mask_to_pixel_mask(
    patch_mask: torch.Tensor,
    grid_size: tuple[int, int],
    patch_size: int,
) -> torch.Tensor:
    """Expand flattened patch masks to `[B, H, W]` pixel masks."""

    if patch_mask.ndim != 2 or patch_mask.dtype != torch.bool:
        raise ValueError("patch_mask must be a bool tensor with shape [B, N]")
    grid_height, grid_width = grid_size
    expected_tokens = grid_height * grid_width
    if patch_mask.shape[1] != expected_tokens:
        raise ValueError(
            f"patch mask has {patch_mask.shape[1]} tokens, expected {expected_tokens}"
        )
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    grid_mask = patch_mask.reshape(-1, grid_height, grid_width)
    return grid_mask.repeat_interleave(patch_size, dim=1).repeat_interleave(
        patch_size, dim=2
    )
