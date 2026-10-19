"""Track A adapters for frozen public MAE, SatMAE, SpectralGPT, and HyperSIGMA encoders."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from .track_a import TrackAEncoderAdapter

SENTINEL2_12_WAVELENGTHS_NM = (
    443.0,
    490.0,
    560.0,
    665.0,
    705.0,
    740.0,
    783.0,
    842.0,
    865.0,
    945.0,
    1610.0,
    2190.0,
)
SATMAE_10_WAVELENGTHS_NM = (
    490.0,
    560.0,
    665.0,
    705.0,
    740.0,
    783.0,
    842.0,
    865.0,
    1610.0,
    2190.0,
)
SENTINEL2_12_MEAN_DN = (
    1370.19151926,
    1184.3824625,
    1120.77120066,
    1136.26026392,
    1263.73947144,
    1645.40315151,
    1846.87040806,
    1762.59530783,
    1972.62420416,
    582.72633433,
    1732.16362238,
    1247.91870117,
)
SENTINEL2_12_STD_DN = (
    633.15169573,
    650.2842772,
    712.12507725,
    965.23119807,
    948.9819932,
    1108.06650639,
    1258.36394548,
    1233.1492281,
    1364.38688993,
    472.37967789,
    1310.36996126,
    1087.6020813,
)
_SATMAE_SOURCE_INDICES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 11)


@dataclass(frozen=True)
class ExternalEncoderLoadReport:
    """Strict checkpoint compatibility report retained by every external adapter."""

    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    allowed_missing_keys: tuple[str, ...] = ()
    allowed_unexpected_keys: tuple[str, ...] = ()


def _matches_module_prefix(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes)


@contextmanager
def _isolated_source_import(
    source_root: Path,
    *,
    module_prefixes: tuple[str, ...] = ("util",),
    injected_modules: dict[str, ModuleType] | None = None,
) -> Iterator[None]:
    """Temporarily isolate legacy absolute imports used by unrelated public repositories."""

    injected_modules = injected_modules or {}
    isolated_prefixes = tuple(dict.fromkeys((*module_prefixes, *injected_modules)))
    saved_modules = {
        name: module
        for name, module in tuple(sys.modules.items())
        if _matches_module_prefix(name, isolated_prefixes)
    }
    for name in saved_modules:
        sys.modules.pop(name, None)
    sys.modules.update(injected_modules)
    sys.path.insert(0, str(source_root))
    try:
        yield
    finally:
        try:
            sys.path.remove(str(source_root))
        except ValueError:
            pass
        for name in tuple(sys.modules):
            if _matches_module_prefix(name, isolated_prefixes):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


@contextmanager
def _legacy_numpy_float() -> Iterator[None]:
    """Restore the removed NumPy alias only while legacy positional embeddings initialize."""

    sentinel = object()
    previous: object = getattr(np, "float", sentinel)
    np.float = float  # type: ignore[attr-defined]
    try:
        yield
    finally:
        if previous is sentinel:
            delattr(np, "float")
        else:
            np.float = previous  # type: ignore[attr-defined]


def _load_source_module(name: str, path: Path) -> ModuleType:
    if not path.is_file():
        raise FileNotFoundError(f"third-party source file was not found: {path}")
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise ImportError(f"cannot create an import specification for {path}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _replace_legacy_timm_block(module: ModuleType) -> None:
    """Drop the retired qk_scale keyword while preserving timm 0.6.13 Block semantics."""

    original_block = module.Block

    def compatible_block(*args: Any, **kwargs: Any) -> nn.Module:
        kwargs.pop("qk_scale", None)
        return original_block(*args, **kwargs)

    module.Block = compatible_block


def _extract_checkpoint_state(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must be a dictionary")
    for key in ("model", "state_dict"):
        nested = checkpoint.get(key)
        if isinstance(nested, dict):
            checkpoint = nested
            break
    state = {
        name.removeprefix("module."): value
        for name, value in checkpoint.items()
        if isinstance(name, str) and isinstance(value, torch.Tensor)
    }
    if not state:
        raise ValueError("checkpoint contains no tensor state")
    return state


def _load_torch_state(path: Path) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint was not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return _extract_checkpoint_state(checkpoint)


def _strict_load(
    model: nn.Module,
    state: dict[str, torch.Tensor],
    *,
    allowed_missing_prefixes: tuple[str, ...] = (),
    allowed_unexpected: tuple[str, ...] = (),
) -> ExternalEncoderLoadReport:
    incompatible = model.load_state_dict(state, strict=False)
    allowed_missing = tuple(
        key
        for key in incompatible.missing_keys
        if key.startswith(allowed_missing_prefixes)
    )
    rejected_missing = tuple(
        key for key in incompatible.missing_keys if key not in allowed_missing
    )
    allowed_extra = tuple(
        key for key in incompatible.unexpected_keys if key in allowed_unexpected
    )
    rejected_extra = tuple(
        key for key in incompatible.unexpected_keys if key not in allowed_extra
    )
    if rejected_missing or rejected_extra:
        raise RuntimeError(
            "external encoder checkpoint is incompatible: "
            f"missing={rejected_missing}, unexpected={rejected_extra}"
        )
    return ExternalEncoderLoadReport(
        missing_keys=tuple(incompatible.missing_keys),
        unexpected_keys=tuple(incompatible.unexpected_keys),
        allowed_missing_keys=allowed_missing,
        allowed_unexpected_keys=allowed_extra,
    )


def _drop_pretraining_decoder(model: nn.Module) -> None:
    """Release native decoder parameters after strict loading; Track A uses a common decoder."""

    decoder_names = (
        "mask_token",
        "decoder_embed",
        "decoder_pos_embed",
        "decoder_pos_embed_spatial",
        "decoder_pos_embed_temporal",
        "decoder_blocks",
        "decoder_norm",
        "decoder_pred",
    )
    for name in decoder_names:
        if hasattr(model, name):
            delattr(model, name)


def _freeze(module: nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def _validate_images(images: torch.Tensor) -> None:
    if images.ndim != 4 or not images.is_floating_point():
        raise ValueError("images must be floating point with shape [B, C, H, W]")
    if not torch.isfinite(images).all():
        raise ValueError("images contain non-finite values")


def _valid_token_mask(tokens: torch.Tensor) -> torch.Tensor:
    return torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)


def _imagenet_normalize(images: torch.Tensor) -> torch.Tensor:
    mean = images.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
    standard_deviation = images.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
    return (images - mean) / standard_deviation


def _sentinel_reflectance_to_unit(
    images: torch.Tensor,
    mean_dn: tuple[float, ...],
    standard_deviation_dn: tuple[float, ...],
) -> torch.Tensor:
    """Reproduce SatMAE/SpectralGPT SentinelNormalize for [0, 1] reflectance inputs."""

    if images.shape[1] != len(mean_dn) or len(mean_dn) != len(standard_deviation_dn):
        raise ValueError("Sentinel normalization statistics do not match input channels")
    mean = images.new_tensor(mean_dn)[None, :, None, None]
    standard_deviation = images.new_tensor(standard_deviation_dn)[None, :, None, None]
    digital_numbers = images * 10000.0
    normalized = (digital_numbers - (mean - 2.0 * standard_deviation)) / (
        4.0 * standard_deviation
    )
    return normalized.clamp(0.0, 1.0)


def _normalize_wavelengths_nm(wavelengths: torch.Tensor) -> torch.Tensor:
    if not wavelengths.is_floating_point():
        raise TypeError("wavelengths must use a floating dtype")
    if not torch.isfinite(wavelengths).all() or (wavelengths <= 0).any():
        raise ValueError("wavelengths must be finite and positive")
    return torch.where(wavelengths < 20.0, wavelengths * 1000.0, wavelengths)


def _select_wavelength_channels(
    images: torch.Tensor,
    wavelengths: torch.Tensor,
    band_padding_mask: torch.Tensor | None,
    targets_nm: tuple[float, ...],
    *,
    tolerance_nm: float = 40.0,
) -> torch.Tensor:
    """Select an ordered physical-band subset without copying or learned adaptation."""

    if wavelengths.shape != images.shape[:2]:
        raise ValueError("wavelengths must match the image batch and channel dimensions")
    if band_padding_mask is None:
        band_padding_mask = torch.zeros_like(wavelengths, dtype=torch.bool)
    if band_padding_mask.shape != wavelengths.shape or band_padding_mask.dtype != torch.bool:
        raise ValueError("band_padding_mask must be bool and match wavelengths")
    selected_samples = []
    targets = wavelengths.new_tensor(targets_nm)
    for sample_index in range(images.shape[0]):
        valid = ~band_padding_mask[sample_index]
        valid_wavelengths = _normalize_wavelengths_nm(wavelengths[sample_index, valid])
        if valid_wavelengths.numel() < targets.numel():
            raise ValueError("input contains fewer valid bands than the native encoder protocol")
        distances = (valid_wavelengths[:, None] - targets[None]).abs()
        indices = distances.argmin(dim=0)
        target_indices = torch.arange(targets.numel(), device=indices.device)
        maximum_distance = distances[indices, target_indices].max()
        if indices.unique().numel() != indices.numel() or maximum_distance > tolerance_nm:
            raise ValueError(
                "input wavelengths cannot be matched uniquely to the native band order"
            )
        selected_samples.append(images[sample_index, valid][indices])
    return torch.stack(selected_samples)


def _rgb_to_satmae_channels(images: torch.Tensor) -> torch.Tensor:
    """Place RGB in SatMAE B04/B03/B02 slots and mark unavailable bands with zeros."""

    if images.shape[1] != 3:
        raise ValueError("SatMAE RGB common-input mode requires exactly three channels")
    converted = images.new_zeros((images.shape[0], 10, *images.shape[-2:]))
    converted[:, 0] = images[:, 2]
    converted[:, 1] = images[:, 1]
    converted[:, 2] = images[:, 0]
    return converted


def _spectral_resample(
    images: torch.Tensor,
    output_bands: int,
    wavelengths: torch.Tensor | None,
    band_padding_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Linearly resample each spectrum to a fixed band count with no trainable parameters."""

    samples = []
    for sample_index in range(images.shape[0]):
        if band_padding_mask is None:
            valid = torch.ones(images.shape[1], dtype=torch.bool, device=images.device)
        else:
            if band_padding_mask.shape != images.shape[:2] or band_padding_mask.dtype != torch.bool:
                raise ValueError("band_padding_mask must be bool and match images")
            valid = ~band_padding_mask[sample_index]
        spectrum = images[sample_index, valid]
        if spectrum.shape[0] == 0:
            raise ValueError("every sample must contain at least one valid HSI band")
        if wavelengths is not None:
            if wavelengths.shape != images.shape[:2]:
                raise ValueError("wavelengths must match images")
            sample_wavelengths = _normalize_wavelengths_nm(wavelengths[sample_index, valid])
            order = sample_wavelengths.argsort()
            sample_wavelengths = sample_wavelengths[order]
            spectrum = spectrum[order]
            if sample_wavelengths.unique().numel() != sample_wavelengths.numel():
                raise ValueError("HSI wavelengths must be unique")
            target_wavelengths = torch.linspace(
                sample_wavelengths[0],
                sample_wavelengths[-1],
                output_bands,
                device=images.device,
                dtype=sample_wavelengths.dtype,
            )
            right = torch.searchsorted(sample_wavelengths, target_wavelengths).clamp(
                1, sample_wavelengths.numel() - 1
            )
            left = right - 1
            denominator = (sample_wavelengths[right] - sample_wavelengths[left]).clamp_min(1e-8)
            weight = ((target_wavelengths - sample_wavelengths[left]) / denominator).to(
                images.dtype
            )
            spectrum = (
                spectrum[left] * (1.0 - weight[:, None, None])
                + spectrum[right] * weight[:, None, None]
            )
        else:
            flattened = spectrum.permute(1, 2, 0).reshape(-1, 1, spectrum.shape[0])
            spectrum = functional.interpolate(
                flattened,
                size=output_bands,
                mode="linear",
                align_corners=True,
            ).reshape(*spectrum.shape[-2:], output_bands).permute(2, 0, 1)
        samples.append(spectrum)
    return torch.stack(samples)


class MAETrackAEncoderAdapter(TrackAEncoderAdapter):
    """Frozen official ImageNet MAE ViT-B/16 encoder for RGB Track A comparisons."""

    model_id = "V0_mae_vit_base_patch16"
    feature_dim = 768
    supported_modalities = frozenset({"rgb"})

    def __init__(self, checkpoint_path: str | Path, *, source_root: str | Path) -> None:
        super().__init__()
        root = Path(source_root).expanduser().resolve()
        with _isolated_source_import(root), _legacy_numpy_float():
            module = _load_source_module("agrimoe_track_a_mae", root / "models_mae.py")
            _replace_legacy_timm_block(module)
            self.encoder = module.mae_vit_base_patch16_dec512d8b(img_size=224)
        state = _load_torch_state(Path(checkpoint_path).expanduser().resolve())
        self.load_report = _strict_load(
            self.encoder,
            state,
            allowed_missing_prefixes=("mask_token", "decoder_"),
        )
        _drop_pretraining_decoder(self.encoder)
        _freeze(self.encoder)
        self.assert_frozen()

    def forward(
        self,
        images: torch.Tensor,
        *,
        modality: str,
        wavelengths: torch.Tensor | None = None,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | tuple[int, int]]:
        del wavelengths, band_padding_mask
        _validate_images(images)
        if modality != "rgb" or images.shape[1] != 3:
            raise ValueError(f"{self.model_id} supports only three-channel RGB")
        images = functional.interpolate(
            images,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        tokens = self.encoder.patch_embed(_imagenet_normalize(images))
        tokens = tokens + self.encoder.pos_embed[:, 1:]
        cls_token = self.encoder.cls_token + self.encoder.pos_embed[:, :1]
        tokens = torch.cat((cls_token.expand(tokens.shape[0], -1, -1), tokens), dim=1)
        for block in self.encoder.blocks:
            tokens = block(tokens)
        tokens = self.encoder.norm(tokens)
        spatial_tokens = tokens[:, 1:]
        return {
            "tokens": spatial_tokens,
            "pooled": tokens[:, 0],
            "token_mask": _valid_token_mask(spatial_tokens),
            "spatial_shape": (14, 14),
        }


class SatMAETrackAEncoderAdapter(TrackAEncoderAdapter):
    """Frozen grouped-channel SatMAE ViT-B encoder with audited Sentinel-2 ordering."""

    model_id = "V3_satmae_vit_base_multispec"
    feature_dim = 768
    supported_modalities = frozenset({"rgb", "msi"})
    channel_groups = ((0, 1, 2, 6), (3, 4, 5, 7), (8, 9))

    def __init__(self, checkpoint_root: str | Path, *, source_root: str | Path) -> None:
        super().__init__()
        root = Path(source_root).expanduser().resolve()
        checkpoint_root = Path(checkpoint_root).expanduser().resolve()
        config = json.loads((checkpoint_root / "config.json").read_text())
        expected = {
            "img_size": 96,
            "patch_size": 8,
            "embed_dim": 768,
            "depth": 12,
            "channel_groups": [list(group) for group in self.channel_groups],
        }
        mismatches = {
            key: (config.get(key), value)
            for key, value in expected.items()
            if config.get(key) != value
        }
        if mismatches:
            raise RuntimeError(f"SatMAE model config changed: {mismatches}")
        with _isolated_source_import(root), _legacy_numpy_float():
            module = _load_source_module(
                "agrimoe_track_a_satmae",
                root / "models_mae_group_channels.py",
            )
            _replace_legacy_timm_block(module)
            self.encoder = module.mae_vit_base_patch16_dec512d8b(
                img_size=96,
                patch_size=8,
                in_chans=10,
                channel_groups=self.channel_groups,
            )
        try:
            from safetensors.torch import load_file
        except ImportError as error:
            raise ImportError(
                "safetensors is required to load the official SatMAE checkpoint"
            ) from error
        state = load_file(str(checkpoint_root / "model.safetensors"), device="cpu")
        self.load_report = _strict_load(self.encoder, state)
        _drop_pretraining_decoder(self.encoder)
        _freeze(self.encoder)
        self.assert_frozen()

    def _native_channels(
        self,
        images: torch.Tensor,
        modality: str,
        wavelengths: torch.Tensor | None,
        band_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if modality == "rgb":
            return _rgb_to_satmae_channels(images)
        if modality != "msi":
            raise ValueError(f"{self.model_id} does not support {modality}")
        if wavelengths is None:
            if images.shape[1] != 10:
                raise ValueError(
                    "SatMAE MSI requires wavelengths unless input already uses its 10-band order"
                )
            return images
        return _select_wavelength_channels(
            images,
            wavelengths,
            band_padding_mask,
            SATMAE_10_WAVELENGTHS_NM,
        )

    def forward(
        self,
        images: torch.Tensor,
        *,
        modality: str,
        wavelengths: torch.Tensor | None = None,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | tuple[int, int]]:
        _validate_images(images)
        images = self._native_channels(images, modality, wavelengths, band_padding_mask)
        images = functional.interpolate(images, size=(96, 96), mode="bilinear", align_corners=False)
        mean = tuple(SENTINEL2_12_MEAN_DN[index] for index in _SATMAE_SOURCE_INDICES)
        standard_deviation = tuple(SENTINEL2_12_STD_DN[index] for index in _SATMAE_SOURCE_INDICES)
        images = _sentinel_reflectance_to_unit(images, mean, standard_deviation)

        group_tokens = []
        for group_index, group in enumerate(self.channel_groups):
            group_tokens.append(self.encoder.patch_embed[group_index](images[:, group]))
        tokens = torch.stack(group_tokens, dim=1)
        channel_embedding = self.encoder.channel_embed.unsqueeze(2).expand(-1, -1, 144, -1)
        position_embedding = self.encoder.pos_embed[:, 1:].unsqueeze(1).expand(-1, 3, -1, -1)
        tokens = tokens + torch.cat((position_embedding, channel_embedding), dim=-1)
        tokens = tokens.reshape(tokens.shape[0], 3 * 144, self.feature_dim)
        cls_token = self.encoder.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat((cls_token, tokens), dim=1)
        for block in self.encoder.blocks:
            tokens = block(tokens)
        tokens = self.encoder.norm(tokens)
        spatial_tokens = tokens[:, 1:].reshape(
            tokens.shape[0], 3, 144, self.feature_dim
        ).mean(dim=1)
        return {
            "tokens": spatial_tokens,
            "pooled": tokens[:, 0],
            "token_mask": _valid_token_mask(spatial_tokens),
            "spatial_shape": (12, 12),
        }


class SpectralGPTTrackAEncoderAdapter(TrackAEncoderAdapter):
    """Frozen SpectralGPT+ encoder using its native 12-band BigEarthNet input protocol."""

    model_id = "V4_spectralgpt_plus"
    feature_dim = 768
    supported_modalities = frozenset({"msi"})

    def __init__(self, checkpoint_path: str | Path, *, source_root: str | Path) -> None:
        super().__init__()
        root = Path(source_root).expanduser().resolve()
        logging_stub = ModuleType("util.logging")
        logging_stub.master_print = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        with _isolated_source_import(
            root,
            injected_modules={"util.logging": logging_stub},
        ), _legacy_numpy_float():
            module = _load_source_module(
                "agrimoe_track_a_spectralgpt",
                root / "models_mae_spectral.py",
            )
            self.encoder = module.mae_vit_base_patch8_128()
        state = _load_torch_state(Path(checkpoint_path).expanduser().resolve())
        self.load_report = _strict_load(self.encoder, state)
        _drop_pretraining_decoder(self.encoder)
        _freeze(self.encoder)
        self.assert_frozen()

    def forward(
        self,
        images: torch.Tensor,
        *,
        modality: str,
        wavelengths: torch.Tensor | None = None,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | tuple[int, int]]:
        _validate_images(images)
        if modality != "msi":
            raise ValueError(f"{self.model_id} supports only MSI")
        if wavelengths is not None:
            images = _select_wavelength_channels(
                images,
                wavelengths,
                band_padding_mask,
                SENTINEL2_12_WAVELENGTHS_NM,
            )
        elif images.shape[1] != 12:
            raise ValueError("SpectralGPT+ requires its native 12-band Sentinel-2 order")
        images = functional.interpolate(
            images,
            size=(128, 128),
            mode="bilinear",
            align_corners=False,
        )
        images = _sentinel_reflectance_to_unit(
            images,
            SENTINEL2_12_MEAN_DN,
            SENTINEL2_12_STD_DN,
        )
        tokens = self.encoder.patch_embed(images.unsqueeze(1))
        batch_size, spectral_groups, spatial_count, feature_dim = tokens.shape
        tokens = tokens.reshape(batch_size, spectral_groups * spatial_count, feature_dim)
        position_embedding = self.encoder.pos_embed_spatial.repeat(1, spectral_groups, 1)
        position_embedding = position_embedding + torch.repeat_interleave(
            self.encoder.pos_embed_temporal,
            spatial_count,
            dim=1,
        )
        tokens = tokens + position_embedding
        for block in self.encoder.blocks:
            tokens = block(tokens)
        tokens = self.encoder.norm(tokens)
        spatial_tokens = tokens.reshape(
            batch_size,
            spectral_groups,
            spatial_count,
            feature_dim,
        ).mean(dim=1)
        return {
            "tokens": spatial_tokens,
            "pooled": spatial_tokens.mean(dim=1),
            "token_mask": _valid_token_mask(spatial_tokens),
            "spatial_shape": (16, 16),
        }


class HyperSIGMATrackAEncoderAdapter(TrackAEncoderAdapter):
    """Frozen HyperSIGMA-Base spatial/spectral encoders for HSI common-decoder probes.

    The public pretraining release contains separate Spatial-MAE and Spectral-MAE checkpoints but
    no pretrained fusion head. The adapter therefore concatenates each spatial token with the
    parameter-free global mean of native spectral tokens. The common decoder's single input
    projection is the only learned dimensional adapter.
    """

    model_id = "V5_hypersigma_base"
    feature_dim = 1536
    supported_modalities = frozenset({"hsi"})

    def __init__(
        self,
        spatial_checkpoint_path: str | Path,
        spectral_checkpoint_path: str | Path,
        *,
        source_root: str | Path,
    ) -> None:
        super().__init__()
        root = Path(source_root).expanduser().resolve() / "Pretrain"
        mmengine = ModuleType("mmengine")
        mmengine_dist = ModuleType("mmengine.dist")
        mmengine_dist.get_dist_info = lambda: (0, 1)  # type: ignore[attr-defined]
        mmengine.dist = mmengine_dist  # type: ignore[attr-defined]
        injected = {"mmengine": mmengine, "mmengine.dist": mmengine_dist}
        arguments = SimpleNamespace(image_size=64, use_ckpt="False", num_tokens=100)
        with _isolated_source_import(root, injected_modules=injected), _legacy_numpy_float():
            spatial_module = _load_source_module(
                "agrimoe_track_a_hypersigma_spatial",
                root / "models_mae_Spat.py",
            )
            self.spatial_encoder = spatial_module.spat_mae_b(arguments, inchannels=100)
        with _isolated_source_import(root, injected_modules=injected), _legacy_numpy_float():
            spectral_module = _load_source_module(
                "agrimoe_track_a_hypersigma_spectral",
                root / "models_mae_Spec.py",
            )
            self.spectral_encoder = spectral_module.spec_mae_b(arguments, inchannels=100)

        spatial_state = _load_torch_state(Path(spatial_checkpoint_path).expanduser().resolve())
        self.spatial_load_report = _strict_load(
            self.spatial_encoder,
            spatial_state,
            allowed_unexpected=("fpn1.0.weight", "fpn1.0.bias"),
        )
        spectral_state = _load_torch_state(Path(spectral_checkpoint_path).expanduser().resolve())
        self.spectral_load_report = _strict_load(self.spectral_encoder, spectral_state)
        _drop_pretraining_decoder(self.spatial_encoder)
        _drop_pretraining_decoder(self.spectral_encoder)
        _freeze(self.spatial_encoder)
        _freeze(self.spectral_encoder)
        self.assert_frozen()

    def forward(
        self,
        images: torch.Tensor,
        *,
        modality: str,
        wavelengths: torch.Tensor | None = None,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | tuple[int, int]]:
        _validate_images(images)
        if modality != "hsi":
            raise ValueError(f"{self.model_id} supports only HSI")
        images = functional.interpolate(images, size=(64, 64), mode="bilinear", align_corners=False)
        native_spatial_input = _spectral_resample(
            images,
            100,
            wavelengths,
            band_padding_mask,
        )
        spatial_tokens, spatial_shape = self.spatial_encoder.patch_embed(native_spatial_input)
        for block in self.spatial_encoder.blocks:
            spatial_tokens = block(spatial_tokens, *spatial_shape)
        spatial_tokens = self.spatial_encoder.norm(spatial_tokens)

        # Spectral-MAE pools arbitrary input spectra into its native 100 spectral tokens.
        spectral_tokens = images.flatten(2).transpose(1, 2)
        spectral_tokens = self.spectral_encoder.spec_embed(spectral_tokens).transpose(1, 2)
        spectral_tokens = self.spectral_encoder.spat_map(spectral_tokens)
        for block in self.spectral_encoder.blocks:
            spectral_tokens = block(spectral_tokens, 64, 64)
        spectral_tokens = self.spectral_encoder.norm(spectral_tokens)
        spectral_summary = spectral_tokens.mean(dim=1)
        fused_tokens = torch.cat(
            (spatial_tokens, spectral_summary[:, None].expand(-1, spatial_tokens.shape[1], -1)),
            dim=-1,
        )
        return {
            "tokens": fused_tokens,
            "pooled": fused_tokens.mean(dim=1),
            "token_mask": _valid_token_mask(fused_tokens),
            "spatial_shape": tuple(spatial_shape),
        }
