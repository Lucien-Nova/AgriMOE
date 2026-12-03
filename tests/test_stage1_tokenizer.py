from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from agrimoe.data import MultimodalCollator, UnifiedAgriSample
from agrimoe.models.encoders import WavelengthAwareBandTokenizer
from agrimoe.models.fusion import DOFAStage1VisualTokenizer, Stage1VisualTokenizer


class DummyEncoder(nn.Module):
    def __init__(self, feature_dim: int, token_count: int) -> None:
        super().__init__()
        self.projection = nn.Linear(1, feature_dim)
        self.token_count = token_count

    def forward(
        self,
        images: torch.Tensor,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del band_padding_mask
        pooled_input = images.mean(dim=(1, 2, 3), keepdim=True).reshape(len(images), 1)
        token = self.projection(pooled_input)
        tokens = token[:, None].expand(-1, self.token_count, -1)
        return {
            "tokens": tokens,
            "token_mask": torch.ones(
                len(images), self.token_count, dtype=torch.bool, device=images.device
            ),
        }


def build_tokenizer(freeze: bool = True) -> Stage1VisualTokenizer:
    return Stage1VisualTokenizer(
        DummyEncoder(8, 2),
        DummyEncoder(8, 3),
        DummyEncoder(8, 4),
        feature_dim=8,
        freeze=freeze,
    )


def test_stage1_tokenizer_preserves_missing_modalities_and_ids() -> None:
    batch = MultimodalCollator(variable_bands="pad")(
        [
            UnifiedAgriSample(
                sample_id="rgb-msi",
                rgb=torch.rand(3, 8, 8),
                msi=torch.rand(5, 8, 8),
            ),
            UnifiedAgriSample(sample_id="hsi", hsi=torch.rand(7, 4, 4)),
        ]
    )
    tokenizer = build_tokenizer()
    output = tokenizer(batch)

    assert output.tokens.shape == (2, 5, 8)
    assert output.mask.tolist() == [
        [True, True, True, True, True],
        [True, True, True, True, False],
    ]
    assert output.modality_ids.tolist() == [[0, 0, 1, 1, 1], [2, 2, 2, 2, -1]]
    assert not any(parameter.requires_grad for parameter in tokenizer.parameters())


def test_stage1_tokenizer_loads_only_encoder_prefixes(tmp_path: Path) -> None:
    source = build_tokenizer(freeze=False)
    state = {}
    for modality, encoder in source.encoders.items():
        for name, value in encoder.state_dict().items():
            state[f"{modality}_encoder.{name}"] = value.clone()
    state["rgb_decoder.unused"] = torch.tensor(1.0)
    checkpoint = tmp_path / "stage1.pt"
    torch.save({"model": state}, checkpoint)

    target = build_tokenizer(freeze=False)
    target.load_stage1_checkpoint(checkpoint)
    for modality in ("rgb", "msi", "hsi"):
        assert torch.equal(
            target.encoders[modality].projection.weight,
            source.encoders[modality].projection.weight,
        )


class DummyDOFA(nn.Module):
    feature_dim = 8

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(1, self.feature_dim)

    def forward(self, images, wavelengths, band_padding_mask):
        del wavelengths, band_padding_mask
        pooled_pixels = images.mean(dim=(1, 2, 3), keepdim=True).reshape(len(images), 1, 1)
        tokens = self.projection(pooled_pixels).expand(-1, 4, -1)
        return {
            "tokens": tokens,
            "pooled": tokens.mean(dim=1),
            "token_mask": torch.ones(len(images), 4, dtype=torch.bool),
        }


def test_dofa_stage1_tokenizer_exports_spatial_and_band_metadata() -> None:
    samples = [
        UnifiedAgriSample(
            sample_id="paired",
            rgb=torch.rand(3, 8, 8),
            msi=torch.rand(4, 8, 8),
            wavelengths={"msi": torch.tensor([490.0, 560.0, 665.0, 842.0])},
        ),
        UnifiedAgriSample(
            sample_id="hsi",
            hsi=torch.rand(5, 8, 8),
            wavelengths={"hsi": torch.linspace(450.0, 850.0, 5)},
        ),
    ]
    batch = MultimodalCollator(variable_bands="pad")(samples)
    tokenizer = DOFAStage1VisualTokenizer(
        DummyDOFA(),
        WavelengthAwareBandTokenizer(output_dim=6, wavelength_frequencies=4),
        nn.Linear(8, 6),
        feature_dim=6,
        freeze=False,
    )
    output = tokenizer(batch)
    assert output.tokens.shape == (2, 12, 6)
    assert output.mask.sum(dim=1).tolist() == [12, 9]
    assert output.token_type_ids is not None
    assert output.token_type_ids[0, :12].tolist().count(1) == 4
    assert output.token_type_ids[1, :9].tolist().count(1) == 5
    assert output.wavelength_mask is not None
    assert output.wavelength_mask.sum(dim=1).tolist() == [4, 5]
    assert output.wavelengths is not None
    torch.testing.assert_close(
        output.wavelengths[0][output.wavelength_mask[0]],
        torch.tensor([0.49, 0.56, 0.665, 0.842]),
    )


def test_frozen_dofa_stage1_tokenizer_stays_in_evaluation_mode() -> None:
    tokenizer = DOFAStage1VisualTokenizer(
        DummyDOFA(),
        WavelengthAwareBandTokenizer(output_dim=6, wavelength_frequencies=4),
        nn.Linear(8, 6),
        feature_dim=6,
        freeze=True,
    )

    # Stage 2 trainer may call train() on the parent model. Frozen visual modules must not
    # reactivate dropout or normalization updates, and eval() must not recurse.
    tokenizer.train()
    assert not tokenizer.training
    assert all(not module.training for module in tokenizer.modules())
    tokenizer.eval()
    assert not tokenizer.training


def test_dofa_rgb_metadata_fills_multiple_missing_rows() -> None:
    rgb = torch.zeros(3, 8, 8)
    explicit = torch.tensor([0.70, 0.60, 0.50])
    batch = MultimodalCollator(variable_bands="pad")(
        [
            UnifiedAgriSample(sample_id="missing_a", rgb=rgb),
            UnifiedAgriSample(sample_id="explicit", rgb=rgb, wavelengths={"rgb": explicit}),
            UnifiedAgriSample(sample_id="missing_b", rgb=rgb),
        ]
    )
    tokenizer = DOFAStage1VisualTokenizer(
        DummyDOFA(),
        WavelengthAwareBandTokenizer(output_dim=6, wavelength_frequencies=4),
        nn.Linear(8, 6),
        feature_dim=6,
        freeze=False,
    )
    wavelengths, padding = tokenizer._metadata(
        batch, "rgb", torch.ones(3, dtype=torch.bool), 3, rgb.device
    )
    defaults = torch.tensor(tokenizer.RGB_WAVELENGTHS_UM)
    torch.testing.assert_close(wavelengths, torch.stack([defaults, explicit, defaults]))
    assert not padding.any()
