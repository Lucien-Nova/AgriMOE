from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat
from torch import nn
from torch.utils.data import DataLoader, Dataset

from agrimoe.data import (
    EpochSeededSampler,
    ExternalHSISpatialDataset,
    TrackAReconstructionSample,
    collate_track_a_reconstruction,
    deterministic_reconstruction_mask,
)
from agrimoe.models.backbones import TrackAEncoderAdapter
from agrimoe.models.pretraining import TrackACommonDecoderProbe
from agrimoe.trainers import (
    TrackACommonDecoderTrainer,
    TrackACommonDecoderTrainerConfig,
)


class FixtureEncoder(TrackAEncoderAdapter):
    model_id = "fixture-track-a"
    supported_modalities = frozenset({"rgb"})

    def __init__(self, feature_dim: int = 8) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.projection = nn.Conv2d(3, feature_dim, kernel_size=4, stride=4)
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(
        self,
        images: torch.Tensor,
        *,
        modality: str,
        wavelengths: torch.Tensor | None = None,
        band_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | tuple[int, int]]:
        del wavelengths, band_padding_mask
        if modality != "rgb":
            raise ValueError("fixture encoder supports only RGB")
        features = self.projection(images)
        tokens = features.flatten(2).transpose(1, 2)
        return {
            "tokens": tokens,
            "pooled": tokens.mean(dim=1),
            "token_mask": torch.ones(tokens.shape[:2], dtype=torch.bool),
            "spatial_shape": tuple(features.shape[-2:]),
        }


class ReconstructionFixture(Dataset[TrackAReconstructionSample]):
    def __init__(self, size: int, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.samples = [
            TrackAReconstructionSample(
                sample_id=f"fixture-{seed}-{index}",
                image=torch.rand(3, 16, 16, generator=generator),
                wavelengths=None,
            )
            for index in range(size)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> TrackAReconstructionSample:
        return self.samples[index]


def build_probe(feature_dim: int = 8) -> TrackACommonDecoderProbe:
    return TrackACommonDecoderProbe(
        FixtureEncoder(feature_dim),
        {"rgb": 3, "msi": 4, "hsi": 5},
        image_size=16,
        common_grid_size=(2, 2),
        decoder_dim=8,
        decoder_layers=1,
    )


def test_sample_identity_mask_has_exact_count_and_is_order_independent() -> None:
    first = deterministic_reconstruction_mask(
        ("sample-a", "sample-b"),
        split="development",
        mask_seed=17,
    )
    reordered = deterministic_reconstruction_mask(
        ("sample-b", "sample-a"),
        split="development",
        mask_seed=17,
    )

    # Each sample masks exactly 98 of the 196 registered 16x16 patches.
    assert first.shape == (2, 1, 224, 224)
    assert torch.equal(first[0], reordered[1])
    assert torch.equal(first[1], reordered[0])
    assert (first.flatten(1).sum(dim=1) == 98 * 16 * 16).all()


def test_epoch_sampler_recreates_each_registered_permutation() -> None:
    dataset = ReconstructionFixture(9, seed=3)
    first = EpochSeededSampler(dataset, seed=19)
    resumed = EpochSeededSampler(dataset, seed=19)
    first.set_epoch(4)
    resumed.set_epoch(4)

    assert list(first) == list(resumed)
    resumed.set_epoch(5)
    assert list(first) != list(resumed)


def test_parameter_seed_keeps_common_decoder_tensors_identical() -> None:
    narrow = build_probe(feature_dim=8)
    wide = build_probe(feature_dim=12)
    narrow.initialize_decoder(20260727)
    wide.initialize_decoder(20260727)

    narrow_state = narrow.decoder.state_dict()
    wide_state = wide.decoder.state_dict()
    for name, tensor in narrow_state.items():
        if name != "spatial_projection.weight":
            assert torch.equal(tensor, wide_state[name]), name


def test_trainer_updates_only_decoder_and_writes_best_and_last(tmp_path: Path) -> None:
    train_dataset = ReconstructionFixture(4, seed=11)
    development_dataset = ReconstructionFixture(2, seed=12)
    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        sampler=EpochSeededSampler(train_dataset, seed=13),
        collate_fn=collate_track_a_reconstruction,
    )
    development_loader = DataLoader(
        development_dataset,
        batch_size=2,
        collate_fn=collate_track_a_reconstruction,
    )
    model = build_probe()
    model.initialize_decoder(13)
    initial_decoder = model.decoder.output_heads["rgb"].weight.detach().clone()
    config = TrackACommonDecoderTrainerConfig(
        output_dir=str(tmp_path / "run"),
        epochs=2,
        train_mask_seed=101,
        development_mask_seed=102,
        learning_rate=1e-3,
        minimum_learning_rate=1e-5,
        amp_dtype="bfloat16",
        log_every=10,
    )
    trainer = TrackACommonDecoderTrainer(
        model,
        config,
        torch.device("cpu"),
        modality="rgb",
        total_train_batches=len(train_loader),
        run_config={"fixture": True},
    )

    history = trainer.fit(train_loader, development_loader)

    assert len(history) == 2
    assert np.isfinite(trainer.best_development_mse)
    assert (tmp_path / "run/checkpoint_best.pt").is_file()
    assert (tmp_path / "run/checkpoint_last.pt").is_file()
    assert not torch.equal(initial_decoder, model.decoder.output_heads["rgb"].weight)
    assert not any(parameter.grad is not None for parameter in model.encoder.parameters())


def test_external_hsi_dataset_uses_scene_global_minmax(tmp_path: Path) -> None:
    cube = np.arange(8 * 8 * 4, dtype=np.int16).reshape(8, 8, 4)
    cube_path = tmp_path / "cube.mat"
    savemat(cube_path, {"cube": cube})
    manifest = {
        "protocol": "external-hsi-spatial-block-v1",
        "scene": "fixture",
        "shape_hwb": list(cube.shape),
        "data_key": "cube",
        "sources": {"cube": {"path": str(cube_path)}},
        "splits": {
            "train": [
                {
                    "sample_id": "fixture-0-0",
                    "row": 0,
                    "column": 0,
                    "height": 4,
                    "width": 4,
                }
            ],
            "development": [],
            "formal_test": [],
        },
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    sample = ExternalHSISpatialDataset(str(manifest_path), "train")[0]

    assert sample.hsi is not None
    assert sample.hsi.shape == (4, 4, 4)
    assert torch.isclose(sample.hsi[0, 0, 0], torch.tensor(0.0))
    # The patch does not reach one because normalization uses the complete 8x8 scene maximum.
    assert float(sample.hsi.max()) < 1.0
    assert sample.wavelengths == {}
