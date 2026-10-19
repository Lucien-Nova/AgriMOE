from datetime import date

import numpy as np
import torch

from agrimoe.data.sickle import SICKLE_SENSOR_BANDS, SickleTemporalSample
from scripts.evaluate_sickle_spectral_dependency import (
    RGB_BANDS,
    band_feature_indices,
    bootstrap_mean_ci,
    plot_spectral_features,
    valid_regression_targets,
    view_feature_matrix,
)


def _sample() -> SickleTemporalSample:
    data = torch.zeros(2, 12, 2, 2)
    data[0, :, 0, 0] = torch.arange(12)
    data[1, :, 0, 0] = torch.arange(12) + 2
    mask_layers = torch.zeros(6, 2, 2)
    mask_layers[0, 0, 0] = 7
    return SickleTemporalSample(
        sample_id="7",
        split="train",
        sensor_data={"S2": data},
        dates={"S2": (date(2020, 1, 1), date(2020, 2, 1))},
        time_masks={"S2": torch.tensor([True, True])},
        pixel_valid_masks={"S2": torch.ones(2, 2, 2, dtype=torch.bool)},
        wavelengths_nm={"S2": torch.arange(12, dtype=torch.float32)},
        target={"plot_id": 7.0, "mask_layers": mask_layers},
        metadata={},
    )


def test_plot_features_are_finite_and_have_expected_width() -> None:
    features = plot_spectral_features(_sample())

    assert features.shape == (8 * 2 * 12 + 1,)
    assert np.isfinite(features).all()
    assert features[-1] == 2


def test_rgb_feature_indices_select_three_bands_per_summary() -> None:
    indices = band_feature_indices(RGB_BANDS)

    assert len(indices) == 8 * 2 * 3 + 1
    assert indices[-1] == 8 * 2 * 12


def test_seed_bootstrap_interval_is_deterministic() -> None:
    first = bootstrap_mean_ci([0.1, 0.2, 0.3], 1_000, 9)
    second = bootstrap_mean_ci([0.1, 0.2, 0.3], 1_000, 9)

    assert first == second


def test_zero_encoded_regression_labels_are_missing() -> None:
    values = np.asarray([np.nan, 0.0, 1.0, 20.0])

    assert valid_regression_targets(values).tolist() == [False, False, True, True]


def test_shuffled_view_preserves_rgb_and_count_but_breaks_other_bands() -> None:
    features = np.arange(4 * (8 * 2 * 12 + 1), dtype=np.float32).reshape(4, -1)
    records = {"features": features}
    full = view_feature_matrix(records, "full_s2", seed=5, split_offset=0)
    shuffled = view_feature_matrix(
        records, "shuffled_nonvisible", seed=5, split_offset=0
    )
    rgb_positions = np.flatnonzero(
        np.isin(
            band_feature_indices(SICKLE_SENSOR_BANDS["S2"]),
            band_feature_indices(RGB_BANDS),
        )
    )

    np.testing.assert_array_equal(shuffled[:, rgb_positions], full[:, rgb_positions])
    np.testing.assert_array_equal(shuffled[:, -1], full[:, -1])
    assert not np.array_equal(shuffled, full)
