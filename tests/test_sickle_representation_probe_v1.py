import numpy as np
import torch

from agrimoe.data.stage2 import sinusoidal_temporal_embedding
from scripts.run_sickle_representation_probe_v1 import (
    groups_cv,
    nested_fit,
    plot_effects,
    spatial_summary,
)


def test_spatial_summary_removes_temporal_metadata():
    x = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
    days = ["2020-10-01", "2020-10-03"]
    y = x + sinusoidal_temporal_embedding(torch.tensor([0.0, 2.0]), 4)[:, None, :]
    expected = spatial_summary(
        (x + sinusoidal_temporal_embedding(torch.zeros(2), 4)[:, None, :]).flatten(
            0, 1
        ),
        [days[0], days[0]],
    )
    np.testing.assert_allclose(
        spatial_summary(y.flatten(0, 1), days), expected, atol=2e-6
    )


def test_nested_and_leave_best_out_use_plot_groups():
    groups = np.repeat(np.arange(10), 2)
    baseline = np.asarray(
        [["region", "season", float(i)] for i in range(20)], dtype=object
    )
    extra = np.arange(240).reshape(20, 12) % 11
    matrix = np.column_stack((baseline, extra))
    for fit, held in groups_cv(groups, 5):
        assert set(groups[fit]).isdisjoint(groups[held])
        for inside, tuning in groups_cv(groups[fit], 4):
            assert set(groups[fit][inside]).isdisjoint(groups[fit][tuning])
    predicted, _, chosen = nested_fit(
        matrix, np.arange(20, dtype=float), groups, "transplant", 3, "query_msi"
    )
    assert (
        predicted.shape == (20,)
        and np.isfinite(predicted).all()
        and len(chosen["outer_selected"]) == 5
    )
    report = plot_effects(np.array([10.0, 0.0, 0.0, -2.0]), np.array([1, 1, 2, 3]))
    assert report["equal_plot_mean_without_best"] == -1.0
