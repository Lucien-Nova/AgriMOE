import numpy as np

from scripts.run_sickle_feature_increment_v1 import (
    metadata_features,
    plot_folds,
    spectral_columns,
)


def test_visible_and_extra_features_partition_spectral_columns():
    visible, extra = spectral_columns()
    assert len(visible) == 48 and len(extra) == 144
    assert set(visible).isdisjoint(extra)
    assert set(visible) | set(extra) == set(range(192))


def test_plot_identifiers_never_overlap_training_folds():
    groups = np.repeat(np.arange(9), 3)
    splits = plot_folds(groups)
    assert sorted(i for _, hold in splits for i in hold) == list(range(len(groups)))
    assert all(set(groups[a]).isdisjoint(groups[b]) for a, b in splits)


def test_metadata_never_uses_label_or_plot_identity():
    row = dict(
        RIVER_PART="North",
        STANDARD_SEASON="Samba",
        YEAR="2020",
        CROP="Paddy",
        PLOT_ID="7",
        TRANSPLANTING_DAY="45",
    )
    dates = ["2020-08-01", "2020-09-01"]
    changed = dict(row, CROP="Banana", PLOT_ID="8", TRANSPLANTING_DAY="30")
    assert metadata_features(row, dates) == metadata_features(changed, dates)
