from datetime import date, timedelta

from scripts.run_sickle_targeted_spectral_probe_v1 import temporal_matching


def test_temporal_reassignment_is_full_distinct_and_distant_when_possible():
    dates = [date(2020, 1, 1) + timedelta(days=step) for step in (0, 9, 40, 52)]
    mapping = temporal_matching(dates, [0.82, 0.81, 0.82, 0.81])
    assert set(mapping) == set(mapping.values()) == set(range(4))
    assert all(abs((dates[i] - dates[j]).days) >= 28 for i, j in mapping.items())


def test_quality_constraint_can_make_a_match_ineligible():
    dates = [date(2020, 1, 1), date(2020, 2, 20)]
    assert temporal_matching(dates, [0.5, 0.8]) == {}
