import torch

from datetime import date

from scripts.audit_sickle_spectral_holdout_v1 import (
    Observation,
    audit_public_cohort,
    match_donor,
    score_transplant_days,
    replace_additional_s2_bands,
)


def test_history_excludes_all_dates_for_the_same_plot():
    def row(sample, plot, split, crop, day):
        return dict(
            UNIQUE_ID=sample,
            PLOT_ID=plot,
            SPLIT=split,
            CROP=crop,
            TRANSPLANTING_DAY=day,
        )

    rows = [
        row("a", "17.0", "train", "Paddy", "30"),
        row("b", "17", "val", "Paddy", "32"),
        row("c", "18", "val", "Paddy", "35"),
        row("d", "0", "test", "", "0"),
    ]
    summary = audit_public_cohort(rows, {"a"}, {"a", "b", "c"})
    assert summary["val"]["historical_plots"] == 1
    assert summary["val"]["eligible_unseen_records"] == {"crop": 1, "transplant": 1}
    assert summary["test"]["eligible_unseen_plots"] == {"crop": 0, "transplant": 0}


def test_donor_matches_place_or_time_and_respects_quality():
    target = Observation("a", 1, "R", "K", date(2020, 8, 1), 0.8)
    same_date = Observation("b", 2, "R", "K", date(2020, 8, 1), 0.85)
    same_plot = Observation("a", 1, "R", "K", date(2020, 8, 20), 0.81)
    low_quality = Observation("c", 3, "R", "K", date(2020, 8, 1), 0.55)
    pool = [same_plot, low_quality, same_date, target]
    assert match_donor(target, pool, "different_plot_same_date") == same_date
    assert match_donor(target, pool, "same_plot_different_date") == same_plot
    assert match_donor(target, [low_quality], "different_plot_same_date") is None


def test_bad_numeric_answers_are_misses_in_the_full_denominator():
    report = score_transplant_days(
        ["day 30", "Day 47.", "18–25", "no answer"], [30, 40, 20, 30]
    )
    assert report["valid_mae_days"] == 3.5
    assert report["parse_failure_rate"] == 0.5
    assert report["within_7_days_rate"] == 0.5
    assert score_transplant_days(["0"], [12])["valid_mae_days"] is None


def test_temporal_donor_works_without_public_region_metadata():
    target = Observation("a", 1, "", "K", date(2020, 8, 1), 0.8)
    donor = Observation("a", 1, "", "K", date(2020, 8, 19), 0.81)
    assert match_donor(target, [donor], "same_plot_different_date") == donor
    assert match_donor(target, [donor], "different_plot_same_date") is None


def test_replacing_extra_bands_preserves_rgb_and_source():
    target = torch.arange(12 * 6).reshape(12, 2, 3)
    donor = target + 100
    swapped = replace_additional_s2_bands(target, donor)
    assert torch.equal(swapped[1:4], target[1:4])
    assert torch.equal(swapped[4:], donor[4:]) and torch.equal(swapped[0], donor[0])
    assert torch.equal(target, torch.arange(12 * 6).reshape(12, 2, 3))


def test_spatial_donor_prefers_known_region_and_can_match_when_region_is_missing():
    target = Observation("a", 1, "R", "K", date(2020, 8, 1), 0.8)
    nearby = Observation("b", 2, "R", "K", date(2020, 8, 1), 0.86)
    unlocated = Observation("c", 3, "", "K", date(2020, 8, 1), 0.8)
    assert (
        match_donor(target, [unlocated, nearby], "different_plot_same_date") == nearby
    )
    assert match_donor(target, [unlocated], "different_plot_same_date") == unlocated
