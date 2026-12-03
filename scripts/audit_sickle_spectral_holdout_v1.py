"""Check SICKLE holdout availability and smoke-test paired spectral evaluation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import mean

import numpy as np

CROPS = frozenset({"Paddy", "Banana", "Coconut"})
MAX_QUALITY_GAP = 0.10
MIN_TIME_GAP_DAYS = 14
TRANSPLANT_TOLERANCE = 7


def plot_id(value: str) -> int | None:
    match = re.fullmatch(r"([0-9]+)(?:\.0+)?", value.strip())
    if match and int(match[1]) > 0:
        return int(match[1])
    return None


def parse_day(text: str) -> int | None:
    normalized = unicodedata.normalize("NFKC", text).strip().casefold()
    match = re.fullmatch(
        r"(?:day\s+)?([0-9]{1,3})(?:\.0+)?(?:\s+days?)?\.?", normalized
    )
    if match and 1 <= int(match[1]) <= 366:
        return int(match[1])
    return None


def score_transplant_days(predictions: list[str], references: list[int]) -> dict:
    if not references or len(predictions) != len(references):
        raise ValueError("Predictions and references must have the same nonzero length")
    if any(type(day) is not int or not 1 <= day <= 366 for day in references):
        raise ValueError("Expected valid reference season days")
    errors = [
        abs(day - ref)
        for pred, ref in zip(predictions, references)
        if (day := parse_day(pred)) is not None
    ]
    failed = len(references) - len(errors)
    within = sum(error <= TRANSPLANT_TOLERANCE for error in errors)
    return {
        "samples": len(references),
        "parsed": len(errors),
        "parse_failures": failed,
        "parse_failure_rate": failed / len(references),
        "valid_mae_days": mean(errors) if errors else None,
        "within_7_days_count": within,
        "within_7_days_rate": within / len(references),
    }


@dataclass(frozen=True)
class Observation:
    sample_id: str
    plot: int
    region: str
    season: str
    date: date
    valid_fraction: float


def match_donor(
    target: Observation, candidates: list[Observation], mode: str
) -> Observation | None:
    if mode not in {"different_plot_same_date", "same_plot_different_date"}:
        raise ValueError(f"Unknown intervention: {mode}")
    matches = []
    for donor in candidates:
        if not target.season or donor.season != target.season:
            continue
        gap = abs((donor.date - target.date).days)
        same_plot = donor.plot == target.plot
        if mode == "different_plot_same_date" and (same_plot or gap != 0):
            continue
        if mode == "same_plot_different_date" and (
            not same_plot
            or donor.sample_id != target.sample_id
            or gap < MIN_TIME_GAP_DAYS
        ):
            continue
        quality_gap = abs(donor.valid_fraction - target.valid_fraction)
        if quality_gap <= MAX_QUALITY_GAP + 1e-12:
            region_mismatch = bool(target.region) and donor.region != target.region
            matches.append(
                (region_mismatch, quality_gap, gap, donor.sample_id, donor.date, donor)
            )
    return min(matches, key=lambda item: item[:-1])[-1] if matches else None


def replace_additional_s2_bands(target, donor):
    """Swap the nonvisible channels on an aligned plot grid, leaving B2/B3/B4 intact."""
    from agrimoe.data.sickle import SICKLE_SENSOR_BANDS

    bands = SICKLE_SENSOR_BANDS["S2"]
    if target.ndim != 3 or target.shape != donor.shape or target.shape[0] != len(bands):
        raise ValueError(
            "Expected two aligned Sentinel-2 [band, height, width] tensors"
        )
    indices = [
        index for index, band in enumerate(bands) if band not in {"B2", "B3", "B4"}
    ]
    output = target.clone()
    output[indices] = donor[indices]
    return output


def audit_public_cohort(rows, historical_ids: set[str], mask_ids: set[str]) -> dict:
    by_id = {row["UNIQUE_ID"]: row for row in rows}
    if len(by_id) != len(rows) or historical_ids - by_id.keys():
        raise ValueError("Invalid or unmapped historical observation identities")
    historical_plots = {
        plot_id(by_id[sample_id]["PLOT_ID"]) for sample_id in historical_ids
    }
    if None in historical_plots:
        raise ValueError("Historical observations must map to real plot IDs")
    result = {}
    for split in ("train", "val", "test"):
        group = [row for row in rows if row["SPLIT"].lower() == split]
        valid_plots = {plot_id(row["PLOT_ID"]) for row in group} - {None}
        eligible = Counter()
        eligible_plots = defaultdict(set)
        for row in group:
            plot = plot_id(row["PLOT_ID"])
            if (
                plot is None
                or plot in historical_plots
                or row["UNIQUE_ID"] not in mask_ids
            ):
                continue
            if row["CROP"] in CROPS:
                eligible["crop"] += 1
                eligible_plots["crop"].add(plot)
            if (
                row["CROP"] == "Paddy"
                and parse_day(row["TRANSPLANTING_DAY"]) is not None
            ):
                eligible["transplant"] += 1
                eligible_plots["transplant"].add(plot)
        result[split] = {
            "records": len(group),
            "valid_plot_ids": len(valid_plots),
            "historical_records": sum(
                row["UNIQUE_ID"] in historical_ids for row in group
            ),
            "historical_plots": len(valid_plots & historical_plots),
            "records_with_10m_masks": sum(
                row["UNIQUE_ID"] in mask_ids for row in group
            ),
            "records_with_major_crop_label": sum(row["CROP"] in CROPS for row in group),
            "records_with_positive_transplant_day": sum(
                parse_day(row["TRANSPLANTING_DAY"]) is not None for row in group
            ),
            "eligible_unseen_records": {
                task: eligible[task] for task in ("crop", "transplant")
            },
            "eligible_unseen_plots": {
                task: len(eligible_plots[task]) for task in ("crop", "transplant")
            },
        }
    return result


def smoke_donors(root: Path, cache_audit: dict) -> dict:
    import torch

    from agrimoe.data import SickleTemporalDataset
    from scripts.prepare_sickle_temporal_vlm_cache import isolate_plot_acquisition

    registered = cache_audit["records"]["val"]
    if len(registered) != 24 or not cache_audit["validation"]["passed"]:
        raise ValueError("Expected the audited 24-record development cache")
    dataset = SickleTemporalDataset(
        root,
        "val",
        sensors=("S2",),
        output_size=33,
        max_acquisitions=cache_audit["max_acquisitions"],
        mask_resolution="10m",
    )
    positions = {row["UNIQUE_ID"]: i for i, row in enumerate(dataset.records)}
    metadata = {}
    rgb_preservation_checked = False
    for record in registered:
        i = positions[record["sample_id"]]
        row = dataset.records[i]
        sample = dataset[i]
        plot = plot_id(row["PLOT_ID"])
        if plot is None:
            raise ValueError("Missing smoke plot identity")
        footprint = sample.target["mask_layers"][0].round().long() == plot
        if not bool(footprint.any()):
            raise ValueError("Empty plot footprint")
        slots = []
        for j in sample.time_masks["S2"].nonzero(as_tuple=False).flatten().tolist():
            when = sample.dates["S2"][j]
            if when is None:
                raise ValueError("Missing acquisition date")
            quality = float(sample.pixel_valid_masks["S2"][j][footprint].float().mean())
            slots.append(
                Observation(
                    sample.sample_id,
                    plot,
                    row["RIVER_PART"],
                    row["STANDARD_SEASON"],
                    when,
                    quality,
                )
            )
        if not rgb_preservation_checked and len(slots) >= 2:
            first, second = (
                sample.time_masks["S2"].nonzero(as_tuple=False).flatten()[:2].tolist()
            )
            first_image = isolate_plot_acquisition(
                sample.sensor_data["S2"][first],
                sample.pixel_valid_masks["S2"][first],
                sample.target["mask_layers"][0],
                plot,
            )
            second_image = isolate_plot_acquisition(
                sample.sensor_data["S2"][second],
                sample.pixel_valid_masks["S2"][second],
                sample.target["mask_layers"][0],
                plot,
            )
            swapped = replace_additional_s2_bands(first_image, second_image)
            if not torch.equal(swapped[1:4], first_image[1:4]):
                raise ValueError("Extra-band swap altered visible channels")
            rgb_preservation_checked = True
        if [slot.date.isoformat() for slot in slots] != record["dates"]:
            raise ValueError("Recomputed dates differ from the paired cache")
        metadata[sample.sample_id] = slots
    pool = [slot for slots in metadata.values() for slot in slots]
    report = {}
    for mode in ("different_plot_same_date", "same_plot_different_date"):
        buckets = defaultdict(Counter)
        for record in registered:
            slots = metadata[record["sample_id"]]
            matches = sum(match_donor(slot, pool, mode) is not None for slot in slots)
            bucket = buckets[record["task"]]
            bucket["samples"] += 1
            bucket["acquisition_slots"] += len(slots)
            bucket["matched_slots"] += matches
            bucket["samples_with_any_match"] += matches > 0
            bucket["samples_with_full_match"] += matches == len(slots)
        report[mode] = {task: dict(bucket) for task, bucket in sorted(buckets.items())}
    report["raw_band_swap_preserved_rgb"] = rgb_preservation_checked
    return report


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--historical-probe-cache", type=Path, required=True)
    parser.add_argument("--smoke-cache-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = args.root / "sickle_dataset_tabular.csv"
    with table.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    with np.load(args.historical_probe_cache, allow_pickle=False) as cache:
        historical = set()
        for split in ("train", "val"):
            ids = set(map(str, cache[f"{split}__sample_ids"]))
            if ids != {
                row["UNIQUE_ID"] for row in rows if row["SPLIT"].lower() == split
            }:
                raise ValueError(
                    f"Historical probe identity coverage differs on {split}"
                )
            historical.update(ids)
    masks = {path.stem for path in (args.root / "masks/10m").glob("*.tif")}
    overlap = audit_public_cohort(rows, historical, masks)
    smoke = smoke_donors(args.root, json.loads(args.smoke_cache_audit.read_text()))
    unseen = {
        task: sum(group["eligible_unseen_records"][task] for group in overlap.values())
        for task in ("crop", "transplant")
    }
    report = dict(
        status="NO_AUDITED_INDEPENDENT_HOLDOUT"
        if not all(unseen.values())
        else "CANDIDATES_REQUIRE_FULL_HISTORY_AUDIT",
        historical_probe_sha256=sha256(args.historical_probe_cache),
        tabular_metadata_sha256=sha256(table),
        smoke_cache_audit_sha256=sha256(args.smoke_cache_audit),
        by_split=overlap,
        historical_development_donor_smoke=smoke,
        formal_training_launched=False,
        formal_scoring_performed=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
