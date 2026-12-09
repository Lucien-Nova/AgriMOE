"""Export aligned Agriculture-Vision and SICKLE QA without encoding or training."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image
from torch.nn import functional

from agrimoe.data.sickle import (
    SICKLE_SENSOR_BANDS,
    SICKLE_SENSOR_WAVELENGTHS_NM,
    SickleTemporalDataset,
)
from scripts.audit_sickle_spectral_holdout_v1 import CROPS, parse_day, plot_id

AV_QUESTION = (
    "Does this field tile contain a weed cluster inside the valid field boundary? Answer yes or no."
)
CROP_QUESTION = (
    "Which crop type is cultivated in this plot? Choose from paddy, banana, and coconut."
)
TRANSPLANT_QUESTION = (
    "On which day of the standard season was this paddy transplanted? Answer with the day number."
)
RGB_BANDS = ("B4", "B3", "B2")
S2_BANDS = SICKLE_SENSOR_BANDS["S2"]
GRID_SIZE = 33
MAX_ACQUISITIONS = 8
MIN_CLEAR_FRACTION = 0.25


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def path_ref(path: Path, workspace: Path) -> str:
    return path.relative_to(workspace).as_posix()


def av_group(tile_id: str) -> str:
    match = re.fullmatch(r"([A-Z0-9]+)_\d+-\d+-\d+-\d+", tile_id)
    if not match:
        raise ValueError(f"Unknown Agriculture-Vision spatial tile ID: {tile_id}")
    return f"agriculture-vision:{match[1]}"


def weed_label(weed: np.ndarray, valid: np.ndarray, boundary: np.ndarray):
    if weed.shape != valid.shape or valid.shape != boundary.shape:
        raise ValueError("Weed, validity, and boundary masks must share one grid")
    support = valid & boundary
    visible = int(np.count_nonzero(support))
    if not visible:
        return None
    positive = int(np.count_nonzero(weed & support))
    return ("yes" if positive else "no"), positive, visible


def mask_array(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0


def av_record(workspace: Path, source: Path, split: str, tile_id: str):
    root = source / split
    rgb = root / "images" / "rgb" / f"{tile_id}.jpg"
    nir = root / "images" / "nir" / f"{tile_id}.jpg"
    if not rgb.is_file() or not nir.is_file():
        raise FileNotFoundError(f"Incomplete RGB/NIR pair for {tile_id}")
    mask = root / "labels" / "weed_cluster" / f"{tile_id}.png"
    valid = root / "masks" / f"{tile_id}.png"
    boundary = root / "boundaries" / f"{tile_id}.png"
    truth = weed_label(mask_array(mask), mask_array(valid), mask_array(boundary))
    if truth is None:
        return []
    answer, positive, visible = truth
    group = av_group(tile_id)
    return [
        {
            "sample_id": f"agriculture-vision:{tile_id}:weed_cluster_presence",
            "dataset": "Agriculture-Vision-2021",
            "source_id": tile_id,
            "group_id": group,
            "split": "train" if split == "train" else "development",
            "official_split": split,
            "task": "weed_cluster_presence",
            "question": AV_QUESTION,
            "answer": answer,
            "answer_type": "binary",
            "options": ["yes", "no"],
            "visual_inputs": {
                "rgb_path": path_ref(rgb, workspace),
                "nir_path": path_ref(nir, workspace),
                "valid_mask_path": path_ref(valid, workspace),
                "field_boundary_path": path_ref(boundary, workspace),
            },
            "label_source": {
                "mask_path": path_ref(mask, workspace),
                "rule": "any weed_cluster pixel inside valid_mask AND field_boundary",
                "positive_pixels": positive,
                "valid_field_pixels": visible,
            },
        }
    ]


def av_train_whitelist(workspace: Path):
    report_file = (
        workspace / "AgriMoE/outputs/uft_data_finalization_v1/agriculture_vision_train_report.json"
    )
    report = json.loads(report_file.read_text())
    manifest = report_file.parent / "agriculture_vision_train.jsonl"
    digest = hashlib.sha256()
    retained = set()
    records = 0
    with manifest.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            retained.add(row["source_sample_id"])
            records += 1
    if not (
        report["passed"]
        and digest.hexdigest() == report["output_jsonl_sha256"]
        and len(retained) == report["selected_identity_count"]
        and records == report["record_count"]
    ):
        raise ValueError("Historical Agriculture-Vision training allowlist changed")
    return retained, {"report": path_ref(report_file, workspace), "sha256": digest.hexdigest()}


def task_answers(row):
    crop = row["CROP"].strip()
    if crop not in CROPS:
        return []
    answers = [("crop_identification", crop.casefold(), "choice", "CROP", CROP_QUESTION)]
    day = parse_day(row["TRANSPLANTING_DAY"])
    if crop == "Paddy" and day is not None:
        answers.append(
            ("paddy_transplant_day", day, "integer", "TRANSPLANTING_DAY", TRANSPLANT_QUESTION)
        )
    return answers


def s2_observations(dataset, paths, footprint, workspace: Path):
    if not paths:
        return []
    candidates = dataset._evenly_sample(list(paths), 3 * MAX_ACQUISITIONS)
    viable = {}
    for path in candidates:
        acquired = dataset._date_from_name(path.name).isoformat()
        with np.load(path) as data:
            keys = set(data.files)
            if not set(S2_BANDS).issubset(keys) or "SCL" not in keys:
                raise ValueError(f"Incomplete Sentinel-2 spectral or QA channels: {path}")
            clear = dataset._quality_mask(data, "S2")
        fraction = float(clear[footprint].float().mean())
        if fraction < MIN_CLEAR_FRACTION:
            continue
        old = viable.get(acquired)
        item = {
            "path": path_ref(path, workspace),
            "date": acquired,
            "valid_plot_fraction": round(fraction, 8),
            "valid_pixel_source": ["SCL", *(["MSK_CLDPRB"] if "MSK_CLDPRB" in keys else [])],
        }
        if old is None or item["valid_plot_fraction"] > old["valid_plot_fraction"]:
            viable[acquired] = item
    return dataset._evenly_sample([viable[day] for day in sorted(viable)], MAX_ACQUISITIONS)


def sickle_record(workspace: Path, dataset, source: Path, row: dict):
    source_id = row["UNIQUE_ID"]
    plot = plot_id(row["PLOT_ID"])
    tasks = task_answers(row)
    if not tasks:
        return [], "unsupported_crop"
    if plot is None:
        return [], "invalid_plot"
    footprint_path = source / "masks" / "10m" / f"{source_id}.tif"
    with rasterio.open(footprint_path) as image:
        plot_map = torch.from_numpy(image.read(1).copy()).float()
    if plot_map.shape != (GRID_SIZE, GRID_SIZE):
        plot_map = functional.interpolate(
            plot_map[None, None], size=(GRID_SIZE, GRID_SIZE), mode="nearest"
        )[0, 0]
    footprint = plot_map.round().long() == plot
    if not bool(footprint.any()):
        return [], "empty_plot_mask"
    acquisitions = s2_observations(dataset, dataset._paths[source_id]["S2"], footprint, workspace)
    if not acquisitions:
        return [], "no_clear_s2_observation"
    vision = {
        "sensor": "Sentinel-2",
        "rgb_bands": RGB_BANDS,
        "msi_bands": S2_BANDS,
        "additional_bands": [band for band in S2_BANDS if band not in RGB_BANDS],
        "msi_wavelengths_nm": SICKLE_SENSOR_WAVELENGTHS_NM["S2"],
        "aligned_grid_pixels": GRID_SIZE,
        "acquisitions": acquisitions,
        "plot_mask_path": path_ref(footprint_path, workspace),
        "plot_mask_layer": 1,
        "plot_mask_value": plot,
    }
    rows = []
    for task, answer, answer_type, field, question in tasks:
        if task == "paddy_transplant_day" and len(acquisitions) < 2:
            continue
        record = {
            "sample_id": f"sickle:{source_id}:{task}",
            "source_id": source_id,
            "dataset": "SICKLE",
            "group_id": f"sickle:plot:{plot}",
            "split": "train" if dataset.split == "train" else "development",
            "official_split": dataset.split,
            "task": task,
            "question": question,
            "answer": answer,
            "answer_type": answer_type,
            "visual_inputs": vision,
            "label_source": {
                "table_path": path_ref(source / "sickle_dataset_tabular.csv", workspace),
                "row_key": source_id,
                "field": field,
            },
        }
        if answer_type == "choice":
            record["options"] = ["paddy", "banana", "coconut"]
        rows.append(record)
    reason = "transplant_needs_two_dates" if len(rows) < len(tasks) else None
    return rows, reason


def write_records(path: Path, batches):
    groups, ids, sources = set(), set(), set()
    tasks, answers = Counter(), Counter()
    digest = hashlib.sha256()
    with path.open("xb") as stream:
        for rows in batches:
            for row in rows:
                sample_id = row["sample_id"]
                if sample_id in ids:
                    raise ValueError(f"Duplicate question ID: {sample_id}")
                ids.add(sample_id)
                groups.add(row["group_id"])
                sources.add(row["source_id"])
                tasks[row["task"]] += 1
                answers[f"{row['task']}:{row['answer']}"] += 1
                line = (
                    json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    + "\n"
                ).encode()
                stream.write(line)
                digest.update(line)
    if not ids:
        raise ValueError(f"Empty manifest: {path.name}")
    return dict(
        file=path.name,
        records=len(ids),
        source_items=len(sources),
        groups=len(groups),
        task_counts=dict(sorted(tasks.items())),
        answer_counts=dict(sorted(answers.items())),
        sha256=digest.hexdigest(),
    ), groups


def prepare_av(workspace: Path, output: Path, workers: int):
    source = workspace / "datasets/Agriculture-Vision/Agriculture-Vision-2021"
    allowed, whitelist_report = av_train_whitelist(workspace)
    ids = {
        split: (source / "manifests" / f"{split}.txt").read_text().splitlines()
        for split in ("train", "val")
    }
    source_groups = {
        split: {av_group(tile_id) for tile_id in subset} for split, subset in ids.items()
    }
    if source_groups["train"] & source_groups["val"] or not allowed.issubset(ids["train"]):
        raise ValueError("Unexpected Agriculture-Vision group overlap or Train identity drift")
    reports, groups = {}, {}
    for split, output_split in (("train", "train"), ("val", "development")):
        selected = [tile_id for tile_id in ids[split] if split != "train" or tile_id in allowed]
        skipped = Counter()

        def batches(executor):
            # Keep the executor queue bounded when the archive resides on shared storage.
            for start in range(0, len(selected), 512):
                subset = selected[start : start + 512]
                for result in executor.map(
                    lambda key: av_record(workspace, source, split, key), subset
                ):
                    if not result:
                        skipped["no_valid_field_pixels"] += 1
                    yield result
                if start % 8192 == 0:
                    print(
                        f"Agriculture-Vision {split}: {start + len(subset)}/{len(selected)}",
                        flush=True,
                    )

        with ThreadPoolExecutor(max_workers=workers) as executor:
            report, group_ids = write_records(
                output / f"agriculture_vision_{output_split}.jsonl", batches(executor)
            )
        report.update(
            official_records=len(ids[split]),
            prior_train_exclusions=len(ids[split]) - len(selected),
            exclusions=dict(skipped),
            source_manifest_sha256=sha256(source / "manifests" / f"{split}.txt"),
        )
        reports[output_split], groups[output_split] = report, group_ids
    if groups["train"] & groups["development"]:
        raise ValueError("Agriculture-Vision Train/Development source-group overlap")
    return {
        "splits": reports,
        "group_definition": "Source-image prefix; farm-level independence unaudited",
        "observations": "Aligned RGB/NIR files; source center wavelength unspecified.",
        "prior_train_allowlist": whitelist_report,
        "train_development_group_overlap": 0,
    }


def prepare_sickle(workspace: Path, output: Path, workers: int):
    source = workspace / "datasets/SICKLE/selected"
    audit_path = (
        workspace
        / ".worktrees/four-dataset-ablation-20261201/experiment_results"
        / "sickle_paired_spectral_holdout_audit_20261203.json"
    )
    prior = json.loads(audit_path.read_text())
    table = source / "sickle_dataset_tabular.csv"
    if sha256(table) != prior["tabular_metadata_sha256"]:
        raise ValueError("SICKLE tabular source differs from the historical audit")
    datasets = {
        split: SickleTemporalDataset(
            source,
            split,
            sensors=("S2",),
            output_size=GRID_SIZE,
            max_acquisitions=MAX_ACQUISITIONS,
            min_valid_fraction=MIN_CLEAR_FRACTION,
        )
        for split in ("train", "val")
    }
    plot_groups = {
        split: {plot_id(row["PLOT_ID"]) for row in dataset.records} - {None}
        for split, dataset in datasets.items()
    }
    if plot_groups["train"] & plot_groups["val"]:
        raise ValueError("SICKLE official splits share a PLOT_ID")
    reports, groups = {}, {}
    for split, output_split in (("train", "train"), ("val", "development")):
        dataset = datasets[split]
        skipped = Counter()

        def batches(executor):
            for i, (rows, reason) in enumerate(
                executor.map(
                    lambda row: sickle_record(workspace, dataset, source, row), dataset.records
                ),
                1,
            ):
                if reason:
                    skipped[reason] += 1
                yield rows
                if i % 200 == 0 or i == len(dataset.records):
                    print(f"SICKLE {split}: {i}/{len(dataset.records)}", flush=True)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            report, group_ids = write_records(
                output / f"sickle_{output_split}.jsonl", batches(executor)
            )
        report.update(
            official_records=len(dataset.records), exclusions=dict(sorted(skipped.items()))
        )
        reports[output_split], groups[output_split] = report, group_ids
    if groups["train"] & groups["development"]:
        raise ValueError("SICKLE Train/Development plot overlap")
    return {
        "splits": reports,
        "group_definition": "Official PLOT_ID across all seasons and dates",
        "train_development_group_overlap": 0,
        "csv": {"path": path_ref(table, workspace), "sha256": prior["tabular_metadata_sha256"]},
        "holdout_audit": {"path": path_ref(audit_path, workspace), "status": prior["status"]},
        "observation_selection": {
            "candidate_limit": 3 * MAX_ACQUISITIONS,
            "max_observations": MAX_ACQUISITIONS,
            "min_clear_plot_fraction": MIN_CLEAR_FRACTION,
            "transplant_min_observations": 2,
            "scl_rejected_classes": [0, 1, 3, 8, 9, 10, 11],
            "cloud_probability_lt": 65,
            "spatial_alignment": "Nearest for QA and plot IDs; align bands during loading.",
            "duplicate_dates": "Highest clear plot fraction, then first sorted path.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    workspace = args.workspace_root.resolve()
    output = args.output_dir.resolve()
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be 1–32")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix=".spectral-qa-", dir=output.parent) as staging:
        temporary = Path(staging) / "manifests"
        temporary.mkdir()
        av = prepare_av(workspace, temporary, args.workers)
        sickle = prepare_sickle(workspace, temporary, args.workers)
        report = {
            "status": "COMPLETE",
            "schema_version": 1,
            "path_base": str(workspace),
            "question_inputs": ["question", "visual_inputs"],
            "supervision_only": ["answer", "label_source"],
            "formal_test_used": False,
            "independent_confirmation": False,
            "model_generated_labels": 0,
            "Agriculture-Vision-2021": av,
            "SICKLE": sickle,
        }
        (temporary / "audit.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        )
        temporary.rename(output)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
