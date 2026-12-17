"""Build a deterministic official-split BigEarthNet-S2 V2 acceptance subset."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from agrimoe.data import BIGEARTHNET_V2_CLASSES, SENTINEL2_WAVELENGTHS_NM
_OFFICIAL_TO_LOCAL_SPLIT = {'train': 'train', 'validation': 'val', 'test': 'test'}
_TILE_PATTERN = re.compile('_(T\\d{2}[A-Z]{3})_')

def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open('rb') as stream:
        for chunk in iter(lambda : stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def select_with_class_coverage(frame: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    """Select deterministically while ensuring every available V2 class is represented."""
    if count <= 0 or count > len(frame):
        raise ValueError(f'requested count {count} is invalid for {len(frame)} candidates')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(frame)).tolist()
    selected: list[int] = []
    selected_set: set[int] = set()
    for class_name in BIGEARTHNET_V2_CLASSES:
        for position in order:
            if position in selected_set:
                continue
            if class_name in set(frame.iloc[position]['labels']):
                selected.append(position)
                selected_set.add(position)
                break
    for position in order:
        if len(selected) == count:
            break
        if position not in selected_set:
            selected.append(position)
            selected_set.add(position)
    if len(selected) != count:
        raise RuntimeError('failed to construct the requested deterministic subset')
    return frame.iloc[selected].sort_values('patch_id').reset_index(drop=True)

def archive_members(patch_id: str) -> list[str]:
    """Return exact archive members for one V2 patch's twelve optical bands."""
    acquisition_id = patch_id.rsplit('_', 2)[0]
    return [f'BigEarthNet-S2/{acquisition_id}/{patch_id}/{patch_id}_{band}.tif' for band in SENTINEL2_WAVELENGTHS_NM]

def build_outputs(metadata_path: Path, data_root: Path, requested: dict[str, int], seed: int, excluded_patch_ids: set[str] | None=None) -> tuple[dict[str, object], dict[str, object], list[str], dict[str, object]]:
    metadata = pd.read_parquet(metadata_path)
    required_columns = {'patch_id', 'labels', 'split', 'country', 'contains_seasonal_snow', 'contains_cloud_or_shadow'}
    missing = required_columns.difference(metadata.columns)
    if missing:
        raise ValueError(f'metadata is missing required columns: {sorted(missing)}')
    clean = metadata[~metadata['contains_seasonal_snow'].astype(bool) & ~metadata['contains_cloud_or_shadow'].astype(bool)]
    excluded_patch_ids = excluded_patch_ids or set()
    eligible = clean[~clean['patch_id'].isin(excluded_patch_ids)]
    records: list[dict[str, str]] = []
    label_records: dict[str, dict[str, object]] = {}
    members: list[str] = []
    coverage: dict[str, dict[str, int]] = {}
    for (split_offset, (local_split, count)) in enumerate(requested.items()):
        official_split = 'validation' if local_split == 'val' else local_split
        candidates = eligible[eligible['split'] == official_split].reset_index(drop=True)
        selected = select_with_class_coverage(candidates, count, seed + split_offset)
        class_counts = {class_name: 0 for class_name in BIGEARTHNET_V2_CLASSES}
        for row in selected.itertuples(index=False):
            labels = [str(label) for label in row.labels]
            unknown = set(labels).difference(BIGEARTHNET_V2_CLASSES)
            if unknown:
                raise ValueError(f'unknown V2 classes for {row.patch_id}: {sorted(unknown)}')
            tile_match = _TILE_PATTERN.search(row.patch_id)
            if tile_match is None:
                raise ValueError(f'cannot parse Sentinel-2 tile from {row.patch_id}')
            records.append({'patch_id': row.patch_id, 'split': local_split, 'tile': tile_match.group(1)})
            label_records[row.patch_id] = {'labels': labels, 'official_split': row.split, 'country': row.country, 'contains_seasonal_snow': bool(row.contains_seasonal_snow), 'contains_cloud_or_shadow': bool(row.contains_cloud_or_shadow)}
            members.extend(archive_members(row.patch_id))
            for label in labels:
                class_counts[label] += 1
        coverage[local_split] = class_counts
    bands = list(SENTINEL2_WAVELENGTHS_NM)
    manifest = {'format_version': 2, 'data_root': str(data_root.resolve()), 'bands': bands, 'split_strategy': 'official BigEarthNet-S2 V2 split from metadata.parquet', 'split_counts': requested, 'selection_seed': seed, 'patches': records}
    labels = {'format_version': 1, 'source': 'BigEarthNet V2 metadata.parquet', 'source_md5': file_md5(metadata_path), 'classes': list(BIGEARTHNET_V2_CLASSES), 'records': dict(sorted(label_records.items()))}
    summary = {'format_version': 1, 'source_rows': int(len(metadata)), 'clean_rows': int(len(clean)), 'excluded_previously_consumed_patch_ids': len(excluded_patch_ids), 'eligible_rows': int(len(eligible)), 'official_split_counts': {str(key): int(value) for (key, value) in clean['split'].value_counts().items()}, 'selected_counts': requested, 'selected_class_counts': coverage, 'archive_member_count': len(members), 'selection_seed': seed}
    return (manifest, labels, members, summary)
