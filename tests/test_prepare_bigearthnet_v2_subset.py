from pathlib import Path

import pandas as pd

from scripts.prepare_bigearthnet_v2_subset import archive_members, build_outputs


def _patch(index: int) -> str:
    return f"S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_{index:02d}_57"


def test_archive_members_match_nested_v2_layout() -> None:
    patch_id = _patch(26)

    members = archive_members(patch_id)

    assert len(members) == 12
    assert members[0] == (
        "BigEarthNet-S2/S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP/"
        f"{patch_id}/{patch_id}_B01.tif"
    )


def test_build_outputs_uses_official_splits_and_all_classes(tmp_path: Path) -> None:
    from agrimoe.data import BIGEARTHNET_V2_CLASSES

    rows = []
    for split in ("train", "validation", "test"):
        for index, class_name in enumerate(BIGEARTHNET_V2_CLASSES):
            rows.append(
                {
                    "patch_id": _patch(index + {"train": 0, "validation": 20, "test": 40}[split]),
                    "labels": [class_name],
                    "split": split,
                    "country": "Austria",
                    "contains_seasonal_snow": False,
                    "contains_cloud_or_shadow": False,
                }
            )
    metadata_path = tmp_path / "metadata.parquet"
    pd.DataFrame(rows).to_parquet(metadata_path)

    manifest, labels, members, summary = build_outputs(
        metadata_path,
        tmp_path / "images",
        {"train": 19, "val": 19, "test": 19},
        seed=7,
    )

    assert manifest["split_counts"] == {"train": 19, "val": 19, "test": 19}
    assert len(labels["records"]) == 57
    assert len(members) == 57 * 12
    assert all(value == 1 for value in summary["selected_class_counts"]["val"].values())


def test_build_outputs_excludes_previously_consumed_patch_ids(tmp_path: Path) -> None:
    rows = []
    for split, offset in (("train", 0), ("validation", 20), ("test", 40)):
        for index in range(3):
            rows.append(
                {
                    "patch_id": _patch(index + offset),
                    "labels": ["Arable land"],
                    "split": split,
                    "country": "Austria",
                    "contains_seasonal_snow": False,
                    "contains_cloud_or_shadow": False,
                }
            )
    metadata_path = tmp_path / "metadata.parquet"
    pd.DataFrame(rows).to_parquet(metadata_path)
    excluded = {_patch(0), _patch(20), _patch(40)}

    manifest, _, _, summary = build_outputs(
        metadata_path,
        tmp_path / "images",
        {"train": 1, "val": 1, "test": 1},
        seed=9,
        excluded_patch_ids=excluded,
    )

    assert not excluded.intersection(record["patch_id"] for record in manifest["patches"])
    assert summary["excluded_previously_consumed_patch_ids"] == 3
