from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageEnhance

from scripts.audit_uft_r2s_w24_perceptual_overlap import (
    EXPECTED_STATUS,
    RETRY_STATUS,
    BKTree,
    apply_engineering_retry,
    find_candidates,
    hamming_distance,
    hash_image_bytes,
    load_formal_identities,
    load_training_identities,
    perceptual_hash,
    summarize_candidates,
)


def test_bk_tree_matches_exhaustive_hamming_search() -> None:
    values = [0x0, 0x1, 0x3, 0xF0, 0xFFFF, 0x10001]
    tree = BKTree()
    for position, value in enumerate(values):
        tree.add(value, position)

    observed = tree.query(0x2, 2)
    expected = sorted(
        (hamming_distance(0x2, value), position)
        for position, value in enumerate(values)
        if hamming_distance(0x2, value) <= 2
    )

    assert observed == expected


def test_perceptual_hash_is_stable_under_small_brightness_change() -> None:
    values = np.random.default_rng(7).integers(32, 192, size=(64, 64), dtype=np.uint8)
    image = Image.fromarray(values, mode="L")
    brighter = ImageEnhance.Brightness(image).enhance(1.03)

    assert hamming_distance(perceptual_hash(image), perceptual_hash(brighter)) <= 2


def test_hash_image_bytes_matches_retained_decoder_for_truncated_png() -> None:
    stream = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(stream, format="PNG")
    truncated = stream.getvalue()[:-24]

    content_sha, image_hash = hash_image_bytes(truncated, hash_size=8, scale=4)

    assert len(content_sha) == 64
    assert 0 <= image_hash < 2**64


def test_training_identity_loader_accepts_only_train(tmp_path: Path) -> None:
    manifest = tmp_path / "development.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset": "CDDM",
                "partition": "development",
                "source_files": {},
                "records": [],
            }
        )
    )

    with pytest.raises(ValueError, match="not Train"):
        load_training_identities([manifest])


def test_formal_identity_loader_deduplicates_images_by_sha(tmp_path: Path) -> None:
    image_path = tmp_path / "image.png"
    alias_path = tmp_path / "alias.png"
    manifest = tmp_path / "agmmu.json"
    image = {
        "index": 0,
        "path": str(image_path),
        "sha256": "a" * 64,
    }
    manifest.write_text(
        json.dumps(
            {
                "dataset": "AgMMU",
                "split": "filtered_eval",
                "role": "independent_test_candidate",
                "records": [
                    {"sample_id": "one", "images": [image]},
                    {
                        "sample_id": "two",
                        "images": [{**image, "path": str(alias_path)}],
                    },
                ],
            }
        )
    )

    identities = load_formal_identities([manifest])

    assert len(identities) == 1
    assert identities[0].dataset == "AgMMU"
    assert identities[0].expected_sha256 == "a" * 64
    assert identities[0].path == str(alias_path)
    assert identities[0].alias_paths == (str(image_path),)


def test_candidate_search_reports_exact_and_perceptual_pairs() -> None:
    training = [
        {
            "dataset": "AgroInstruct",
            "split": "train",
            "image_id": "train",
            "locator": "train.png",
            "sha256": "same",
            "phash": "0000000000000000",
            "phash_integer": 0,
        }
    ]
    formal = [
        {
            "dataset": "AgMMU",
            "split": "filtered_eval",
            "image_id": "formal-exact",
            "locator": "exact.png",
            "sha256": "same",
            "phash": "0000000000000000",
            "phash_integer": 0,
        },
        {
            "dataset": "AgroMind",
            "split": "AS",
            "image_id": "formal-near",
            "locator": "near.png",
            "sha256": "different",
            "phash": "0000000000000003",
            "phash_integer": 3,
        },
    ]

    candidates = find_candidates(training, formal, radius=2)
    summary = summarize_candidates(candidates)

    assert [row["hamming_distance"] for row in candidates] == [0, 2]
    assert [row["exact_sha256_match"] for row in candidates] == [True, False]
    assert summary == {
        "candidate_pair_count": 2,
        "exact_sha256_pair_count": 1,
        "candidate_pair_count_by_formal_dataset": {"AgMMU": 1, "AgroMind": 1},
        "requires_manual_review": True,
    }


def test_engineering_retry_changes_only_implementation_and_output() -> None:
    parent = {
        "status": EXPECTED_STATUS,
        "artifacts": {"frozen": "identity"},
        "algorithm": {"maximum_hamming_distance": 6},
        "implementation_sha256": {"runner": "old"},
        "execution": {"output": "old.json"},
    }
    retry = {
        "status": RETRY_STATUS,
        "implementation_sha256": {"runner": "new"},
        "execution": {"output": "new.json"},
        "engineering_retry": {"reason": "duplicate SHA aliases"},
    }

    effective = apply_engineering_retry(parent, retry)

    assert effective["artifacts"] == parent["artifacts"]
    assert effective["algorithm"] == parent["algorithm"]
    assert effective["implementation_sha256"] == {"runner": "new"}
    assert effective["execution"] == {"output": "new.json"}
