"""No-concept batch-one sample selection must use only public metadata."""

from copy import deepcopy

import pytest

from scripts.diagnose_track_b_batch1_no_concept_gpu5 import select_no_concept


def test_select_public_no_concept_rows_ignores_reference():
    rows = [
        {
            "sample_id": str(i),
            "image_sha256": f"{i:064x}",
            "oracle_crop": [] if i < 18 else ["tomato"],
            "oracle_disease": [],
            "reference": "secret",
        }
        for i in range(72)
    ]
    original = select_no_concept(rows)
    changed = deepcopy(rows)
    for row in changed:
        row["reference"] = "other"
    assert [r["sample_id"] for r in original] == [
        r["sample_id"] for r in select_no_concept(changed)
    ]
    changed[0]["image_sha256"] = changed[1]["image_sha256"]
    with pytest.raises(ValueError, match="unique"):
        select_no_concept(changed)
