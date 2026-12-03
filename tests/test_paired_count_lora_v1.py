import numpy as np

from scripts.agrimoe_paired_count_lora_v1 import count_regions, select_pairs


def test_size_and_centroid_count_are_distinct():
    mask = np.zeros((100, 100), dtype=bool)
    mask[5:20, 5:20] = True
    mask[25:35, 5:15] = True
    mask[70:85, 70:85] = True
    mask[95, 95] = True
    assert count_regions(mask) == {"size": 2, "grid": 2}
    mask[25:35, 5:15] = False
    assert count_regions(mask) == {"size": 2, "grid": 1}
    assert count_regions(np.zeros_like(mask)) == {"size": 0, "grid": 0}


def test_pairs_have_different_counts_fields_and_image_hashes():
    rows = [
        dict(stem=str(i), field=str(i), count=count, sha256=str(i))
        for i, count in enumerate((0, 1, 1, 2))
    ]
    pairs = select_pairs(rows, 2)
    assert pairs == select_pairs(rows[::-1], 2)
    assert {tuple(sorted(r["count"] for r in p)) for p in pairs} == {(0, 1), (1, 2)}
    assert all(a["field"] != b["field"] for a, b in pairs)
    assert len({r["sha256"] for pair in pairs for r in pair}) == 4
