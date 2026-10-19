from __future__ import annotations

from scripts.train_stage3_revision1_formal import data_order_sha256


def test_data_order_hash_is_repeatable_and_seed_specific() -> None:
    sample_ids = [f"sample-{index}" for index in range(20)]

    first = data_order_sha256(sample_ids, seed=10, epochs=3)
    repeated = data_order_sha256(sample_ids, seed=10, epochs=3)
    different = data_order_sha256(sample_ids, seed=11, epochs=3)

    assert first == repeated
    assert first != different
