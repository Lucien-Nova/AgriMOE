from scripts.prepare_stage4_training_manifests import CandidateBuckets, item_partition


def make_record(question_id: str, image_key: str) -> dict:
    return {
        "question_id": question_id,
        "image_key": image_key,
        "task": "task",
    }


def test_candidate_buckets_select_deterministically_and_deduplicate_images() -> None:
    buckets = CandidateBuckets(oversample=4)
    for index in range(10):
        buckets.add(
            "train",
            "task",
            make_record(f"q{index}", f"image-{index // 2}"),
            budget=3,
        )

    first = buckets.select("train", "task", 3, unique_images=True)
    second = buckets.select("train", "task", 3, unique_images=True)

    assert [record["question_id"] for record in first] == [
        record["question_id"] for record in second
    ]
    assert len({record["image_key"] for record in first}) == 3


def test_item_partition_is_stable_and_exclusive() -> None:
    observed = item_partition(
        "fixed-image", train_fraction=0.9, development_fraction=0.05
    )

    assert observed in {"train", "development", "reserved_internal_test"}
    assert item_partition(
        "fixed-image", train_fraction=0.9, development_fraction=0.05
    ) == observed
