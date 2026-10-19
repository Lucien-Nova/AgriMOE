from scripts import run_rsgpt_parallel_gpu245_resume_v2 as module


def test_gpu4_uuid_is_the_physical_uuid():
    assert module.GPU_UUIDS["shard1"] == "GPU-a680361b-b871-e0f3-0e03-2e317749d1b6"


def test_ranges_remain_contiguous_after_uuid_repair():
    ranges = list(module.EXPECTED_RANGES.values())
    assert ranges[0][0] == 70597
    assert ranges[-1][1] == 120902
    assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))
    assert module.V1_CONFIG_SHA256 == "c06e7170d74fa2070f6641861385f540d02d1555f52671b9c5a7ae288cba2402"
