import pytest

from scripts.report_w35_prefix_v7_cpu import enrich


def test_cleanup_metadata_carried_to_renderer():
    cleanup = {
        "a": {
            "legacy_reference_cleared": True,
            "model_collected": True,
            "cuda_allocated_bytes": 0,
            "cuda_reserved_bytes": 0,
        }
    }
    assert (
        enrich({}, {"training_cleanup_observations": cleanup})["training_cleanup_observations"]
        == cleanup
    )


def test_missing_metadata_rejected():
    with pytest.raises(KeyError):
        enrich({}, {})
