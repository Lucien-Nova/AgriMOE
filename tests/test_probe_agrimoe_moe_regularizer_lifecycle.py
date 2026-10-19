import pytest

from scripts.probe_agrimoe_moe_regularizer_lifecycle import probe


def test_original_regularizer_lifecycle_defect_is_reproduced_without_updates():
    result = probe()
    assert result['inside_context_regularizer'] == pytest.approx(.023)
    assert result['after_context_regularizer'] == 0.
    assert result['bridge_reads_regularizer_after_route_exit']
    assert result['context_cleared_on_exit']
    assert result['optimizer_updates'] == result['data_records_read'] == result['gpu_forwards'] == 0
