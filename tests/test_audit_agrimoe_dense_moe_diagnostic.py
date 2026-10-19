import pytest

from scripts.audit_agrimoe_dense_moe_diagnostic import paired_rows


def test_historical_answer_f1_adapter_preserves_identity_and_strata():
    row = {'id_sha256': 'abc', 'dataset': 'd', 'task': 2, 'numeric_f1': .5}
    assert paired_rows({'records': [row]}) == [{'sample_id': 'abc', 'dataset': 'd', 'task_category': '2', 'token_f1': .5}]
    with pytest.raises(ValueError, match='duplicate'):
        paired_rows({'records': [row, row]})
