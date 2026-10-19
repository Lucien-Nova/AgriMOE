import pytest

from scripts.verify_agrimoe_diagnostics import gate, independently_bootstrap, pair_identity


def test_scientific_gate_is_not_loss_only():
    assert not gate({'language_loss': 2.}, {'language_loss': .5, 'token_f1': .6})['passed']
    assert gate({'language_loss': 2.}, {'language_loss': .5, 'token_f1': .9})['passed']


def test_independent_macro_bootstrap_and_identity_guard():
    good = [{'sample_id': str(i), 'dataset': 'd', 'task_category': str(i % 2), 'token_f1': 1.} for i in range(4)]
    bad = [dict(row, token_f1=0.) for row in good]
    difference, ci = independently_bootstrap(good, bad, repeats=100)
    assert difference == 1. and ci == [1., 1.]
    with pytest.raises(ValueError, match='duplicate'):
        independently_bootstrap(good + good, bad + bad, repeats=100)


def test_missing_pair_id_uses_registered_sample_identity_fallback():
    from types import SimpleNamespace
    left = SimpleNamespace(stage2=SimpleNamespace(sample_id='a', pair_id=None))
    right = SimpleNamespace(stage2=SimpleNamespace(sample_id='b', pair_id=None))
    assert pair_identity(left) != pair_identity(right)
    left.stage2.pair_id = 'image-group'
    assert pair_identity(left) == 'image-group'
