import pytest
from scripts.prepare_agrimoe_expanded_residual_pack_v1 import select_unique


def select(buckets, quotas, **kwargs):
    return select_unique(buckets, quotas, lambda r: r[0], lambda r: r[1], **kwargs)


def test_round_robin_no_replacement_preserves_rare_class():
    buckets = {'source': {'rare': [('r', 'vr')], 'common': [(str(i), str(i)) for i in range(8)]}}
    a = select(buckets, {'source': 6})
    assert a == select(buckets, {'source': 6})
    assert ('r', 'vr') in a and len(a) == len(set(a)) == 6


@pytest.mark.parametrize('rows', [[('x', 'v'), ('y', 'v')], [('x', 'v'), ('x', 'different')]])
def test_no_duplicate_visual_or_identity_padding(rows):
    buckets = {'s': {'a': rows}}
    with pytest.raises(ValueError, match='Insufficient unique'):
        select(buckets, {'s': 2})


def test_exclusions_and_source_quotas():
    buckets = {'a': {1: [('a0', 'v0'), ('a1', 'v1'), ('a2', 'v2')]},
               'b': {1: [('b0', 'v0'), ('b1', 'v3'), ('b2', 'v4')]}}
    values = select(buckets, {'a': 1, 'b': 1}, excluded_ids={'a0'}, excluded_visuals={'v4'})
    assert len(values) == 2 and len({v for _, v in values}) == 2
    assert 'a0' not in {i for i, _ in values} and 'v4' not in {v for _, v in values}
