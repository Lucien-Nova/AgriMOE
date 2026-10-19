import copy
import json
import pytest
from scripts import prepare_agrimoe_replay_protected_pilot as pack


def config():
    return json.loads(pack.DEFAULT_CONFIG.read_text())


def test_registration():
    pack.validate_config(config())


@pytest.mark.parametrize('change', ['budget', 'mixture', 'boundary', 'seed', 'task'])
def test_drift_rejected(change):
    value = copy.deepcopy(config())
    if change == 'budget':
        value['training']['updates_per_arm'] = 65
    elif change == 'mixture':
        value['mixtures'][pack.ARMS[0]]['CDDM'] = 4095
    elif change == 'boundary':
        value['data_boundary']['formal_test_forwards'] = 1
    elif change == 'seed':
        value['seed'] = 0
    else:
        value['training']['task_id_policy'] = 'alias'
    with pytest.raises(ValueError):
        pack.validate_config(value)


def test_replay_exact_exposure_and_rank_balance():
    original = list(range(4096))
    new = list(range(4096, 8192))
    control = pack.interleave_slots(original, original)
    expanded = pack.interleave_slots(original, new)
    assert control[::2] == expanded[::2] == original
    assert control[1::2] == original
    assert expanded[1::2] == new
    assert len(set(control)) == 4096
    assert len(set(expanded)) == 8192
    for rank in (0, 1):
        rows = [expanded[start + rank * 2:start + rank * 2 + 2]
                for start in range(0, 8192, 4)]
        assert all(pair[0] < 4096 <= pair[1] for pair in rows)


def test_slot_length_rejected():
    with pytest.raises(ValueError):
        pack.interleave_slots([1], [2])
