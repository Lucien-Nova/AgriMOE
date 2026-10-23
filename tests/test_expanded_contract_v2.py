"""CPU registration checks for the prospective v2 integrity runner."""
from pathlib import Path
import json


def test_v2_runner_uses_post_activation_integrity_guard():
    text = Path('scripts/train_agrimoe_expanded_contract_v2.py').read_text()
    assert 'capture_arm_integrity(model, names)' in text
    assert 'assert_arm_integrity(model, arm_integrity)' in text
    assert "runtime_contract(model) == controls" not in text


def test_v2_binds_the_immutable_expanded_pack_and_new_output():
    config = json.loads(Path('configs/development/agrimoe_expanded_contract_20261023_v2.json').read_text())
    assert config['experiment_id'] == 'agrimoe_expanded_contract_20261023_v2'
    assert config['expanded_pack']['path'] == 'outputs/agrimoe_expanded_residual_pack_20261022_v1/pack.pt'
    assert config['output_dir'] == 'outputs/agrimoe_expanded_contract_20261023_v2'
    assert config['execution_enabled'] is True
