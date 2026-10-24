from pathlib import Path
import json


def test_baseline_runner_is_reference_free_and_sets_minimum_generation_length():
    text = Path('scripts/run_agrimoe_baseline_development_v1.py').read_text()
    assert 'adapter.model.generation_config.min_new_tokens = 2' in text
    assert 'reference_passed_to_model' not in text[text.index('def model_input'):text.index('def load_adapter')]


def test_qwen3b_baseline_registration_is_development_only_and_gpu4_bound():
    config = json.loads(Path('configs/development/agrimoe_baseline_qwen3b_20261024_v1.json').read_text())
    assert config['status'] == 'AGRIMOE_NATIVE_BASELINE_DEVELOPMENT_REGISTERED'
    assert config['sample_count'] == 4683
    assert config['test_allowed'] is False and config['holdout_allowed'] is False
    assert config['gpu_uuid'] == 'GPU-a680361b-b871-e0f3-0e03-2e317749d1b6'
    assert config['claims']['independent_confirmation'] is False
    assert config['claims']['min_new_tokens'] == 2
