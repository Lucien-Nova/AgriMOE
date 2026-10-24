from pathlib import Path
import json


def test_subset_registration_is_fixed_and_reference_free():
    c=json.loads(Path('configs/development/agrimoe_baseline_qwen3b_subset_20261024_v2.json').read_text())
    assert c['sample_count']==192
    assert c['claims']['independent_confirmation'] is False
    assert c['claims']['subset_selection'].startswith('dataset/task round-robin')
    assert c['test_allowed'] is False and c['holdout_allowed'] is False


def test_subset_runner_rejects_non_192_cohort():
    s=Path('scripts/run_agrimoe_baseline_development_v2.py').read_text()
    assert 'if full_cohort and len(rows) != 192' in s
    assert 'adapter.model.generation_config.min_new_tokens = 2' in s
