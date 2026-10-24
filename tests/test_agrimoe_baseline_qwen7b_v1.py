from pathlib import Path
import json


def test_qwen7b_registration_is_fixed_subset_and_gpu4():
    c=json.loads(Path('configs/development/agrimoe_baseline_qwen7b_20261024_v1.json').read_text())
    assert c['status']=='AGRIMOE_NATIVE_BASELINE_QWEN7B_REGISTERED'
    assert c['sample_count']==192 and c['gpu_uuid']=='GPU-a680361b-b871-e0f3-0e03-2e317749d1b6'
    assert len(c['models']['qwen2_5_vl_7b_instruct']['identity_files'])==15
    assert c['claims']['independent_confirmation'] is False


def test_qwen7b_runner_enforces_minimum_generation_length():
    s=Path('scripts/run_agrimoe_baseline_qwen7b_v1.py').read_text()
    assert 'generation_config.min_new_tokens = 2' in s
    assert 'MODELS = ("qwen2_5_vl_7b_instruct",)' in s
