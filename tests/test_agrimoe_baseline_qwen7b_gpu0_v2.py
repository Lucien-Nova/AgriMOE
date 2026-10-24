from pathlib import Path
import json

def test_gpu0_trial_is_new_and_same_fixed_subset():
 c=json.loads(Path('configs/development/agrimoe_baseline_qwen7b_gpu0_20261024_v2.json').read_text())
 assert c['experiment_id']=='agrimoe_native_baseline_qwen7b_gpu0_20261024_v2'
 assert c['sample_count']==192 and c['gpu_uuid']=='GPU-cda6fe81-63da-c256-362d-226bd355b6e1'
 assert c['requests']['sha256']=='60708fc0421920be33984375ec53ed68f9446346c5e0b1a626375a5ca1c37d7e'
 assert c['claims']['resource_change'].startswith('New registered GPU0')
