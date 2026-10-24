from pathlib import Path
import json

def test_llava_registration_uses_existing_native_components_and_fixed_subset():
 c=json.loads(Path('configs/development/agrimoe_baseline_llava_20261024_v1.json').read_text())
 assert c['status']=='AGRIMOE_NATIVE_BASELINE_LLAVA_REGISTERED'
 assert c['sample_count']==192 and c['gpu_uuid']=='GPU-cda6fe81-63da-c256-362d-226bd355b6e1'
 spec=c['models']['llava_v1_5_7b'];assert spec['source_root'] and spec['vision_tower_path']
 assert c['claims']['independent_confirmation'] is False

def test_llava_runner_dispatches_native_adapter_and_min_tokens():
 s=Path('scripts/run_agrimoe_baseline_llava_v1.py').read_text()
 assert 'if model_id == "llava_v1_5_7b"' in s
 assert 'generation_config.min_new_tokens = 2' in s
