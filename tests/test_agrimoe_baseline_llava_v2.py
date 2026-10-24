from pathlib import Path
import json

def test_llava_v2_sanitizes_only_duplicate_legacy_marker():
 s=Path('scripts/run_agrimoe_baseline_llava_v2.py').read_text()
 assert 'prompt.user.replace("<image>", "")' in s
 assert 'replace(prompt, user=' in s

def test_llava_v2_is_new_last_trial_on_same_subset():
 c=json.loads(Path('configs/development/agrimoe_baseline_llava_20261024_v2.json').read_text())
 assert c['status']=='AGRIMOE_NATIVE_BASELINE_LLAVA_V2_REGISTERED'
 assert c['experiment_id']=='agrimoe_native_baseline_llava_20261024_v2'
 assert c['sample_count']==192 and c['claims']['independent_confirmation'] is False
