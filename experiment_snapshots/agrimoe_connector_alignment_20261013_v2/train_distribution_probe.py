"""Post-hoc Train-only public task/identity audit; no answers/forward/optimizer."""
import json
from collections import Counter
from pathlib import Path
from scripts.tune_agrimoe_connector_alignment_v1 import data
from scripts.audit_agrimoe_connector_alignment_v1 import read_json, checked
from scripts.tune_agrimoe_regularizer_lifecycle_v1 import _sample_id, _task_key

out=Path(__file__).resolve().parent
assert read_json(out/'completion_audit.json')['status']=='AUDIT_PASS'
c=read_json(out/'registration.json')
phase1=read_json(checked(c['visual_path_registration']))
prior=read_json(checked(phase1['contract_registration']))
old=read_json(checked(prior['artifacts']['source_registration']))
train,_=data(old)
assert [_sample_id(s) for s in train]==read_json(out/'prepare.json')['train_ids']
groups=[(_sample_id(s).split('::')[0],str(s.stage2.pair_id or _sample_id(s))) for s in train]
assert len(set(groups))==512
counts=Counter(_task_key(s) for s in train)
result={'scope':'Post-hoc public Train metadata only; not causal proof of regression',
        'model_forwards':0,'optimizer_updates':0,'references_used':False,
        'unique_visual_groups':len(set(groups)),'dataset_task_counts':dict(sorted(counts.items()))}
with (out/'train_task_distribution.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(result,indent=2))
