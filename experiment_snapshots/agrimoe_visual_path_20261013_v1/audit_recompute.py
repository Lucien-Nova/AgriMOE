"""CPU independent metrics/bootstrap/visual-path evidence audit, after joint seal."""
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import torch
from agrimoe.trainers.vision_language_trainer import answer_token_f1, normalized_exact_match

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent
ARMS = ('correct', 'zero_visual', 'wrong_visual')
def read(p): return json.loads(Path(p).read_text())
def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def checked(spec):
    p = Path(spec['path'])
    if not p.is_absolute(): p = ROOT / p
    assert digest(p) == spec['sha256'], str(p)
    return p
assert read(OUT/'pipeline_status.json')['phase'] == 'COMPLETE'
assert (OUT/'exit_code').read_text().strip() == '0'
c = read(OUT/'registration.json')
for spec in c['code'].values(): checked(spec)
seal = read(OUT/'prediction_seal.json')
assert seal['sealed_before_scoring'] is True
assert seal['registration_sha256'] == digest(OUT/'registration.json')
for n,h in seal['artifacts'].items(): assert digest(OUT/n) == h,n
result = read(OUT/'result.json')
assert result['status'] == 'COMPLETE' and result['optimizer_updates'] == 0
assert result['scope'] == c['scope'] and result['scope']['promote'] is False
prepared = read(OUT/'prepare.json')
assert len(prepared['donors']) == 256
assert len({r['donor_index'] for r in prepared['donors']}) == 256
for r in prepared['donors']:
    assert r['sample_id'] != r['donor_id'] and r['visual_sha256'] != r['donor_visual_sha256']
    donor = prepared['donors'][r['donor_index']]
    assert r['pair_id'] != donor['pair_id'] and r['modality'] == donor['modality']
    assert r['sample_id'].split('::')[0] == donor['sample_id'].split('::')[0]
rows = {}
for arm in ARMS:
    raw = read(OUT/f'{arm}.predictions.json')
    ids = [r['sample_id'] for r in raw['rows']]
    assert len(ids) == len(set(ids)) == 256
    assert hashlib.sha256('\n'.join(ids).encode()).hexdigest() == raw['ordered_id_hash'] == prepared['cohort_id_sha256']
    scored = read(OUT/f'{arm}.scored.json')
    assert len(scored) == 256
    for a,b in zip(raw['rows'],scored):
        assert all(a[k] == b[k] for k in ('sample_id','task','prediction'))
        assert math.isclose(b['token_f1'],answer_token_f1(b['prediction'],b['reference']),abs_tol=1e-12)
    rows[arm] = scored
    groups = defaultdict(list)
    for r in scored:
        groups[r['task']].append((answer_token_f1(r['prediction'],r['reference']),normalized_exact_match(r['prediction'],r['reference'])))
    flat = [v for vals in groups.values() for v in vals]
    independently = {'count':256,'micro_token_f1':sum(x for x,y in flat)/256,'micro_exact_match':sum(y for x,y in flat)/256,
                     'macro_dataset_task_token_f1':sum(sum(x for x,y in vs)/len(vs) for vs in groups.values())/len(groups),
                     'macro_dataset_task_exact_match':sum(sum(y for x,y in vs)/len(vs) for vs in groups.values())/len(groups)}
    for key,val in independently.items(): assert math.isclose(val,result['metrics'][arm][key],abs_tol=1e-12),key
bootstrap_verified = {}
for arm in ARMS[1:]:
    pairs = defaultdict(list)
    for a,b in zip(rows[arm],rows['correct']):
        assert all(a[k] == b[k] for k in ('sample_id','task','reference'))
        pairs[a['task']].append((answer_token_f1(a['prediction'],a['reference']),answer_token_f1(b['prediction'],b['reference'])))
    def gain(groups):return sum(sum(y-x for x,y in vs)/len(vs) for vs in groups.values())/len(groups)
    rng = random.Random(20261013)
    boot = sorted(gain({task:[vs[rng.randrange(len(vs))] for _ in vs] for task,vs in pairs.items()}) for _ in range(2000))
    independently = {'gain':gain(pairs),'ci_lower':boot[49],'ci_upper':boot[1950]}
    registered = result['comparisons']['correct_minus_'+arm]['paired_macro_token_f1']
    for key,val in independently.items():assert math.isclose(val,registered[key],abs_tol=1e-12),key
    bootstrap_verified[arm] = independently
prior = read(checked(c['contract_registration']))
for spec in prior['artifacts'].values():checked(spec)
old = read(checked(prior['artifacts']['source_registration']))
base = read(checked(prior['artifacts']['baseline_predictions']))['rows']
assert [{k:r[k] for k in ('sample_id','task','prediction')} for r in rows['correct']] == base
assert result['baseline_predictions_reproduced'] is True
protected = read(checked(old['inputs']['protected_assets_manifest']))['assets']
assert len(protected) == 9
for spec in protected:checked(spec)
manifest = read(checked(prior['artifacts']['prior_evidence_manifest']))['artifacts']
assert len(manifest) == 20
for spec in manifest:checked(spec)
# Use saved tensors only; no model/cache or reference-conditioned forward.
probes = torch.load(OUT/'visual_path_probes.pt',map_location='cpu',weights_only=False)
for arm in ARMS:
    assert len(probes[arm]['features']) == len(probes[arm]['means']) == len(probes[arm]['prefix_stats']) == 256
    assert probes[arm]['logprobs'].shape[0] == 256 and torch.isfinite(probes[arm]['logprobs']).all()
    for key,stats in result['prefix_stats'][arm].items():
        vals = torch.tensor([r[key] for r in probes[arm]['prefix_stats']],dtype=torch.float64)
        independent={'mean':float(vals.mean()),'median':float(vals.median()),'min':float(vals.min()),'max':float(vals.max())}
        for label,val in independent.items():assert math.isclose(val,stats[label],abs_tol=1e-10)
for arm in ARMS[1:]:
    js = []
    for p,q in zip(probes['correct']['logprobs'],probes[arm]['logprobs']):
        p,q=p.double().softmax(-1),q.double().softmax(-1)
        m=(p+q)*.5
        v=.5*((p*torch.where(p>0,(p/m).log(),0)).sum()+(q*torch.where(q>0,(q/m).log(),0)).sum())
        js.append(max(0.,float(v)))
    assert math.isclose(sum(js)/len(js),result['sensitivity'][arm]['unprocessed_next_token_js_nats']['mean'],abs_tol=1e-9)
    for stage in ('query_tokens','projected_queries','decoder_prefix'):
        rel=[]
        for a,b in zip(probes['correct']['features'],probes[arm]['features']):
            x,y=a[stage].double(),b[stage].double()
            assert x.shape==y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
            rel.append(float((x-y).norm())/max(float(x.norm()),1e-12))
        assert math.isclose(sum(rel)/len(rel),result['sensitivity'][arm]['slot_distances'][stage]['rel_l2']['mean'],abs_tol=1e-9)
audit={'status':'AUDIT_PASS','optimizer_updates':0,'three_arms_each_count':256,'joint_seal_verified':True,
       'metrics_independently_recomputed':True,'bootstrap_independently_recomputed':bootstrap_verified,
       'next_token_js_and_query_slot_distance_recomputed':True,'baseline_predictions_reproduced':True,
       'protected_assets_verified':9,'prior_evidence_artifacts_verified':20,
       'formal_test_used':False,'native_references_read':False}
with (OUT/'completion_audit.json').open('x') as f:json.dump(audit,f,indent=2);f.write('\n')
print(json.dumps(audit,indent=2))
