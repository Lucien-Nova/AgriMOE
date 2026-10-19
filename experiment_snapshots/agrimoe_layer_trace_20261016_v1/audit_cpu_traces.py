"""Independent arithmetic and seals audit, zero model forwards."""
import hashlib
import json
import math
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OTHER=ROOT/'outputs/agrimoe_condition_contract_20261016_v1'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text())


def check(stored,a,b,mask):
    a,b=a[mask].double().ravel(),b[mask].double().ravel()
    aa=float(torch.dot(a,a));bb=float(torch.dot(b,b));dd=float(torch.dot(a-b,a-b))
    vals={'relative_l2':math.sqrt(dd/aa),'cosine':float(torch.dot(a,b))/max(math.sqrt(aa*bb),1e-16),
          'rms_delta':math.sqrt(dd/len(a)),'reference_rms':math.sqrt(aa/len(a))}
    for k,v in vals.items():assert math.isclose(stored[k],v,rel_tol=1e-10,abs_tol=1e-10),(k,stored[k],v)


def validate_seal(p):
    seal=read(p/'measurement_seal.json');assert seal['sealed_before_summary'] is True
    for n,d in seal['artifacts'].items():assert sha(p/n)==d,n


def write(p,obj):
    with p.open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    assert not torch.cuda.is_available()
    validate_seal(HERE);validate_seal(OTHER)
    for p,d in read(HERE/'registration.json')['inputs'].items():assert sha(p)==d,p
    for p,d in read(OTHER/'registration.json')['input_sha256'].items():assert sha(p)==d,p
    a=torch.load(HERE/'layer_tensors.pt',map_location='cpu',weights_only=False)
    r=read(HERE/'result.json');checks=0
    for bank,conds in r['interventions'].items():
        for cond,rows in conds.items():
            for i,row in enumerate(rows):
                x,y=a[bank]['correct'][i],a[bank][cond][i]
                for stage,stored in row['stages'].items():
                    mask=x['visual_mask' if stage in ('input','visual_projection') else 'query_mask']
                    check(stored,x['stages'][stage],y['stages'][stage],mask);checks+=1
    b=torch.load(OTHER/'raw.pt',map_location='cpu',weights_only=False)
    q=read(OTHER/'result.json')
    for cond,rows in q['label_and_visual_interventions'].items():
        for i,stored in enumerate(rows):
            x,y=b['gt_correct'][i],b[cond][i];check(stored,x['prefix'],y['prefix'],x['query_mask']);checks+=1
    for i,row in enumerate(q['train_vs_blind']):
        x,y=b['gt_correct'][i],b['blind_correct_reused'][i]
        assert row['train_valid_queries']==int(x['query_mask'].sum())==32
        assert row['inference_valid_queries']==int(y['query_mask'].sum())==24
        check(row['shared_base_prefix_change'],x['prefix'],y['stages']['language_prefix'],y['query_mask']);checks+=1
    for stage,rows in q['visual_projector_steps'].items():
        for i,stored in enumerate(rows):
            x,y=b['gt_correct'][i],b['gt_wrong_visual'][i]
            check(stored,x['visual_stages'][stage],y['visual_stages'][stage],x['visual_mask']);checks+=1
    assert read(HERE/'state_audit.json')['actual_budget']['stage2_sample_forwards']==24
    assert read(OTHER/'state_audit.json')['actual_budget']['new_stage2_sample_forwards']==12
    for p in (HERE,OTHER):
        write(p/'completion_audit.json',{'status':'CPU_ARITHMETIC_AND_SEAL_PASS',
            'verification_model_forwards':0,'recomputed_tensor_comparisons_total':checks,
            'promote':False,'performance_fix_validated':False,'audit_sha256':sha(__file__)})
    print('CPU_ARITHMETIC_AND_SEAL_PASS',checks)


if __name__=='__main__':main()
