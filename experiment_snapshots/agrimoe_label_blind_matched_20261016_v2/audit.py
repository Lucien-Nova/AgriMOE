"""CPU-only recomputation of sealed matched diagnostic; no model construction."""
from pathlib import Path
import importlib.util
import math
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('audit_matched',HERE/'run_matched.py')
r=importlib.util.module_from_spec(sp);sp.loader.exec_module(r)
tiny=r.load_tiny()
read=lambda n:tiny.read(HERE/n)

def main():
    config=read('config.json')
    prepared,_,prior,source,_=r.snapshot(config,HERE/'config.json')
    r.require(prepared==read('prepare.json'),'snapshot changed')
    seal=read('measurement_seal.json')
    r.require(seal['sealed_before_summary'] is True,'missing seal')
    for name,digest in seal['artifacts'].items():
        r.require(tiny.sha(HERE/name)==digest,'sealed artifact changed: '+name)
    records=prepared['selection']['records']
    scores,gens=read('candidate_scores.json'),read('generations.json')
    result=read('result.json');hist=read('history.json');audits=read('state_audit.json')
    r.require(result['status']=='COMPLETE' and result['promote'] is False,'not complete')
    r.require(result['scope']==r.SCOPE,'scope changed')
    r.require(read('actual_budget.json')==result['actual']==r.BUDGET,'budget differs')
    before=tiny.summary(scores['before'],gens['before'],records,prior)
    r.require(result['before']==before,'before summary differs')
    parent=prior.cpu.load_small_checkpoint(prior.cpu.checked(source['banks']['parent']))['trainable_model']
    for arm in r.ARMS:
        rows=hist[arm];a=audits[arm]
        r.require([x['update'] for x in rows]==list(range(1,33)),'updates differ')
        r.require(all(math.isfinite(x['loss']) and math.isfinite(x['grad_norm']) and x['grad_norm']>0 for x in rows),'invalid history')
        r.require(all(a[k] is True for k in ('finite','active_changed','frozen_invariant','exact_budget')),'state audit failed')
        r.require(a['frozen_before']==a['frozen_after'] and a['active_before']!=a['active_after'],'fingerprints differ')
        after=tiny.summary(scores[arm],gens[arm],records,prior)
        r.require(result['arms'][arm]['after']==after,'after differs')
        r.require(result['arms'][arm]['diagnostic_gate']==r.gate(after,before,a),'gate differs')
        import torch
        checkpoint=torch.load(HERE/(arm+'.pt'),map_location='cpu',weights_only=False)
        state=checkpoint['trainable_model'];active=checkpoint['active_names']
        r.require(active==a['active_names'] and set(state)==set(parent),'checkpoint keys differ')
        r.require(all(bool(torch.isfinite(v).all()) for v in state.values()),'nonfinite checkpoint')
        r.require(all(torch.equal(v,parent[n]) for n,v in state.items() if n not in active),'frozen bank changed')
        r.require(any(not torch.equal(state[n],parent[n]) for n in active),'active bank unchanged')
    contract=read('input_contract_audit.json')
    r.require(contract['identical_non_concept_fields'] and contract['same_questions'] and contract['same_answers'],'input mismatch')
    r.require(all(x==0 for x in contract['blind_observed_concepts']) and all(x>0 for x in contract['gt_observed_concepts']),'concept masking failed')
    tiny.write(HERE/'completion_audit.json',{'status':'AUDIT_PASS','sealed_artifacts_verified':len(seal['artifacts']),
               'summary_recomputed':True,'checkpoints_verified':True,'scope':r.SCOPE})
    excluded={'status.json','history_partial.json','run.log','audit.log','exit_code.txt','audit_exit_code.txt','run_started.lock','evidence_manifest.json'}
    artifacts=[{'path':str(p.relative_to(r.ROOT)),'sha256':tiny.sha(p)} for p in sorted(HERE.iterdir()) if p.is_file() and p.name not in excluded]
    tiny.write(HERE/'evidence_manifest.json',{'artifacts':artifacts,'status':'AUDIT_PASS'})
    print('AUDIT_PASS',len(artifacts),flush=True)

if __name__=='__main__':main()
