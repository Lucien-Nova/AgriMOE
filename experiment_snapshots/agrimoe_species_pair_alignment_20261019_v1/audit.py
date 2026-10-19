"""CPU-only recomputation of sealed pair training; no model construction."""
from pathlib import Path
import importlib.util
import math
import torch
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('species_pair_audit',HERE/'run_pair.py');r=importlib.util.module_from_spec(sp);sp.loader.exec_module(r)
tiny=r.prior_trace().matched().load_tiny()
read=lambda n:tiny.read(HERE/n)

def softplus(x):return max(x,0)+math.log1p(math.exp(-abs(x)))

def main():
    prepared,_,prior,_,_=r.snapshot(read('config.json'),HERE/'config.json')
    r.require(prepared==read('prepare.json'),'snapshot differs')
    seal=read('measurement_seal.json');r.require(seal['sealed_before_summary'] is True,'missing seal')
    for n,d in seal['artifacts'].items():r.require(tiny.sha(HERE/n)==d,'seal differs: '+n)
    result=read('result.json');history=read('history.json');audits=read('state_audit.json')
    r.require(result['status']=='COMPLETE' and result['promote'] is False and result['scope']==r.SCOPE,'scope/status differs')
    r.require(read('actual_budget.json')==r.BUDGET==result['actual'],'budget differs')
    scores=read('candidate_scores.json');gens=read('generations.json');paired=read('paired_scores.json')
    rec=prepared['selection']['records']
    r.require(tiny.summary(scores['before'],gens['before'],rec,prior)==result['before'],'before differs')
    initial=torch.load(r.prior_trace().matched().HERE/'label_blind.pt',map_location='cpu',weights_only=False)['trainable_model']
    for arm in r.ARMS:
        rows=history[arm];a=audits[arm]
        r.require([x['update'] for x in rows]==list(range(1,33)),'updates differ')
        for row in rows:
            r.require(math.isfinite(row['grad_norm']) and row['grad_norm']>0 and len(row['pairs'])==2,'invalid history')
            for micro in row['pairs']:
                x=micro['matrix'];ce=(x[0][0]+x[1][1])/2
                left=x[0][1]-x[0][0];right=x[1][1]-x[1][0]
                absolute=(softplus(1-left)+softplus(1+right))/2;interaction=softplus(1-(left-right))
                expected=ce if arm=='crop_ce' else ce+.5*absolute+.5*interaction
                for k,v in {'ce':ce,'absolute':absolute,'interaction':interaction,'left_margin':left,'right_margin':right,'interaction_margin':left-right,'loss':expected}.items():
                    r.require(math.isclose(micro[k],v,rel_tol=2e-5,abs_tol=2e-5),'objective differs: '+k)
            r.require(row['loss']==sum(m['loss'] for m in row['pairs'])/2,'update mean differs')
        r.require(all(a[k] is True for k in ('finite','active_changed','frozen_invariant','exact_budget')),'state audit failed')
        r.require(a['frozen_before']==a['frozen_after'] and a['active_before']!=a['active_after'],'state fingerprints differ')
        ck=torch.load(HERE/(arm+'.pt'),map_location='cpu',weights_only=False);state=ck['trainable_model'];active=ck['active_names']
        r.require(set(state)==set(initial) and active==a['active_names'],'bank keys differ')
        r.require(all(bool(torch.isfinite(v).all()) for v in state.values()),'nonfinite bank')
        r.require(all(torch.equal(v,initial[n]) for n,v in state.items() if n not in active),'frozen bank differs')
        r.require(prior.cpu.tensor_fingerprint(state,active)==a['active_after'],'active fingerprint differs')
        r.require(tiny.summary(scores[arm],gens[arm],rec,prior)==result['arms'][arm]['after'],'after differs')
    for phase,conditions in paired.items():
        r.require({c:r.pair_metrics(rows) for c,rows in conditions.items()}==result['paired'][phase],'pair summary differs')
    expected=r.gate(result['arms']['species_pair']['after'],result['arms']['crop_ce']['after'],result['paired']['species_pair'],audits['species_pair'])
    r.require(expected==result['diagnostic_gate'],'gate differs')
    tiny.write(HERE/'completion_audit.json',{'status':'AUDIT_PASS','sealed_artifacts_verified':len(seal['artifacts']),
        'objectives_recomputed':128,'summary_recomputed':True,'checkpoints_verified':True,'promote':False})
    excluded={'status.json','history_partial.json','run.log','audit.log','exit_code.txt','audit_exit_code.txt','run_started.lock'}
    tiny.write(HERE/'evidence_manifest.json',{'artifacts':[{'path':str(p.relative_to(r.ROOT)),'sha256':tiny.sha(p)} for p in sorted(HERE.iterdir()) if p.is_file() and p.name not in excluded]})
    print('AUDIT_PASS',flush=True)

if __name__=='__main__':main()
