#!/usr/bin/env python3
"""Screen weak disease-balanced losses with frozen 2:1 old-domain replay."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_torch_save,atomic_write_json,sha256_file
from scripts.train_select_uft_r2s_local_entity_probes import deterministic_inner_split,make_model,pair_mapping,predict,rank_metrics,score_configuration,train_pairs
from scripts.train_select_uft_r2s_plant_expansion import MODEL_SETTINGS,old_plant_partition,expansion_partition,concatenate_partitions

CANDIDATES=("w80_replay_ce","w81_replay_bal005","w82_replay_bal010")
def args():
 # All runtime inputs are hash-locked by the preregistration protocol.
 p=argparse.ArgumentParser();
 for n in ('protocol','local_cache','expansion_cache','concept_vocabulary','output_dir'): p.add_argument('--'+n.replace('_','-'),type=Path,required=True)
 p.add_argument('--protocol-sha256',required=True);p.add_argument('--seed',type=int,default=20260891);return p.parse_args()
def weights(name,data,old_fit,new_fit):
 """Keep the W7-effective 2:1 old-domain replay fixed for every candidate."""
 if name not in CANDIDATES: raise ValueError(name)
 w=torch.zeros(data['count'],dtype=torch.float64);w[old_fit]=2;w[new_fit]=1
 return w/w.sum()

def auxiliary_strength(name):
 return {CANDIDATES[0]:0.0,CANDIDATES[1]:0.05,CANDIDATES[2]:0.10}[name]

def score(model,data,ids,pairs,prior,vocab,protocol,device):
 """Evaluate one frozen Train-only validation domain."""
 o=predict(model,data,ids,int(protocol['evaluation']['batch_size']),device)
 return score_configuration(o,pairs,data,ids,prior,vocab,1.,0.,1.)
def main():
 a=args();
 if a.output_dir.exists(): raise FileExistsError(a.output_dir)
 if sha256_file(a.protocol)!=a.protocol_sha256: raise ValueError('protocol hash')
 pr=json.loads(a.protocol.read_text()); root=Path(__file__).resolve().parents[1]
 if pr.get('status')!='W8_TRAIN_ONLY_WEAK_BALANCE_SCREEN': raise ValueError('protocol status')
 if a.seed!=int(pr['seed']): raise ValueError('seed')
 if tuple(pr['candidates'])!=CANDIDATES: raise ValueError('candidate order')
 for n,p in {'local_cache':a.local_cache,'expansion_cache':a.expansion_cache,'concept_vocabulary':a.concept_vocabulary}.items():
  if sha256_file(p)!=pr['runtime_inputs'][n]['sha256']: raise ValueError(n)
 for p,h in pr['implementation_sha256'].items():
  if sha256_file(root/p)!=h: raise ValueError(p)
 cache=torch.load(a.local_cache,map_location='cpu',weights_only=False);v=ConceptVocabulary.load(a.concept_vocabulary)
 old=old_plant_partition(cache['partitions']['train']); exp,_=expansion_partition(torch.load(a.expansion_cache,map_location='cpu',weights_only=False),v); data=concatenate_partitions(old,exp)
 of,ov,_=deterministic_inner_split(old,.15,a.seed); valid=(old['crop_targets']>=0)&(old['disease_targets']>=0);of=of[valid[of]]
 ef,ev,_=deterministic_inner_split(exp,.15,a.seed);ef=ef+old['count'];ev=ev+old['count']
 observed_counts={'old_fit':len(of),'old_validation':len(ov),'new_fit':len(ef),'new_validation':len(ev)}
 if observed_counts!=pr['expected_counts']: raise ValueError(f'split counts: {observed_counts}')
 support=torch.cat((of,ef)); pairs,pt=pair_mapping(data['crop_targets'],data['disease_targets'],support); prior=train_pairs(data,support,v)
 counts=torch.bincount(data['disease_targets'][support],minlength=len(v.categories['disease'])).float().clamp_min(1); disease_weights=counts.rsqrt(); disease_weights=disease_weights/disease_weights.mean()
 device=torch.device('cuda');results={};states={}
 for ci,name in enumerate(CANDIDATES):
  torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed);m=make_model(MODEL_SETTINGS,data,v,len(pairs),pr,device);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);w=weights(name,data,of,ef);best=None;state=None;losses=[]
  for ep in range(20):
   # Every policy receives exactly 47 x 128 draws per epoch and 940 updates total.
   order=torch.multinomial(w,47*128,replacement=True,generator=torch.Generator().manual_seed(a.seed+ep*10003))
   for s in range(47):
    ix=order[s*128:(s+1)*128];o=m(data['projected_visual'][ix].float().to(device),data['visual_mask'][ix].to(device));pair=pt[ix].to(device)
    disease=data['disease_targets'][ix].to(device); standard=F.cross_entropy(o['disease_logits'],disease); balanced=F.cross_entropy(o['disease_logits'],disease,weight=disease_weights.to(device)); loss=F.cross_entropy(o['crop_logits'],data['crop_targets'][ix].to(device))+standard+auxiliary_strength(name)*balanced+.5*F.cross_entropy(o['pair_logits'],pair);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();losses.append(float(loss))
   old_s=score(m,data,ov,pairs,prior,v,pr,device);new_s=score(m,data,ev,pairs,prior,v,pr,device);agg={'epoch':ep+1,'old':old_s,'new':new_s,'worst_disease_top1':min(old_s['disease_top1'],new_s['disease_top1']),'mean_disease_macro_recall':(old_s['disease_macro_recall']+new_s['disease_macro_recall'])/2}
   # Select epochs by worst-domain disease accuracy, then mean long-tail recall.
   key=(-agg['worst_disease_top1'],-agg['mean_disease_macro_recall'],ep)
   if best is None or key<best[0]: best=(key,agg);state={k:x.detach().cpu() for k,x in m.state_dict().items()}
  results[name]={'best':best[1],'support':int((w>0).sum()),'old_probability':float(w[of].sum()),'steps':940,'mean_loss':float(np.mean(losses))};states[name]=state;print(name,best[1],flush=True)
 control=results[CANDIDATES[0]]['best'];eligible=[]
 for n in CANDIDATES[1:]:
  r=results[n]['best'];checks={'old_disease_drop':r['old']['disease_top1']>=control['old']['disease_top1']-.005,'worst_disease_gain':r['worst_disease_top1']>=control['worst_disease_top1']+.01,'mean_macro_recall_gain':r['mean_disease_macro_recall']>=control['mean_disease_macro_recall']+.01};r['checks']=checks
  if all(checks.values()):eligible.append(n)
 winner=max(eligible,key=lambda n:(results[n]['best']['worst_disease_top1'],results[n]['best']['mean_disease_macro_recall'])) if eligible else CANDIDATES[0]
 a.output_dir.mkdir(parents=True);ck=a.output_dir/'winner.pt';atomic_torch_save(ck,{'winner':winner,'pairs':pairs,'model_state':states[winner]})
 atomic_write_json(a.output_dir/'result.json',{'status':'W8_TRAIN_SCREEN_PASSED' if eligible else 'W8_TRAIN_SCREEN_FAILED','results':results,'winner':winner,'checkpoint_sha256':sha256_file(ck),'policy':{'calibration_forwards':0,'test_forwards':0,'parameter_updates_visual_or_llm':0}})
if __name__=='__main__':main()
