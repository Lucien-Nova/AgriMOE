#!/usr/bin/env python3
"""Audit class-balanced disease prototypes on frozen Train-only visual statistics."""
import json, torch
from pathlib import Path
from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json
from agrimoe.models.language.local_entity_probe import masked_visual_statistics
from scripts.train_select_uft_r2s_local_entity_probes import deterministic_inner_split,make_model,pair_mapping,predict,fused_logits,macro_recall,top1
from scripts.train_select_uft_r2s_plant_expansion import MODEL_SETTINGS,old_plant_partition,expansion_partition,concatenate_partitions

def normalized_rows(values):
 return torch.nn.functional.normalize(values.float(),dim=-1)
def standardized(values):
 values=values.float().clone(); finite=torch.isfinite(values)
 floor=values.masked_fill(~finite,torch.inf).amin(1,keepdim=True)-20.; values=torch.where(finite,values,floor)
 return (values-values.mean(1,keepdim=True))/values.std(1,keepdim=True).clamp_min(1e-6)
def main():
 root=Path('.');v=ConceptVocabulary.load(root/'configs/concepts/agri_vqa_unified_v1.json');cache=torch.load(root/'outputs/uft_r2s_local_entity_w3_v1/local_feature_cache.pt',map_location='cpu',weights_only=False);exp_cache=torch.load(root/'outputs/uft_r2s_plant_expansion_w6_v1/feature_cache.pt',map_location='cpu',weights_only=False);ck=torch.load(root/'outputs/uft_r2s_focal_w10_v1/train_screen/winner.pt',map_location='cpu',weights_only=False)
 old=old_plant_partition(cache['partitions']['train']);exp,_=expansion_partition(exp_cache,v);data=concatenate_partitions(old,exp);of,ov,_=deterministic_inner_split(old,.15,20260891);valid=(old['crop_targets']>=0)&(old['disease_targets']>=0);of=of[valid[of]];nf,nv,_=deterministic_inner_split(exp,.15,20260891);nf+=old['count'];nv+=old['count'];support=torch.cat((of,nf));pairs,_=pair_mapping(data['crop_targets'],data['disease_targets'],support)
 # Build one equal-contribution centroid per disease from frozen global visual statistics.
 features=normalized_rows(masked_visual_statistics(data['projected_visual'][support].float(),data['visual_mask'][support]));targets=data['disease_targets'][support];centroids=[]
 for cls in range(len(v.categories['disease'])):
  selected=features[targets==cls];centroids.append(normalized_rows(selected.mean(0,keepdim=True))[0] if len(selected) else torch.zeros(features.shape[1]))
 centroids=torch.stack(centroids);device=torch.device('cuda');protocol={'model':{'hidden_dim':256,'attention_hidden_dim':128,'attention_heads':4,'dropout':.1}};model=make_model(MODEL_SETTINGS,data,v,len(pairs),protocol,device);model.load_state_dict(ck['model_state']);model.eval();report={}
 for domain,ids in [('old',ov),('new',nv)]:
  raw=predict(model,data,ids,256,device);_,learned=fused_logits(raw,pairs,1.);vf=normalized_rows(masked_visual_statistics(data['projected_visual'][ids].float(),data['visual_mask'][ids]));prototype=vf@centroids.T;truth=data['disease_targets'][ids];scores={}
  for alpha in (0.,.25,.5,.75,1.):
   fused=(1-alpha)*standardized(learned)+alpha*standardized(prototype);scores[str(alpha)]={'top1':top1(fused,truth),'macro_recall':macro_recall(fused,truth)}
  if abs(scores['0.0']['top1']-top1(learned,truth))>1e-8: raise ValueError('alpha-zero audit does not reproduce learned logits')
  report[domain]=scores
 summary={a:{'worst_top1':min(report['old'][a]['top1'],report['new'][a]['top1']),'mean_macro_recall':(report['old'][a]['macro_recall']+report['new'][a]['macro_recall'])/2} for a in report['old']};winner=max(summary,key=lambda a:(summary[a]['worst_top1'],summary[a]['mean_macro_recall']))
 out={'status':'W12_TRAIN_ONLY_PROTOTYPE_AUDIT','domains':report,'summary':summary,'winner_alpha':winner,'policy':{'updates':0,'calibration_forwards':0,'test_forwards':0}};path=root/'outputs/uft_r2s_prototype_audit_w12_v1/result.json';path.parent.mkdir(parents=True,exist_ok=True);atomic_write_json(path,out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
