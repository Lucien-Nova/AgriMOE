#!/usr/bin/env python3
"""Audit hierarchical pair-logit fusion on two Train-only validation domains."""
import json, torch
from pathlib import Path
from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.train_select_uft_r2s_local_entity_probes import deterministic_inner_split, make_model, pair_mapping, predict, score_configuration, train_pairs
from scripts.train_select_uft_r2s_plant_expansion import MODEL_SETTINGS, old_plant_partition, expansion_partition, concatenate_partitions

ROOT=Path(__file__).resolve().parents[1]
STRENGTHS=(0.0,0.25,0.5,0.75,1.0)
def main():
    cache=torch.load(ROOT/'outputs/uft_r2s_local_entity_w3_v1/local_feature_cache.pt',map_location='cpu',weights_only=False)
    expansion_cache=torch.load(ROOT/'outputs/uft_r2s_plant_expansion_w6_v1/feature_cache.pt',map_location='cpu',weights_only=False)
    checkpoint=torch.load(ROOT/'outputs/uft_r2s_weak_balance_w8_v1/train_screen/winner.pt',map_location='cpu',weights_only=False)
    vocabulary=ConceptVocabulary.load(ROOT/'configs/concepts/agri_vqa_unified_v1.json')
    old=old_plant_partition(cache['partitions']['train']); expansion,_=expansion_partition(expansion_cache,vocabulary); data=concatenate_partitions(old,expansion)
    old_fit,old_validation,_=deterministic_inner_split(old,.15,20260891)
    valid=(old['crop_targets']>=0)&(old['disease_targets']>=0); old_fit=old_fit[valid[old_fit]]
    new_fit,new_validation,_=deterministic_inner_split(expansion,.15,20260891); new_fit+=old['count']; new_validation+=old['count']
    support=torch.cat((old_fit,new_fit)); pairs,_=pair_mapping(data['crop_targets'],data['disease_targets'],support)
    if tuple(checkpoint['pairs'])!=pairs: raise ValueError('pair mapping differs from W8 checkpoint')
    protocol={'model':{'hidden_dim':256,'attention_hidden_dim':128,'attention_heads':4,'dropout':.1},'evaluation':{'batch_size':256}}
    device=torch.device('cuda'); model=make_model(MODEL_SETTINGS,data,vocabulary,len(pairs),protocol,device); model.load_state_dict(checkpoint['model_state']); model.requires_grad_(False).eval()
    prior=train_pairs(data,support,vocabulary); outputs={}
    # One model forward per Train-only domain; strengths only rescore frozen logits.
    for domain,indices in [('old',old_validation),('new',new_validation)]:
        raw=predict(model,data,indices,256,device); outputs[domain]={}
        for strength in STRENGTHS:
            outputs[domain][str(strength)]=score_configuration(raw,pairs,data,indices,prior,vocabulary,strength,0.,1.)
    summary={}
    for strength in STRENGTHS:
        key=str(strength); old_score=outputs['old'][key]; new_score=outputs['new'][key]
        summary[key]={'old_disease_top1':old_score['disease_top1'],'new_disease_top1':new_score['disease_top1'],'worst_disease_top1':min(old_score['disease_top1'],new_score['disease_top1']),'mean_disease_macro_recall':(old_score['disease_macro_recall']+new_score['disease_macro_recall'])/2,'old_crop_top1':old_score['crop_top1'],'new_crop_top1':new_score['crop_top1']}
    winner=max(summary,key=lambda key:(summary[key]['worst_disease_top1'],summary[key]['mean_disease_macro_recall']))
    report={'status':'W9_TRAIN_ONLY_FUSION_AUDIT_COMPLETE','checkpoint_sha256':sha256_file(ROOT/'outputs/uft_r2s_weak_balance_w8_v1/train_screen/winner.pt'),'strengths':summary,'winner':winner,'policy':{'parameter_updates':0,'calibration_forwards':0,'test_or_holdout_forwards':0}}
    output=ROOT/'outputs/uft_r2s_fusion_audit_w9_v1/result.json'; output.parent.mkdir(parents=True,exist_ok=True); atomic_write_json(output,report); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
