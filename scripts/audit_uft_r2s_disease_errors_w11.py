import json,collections,torch
from pathlib import Path
from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json
from scripts.train_select_uft_r2s_local_entity_probes import deterministic_inner_split,make_model,pair_mapping,predict,fused_logits
from scripts.train_select_uft_r2s_plant_expansion import MODEL_SETTINGS,old_plant_partition,expansion_partition,concatenate_partitions
R=Path('.')
v=ConceptVocabulary.load('configs/concepts/agri_vqa_unified_v1.json'); c=torch.load('outputs/uft_r2s_local_entity_w3_v1/local_feature_cache.pt',map_location='cpu',weights_only=False);e=torch.load('outputs/uft_r2s_plant_expansion_w6_v1/feature_cache.pt',map_location='cpu',weights_only=False);ck=torch.load('outputs/uft_r2s_focal_w10_v1/train_screen/winner.pt',map_location='cpu',weights_only=False)
o=old_plant_partition(c['partitions']['train']); n,_=expansion_partition(e,v);d=concatenate_partitions(o,n);of,ov,_=deterministic_inner_split(o,.15,20260891);valid=(o['crop_targets']>=0)&(o['disease_targets']>=0);of=of[valid[of]];nf,nv,_=deterministic_inner_split(n,.15,20260891);nf+=o['count'];nv+=o['count'];sup=torch.cat((of,nf));pairs,_=pair_mapping(d['crop_targets'],d['disease_targets'],sup)
p={'model':{'hidden_dim':256,'attention_hidden_dim':128,'attention_heads':4,'dropout':.1}};dev=torch.device('cuda');m=make_model(MODEL_SETTINGS,d,v,len(pairs),p,dev);m.load_state_dict(ck['model_state']);m.eval()
report={}
for domain,ids in [('old',ov),('new',nv)]:
 out=predict(m,d,ids,256,dev);_,dl=fused_logits(out,pairs,1.);pred=dl.argmax(1);true=d['disease_targets'][ids];crop=d['crop_targets'][ids]
 freq=collections.Counter(d['disease_targets'][sup].tolist()); rows=[]; confusion=collections.Counter()
 for t,q in zip(true.tolist(),pred.tolist()): confusion[(t,q)]+=1
 for cls in sorted(set(true.tolist())):
  mask=true==cls; total=int(mask.sum()); correct=int((pred[mask]==cls).sum()); rows.append({'disease':v.categories['disease'][cls],'support':freq[cls],'validation':total,'accuracy':correct/total,'top_confusions':[{'predicted':v.categories['disease'][q],'count':count} for (t,q),count in confusion.most_common() if t==cls and q!=cls][:3]})
 seen=set((int(d['crop_targets'][i]),int(d['disease_targets'][i])) for i in sup); unseen=torch.tensor([(int(a),int(b)) not in seen for a,b in zip(crop,true)])
 report[domain]={'count':len(ids),'unseen_pair_count':int(unseen.sum()),'unseen_pair_accuracy':float((pred[unseen]==true[unseen]).float().mean()) if unseen.any() else None,'seen_pair_accuracy':float((pred[~unseen]==true[~unseen]).float().mean()),'classes':sorted(rows,key=lambda x:(x['accuracy'],x['support']))}
out='outputs/uft_r2s_error_audit_w11_v1/result.json';Path(out).parent.mkdir(parents=True,exist_ok=True);atomic_write_json(Path(out),{'status':'W11_TRAIN_ONLY_ERROR_AUDIT','domains':report,'policy':{'calibration_forwards':0,'test_forwards':0,'updates':0}})
for domain,x in report.items(): print(domain,'unseen',x['unseen_pair_count'],'seen_acc',x['seen_pair_accuracy'],'unseen_acc',x['unseen_pair_accuracy'],'worst',[(r['disease'],r['support'],r['validation'],round(r['accuracy'],3)) for r in x['classes'][:12]])
