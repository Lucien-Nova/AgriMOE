"""Read-only CPU visual interventions, not a training or accuracy experiment."""
from pathlib import Path
from dataclasses import replace
import hashlib
import json
import sys
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
BUDGET={'stage2_sample_forwards':24,'optimizer_updates':0,'backward_calls':0,'lm_forwards':0,'gpu_forwards':0}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def write(name,obj):
    with (HERE/name).open('x') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def relative_change(reference, changed, mask):
    if reference.shape!=changed.shape or reference.shape[:-1]!=mask.shape:
        raise ValueError('shapes differ')
    if not bool(mask.any()) or not bool(torch.isfinite(reference).all() and torch.isfinite(changed).all()):
        raise ValueError('invalid tensor/mask')
    a,b=reference[mask].double().flatten(),changed[mask].double().flatten()
    norm=float(a.norm())
    if norm<=1e-12:raise ValueError('zero reference')
    return {'relative_l2':float((a-b).norm())/norm,'cosine':float(torch.nn.functional.cosine_similarity(a,b,dim=0)),
            'rms_delta':float((a-b).square().mean().sqrt()),'reference_rms':float(a.square().mean().sqrt())}


def main():
    assert not (HERE/'registration.json').exists(), 'single attempt only'
    assert not torch.cuda.is_available(), 'CPU only; set CUDA_VISIBLE_DEVICES empty'
    from agrimoe.data import ConceptVocabulary,VisionLanguageCollator
    from agrimoe.models.query_former import Stage2QueryModel
    from agrimoe.models.fusion.projector_masked_v1 import install_mask_safe_projector
    from scripts.train_stage2_vlm_acceptance import UNIFIED_TASKS,load_query_config
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.diagnose_agrimoe_visual_dependence import transform_stage2_sample
    prepared_path=ROOT/'outputs/agrimoe_prefix_distill_20261016_v2/prepare.json'
    prepared=json.loads(prepared_path.read_text())
    paths={
      'pack':ROOT/'outputs/agrimoe_plant_answer_margin_20261015_v1/pack.pt',
      'parent':ROOT/'outputs/agrimoe_regularizer_lifecycle_20261013_v1/fixed/checkpoint_final.pt',
      'distilled':ROOT/'outputs/agrimoe_prefix_distill_20261016_v2/connector.pt',
      'vocabulary':ROOT/'configs/concepts/agri_vqa_unified_v1.json',
      'query':ROOT/'configs/stage2/concept_query.json'}
    expected=dict(prepared['inputs'])
    seal=json.loads((paths['distilled'].parent/'measurement_seal.json').read_text())
    expected[str(paths['distilled'])]=seal['artifacts']['connector.pt']
    for p in paths.values():assert sha(p)==expected[str(p)],str(p)
    for path,digest in prepared['runtime'].items():assert sha(ROOT/path)==digest,path
    write('registration.json',{'budget':BUDGET,'dtype':'CPU_float32','train_only':True,'promote':False,
        'selection':prepared['selection'],'inputs':{str(p):sha(p) for p in paths.values()},
        'prepared_sha256':sha(prepared_path),'code_sha256':sha(__file__),
        'runtime':prepared['runtime'],'purpose':'Locate image-intervention sensitivity; no accuracy/generalization claim'})
    try:
        pack=torch.load(paths['pack'],map_location='cpu',weights_only=False)
        samples=[pack['train'][i] for i in prepared['selection']['indices']]
        records=prepared['selection']['records'];donors=prepared['selection']['donors']
        assert [s.stage2.sample_id for s in samples]==[r['sample_id'] for r in records]
        vocab=ConceptVocabulary.load(paths['vocabulary']);collator=VisionLanguageCollator(vocab)
        _,config=load_query_config(paths['query'])
        raw={};actual=0;state_audits={}
        for bank in ('parent','distilled'):
            torch.manual_seed(20261016)
            state=torch.load(paths[bank],map_location='cpu',weights_only=False)['trainable_model']
            assert not any(k.startswith(('predicted_concept_prefix.','predicted_concept_residual.')) for k in state)
            qm=Stage2QueryModel(256,128,256,len(UNIFIED_TASKS),vocab.size,2048,config,num_layers=2,num_heads=4)
            qprefix='stage2_model.query_model.'
            qstate={k[len(qprefix):]:v for k,v in state.items() if k.startswith(qprefix)}
            qm.load_state_dict(qstate,strict=True)
            install_mask_safe_projector(qm.visual_projector)
            projection=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,2048))
            pstate={k[len('visual_to_language.'):]:v for k,v in state.items() if k.startswith('visual_to_language.')}
            projection.load_state_dict(pstate,strict=True)
            qm.eval().requires_grad_(False);projection.eval().requires_grad_(False)
            captures={}
            def hook(name,tuple_output=False):
                def capture(module,inputs,output):
                    captures[name]=(output[0] if tuple_output else output).detach().clone()
                return capture
            handles=[qm.visual_projector.register_forward_hook(hook('visual_projection'))]
            for i,layer in enumerate(qm.query_former.layers):
                handles.append(layer.cross_attention.register_forward_hook(hook(f'cross_attention_{i}',True)))
                handles.append(layer.register_forward_hook(hook(f'layer_output_{i}',True)))
            raw[bank]={}
            for condition in ('correct','zero_visual','wrong_visual'):
                rows=[]
                for start in (0,2):
                    subset=[transform_stage2_sample(samples[i],condition,source=samples[donors[i]]) for i in range(start,start+2)]
                    blind=[sanitize_sample(replace(s,answer='__INFERENCE_ONLY__'),format_question=True) for s in subset]
                    batch=collator(blind).stage2
                    assert not batch.concept_mask.any()
                    with torch.inference_mode():
                        out=qm(batch.visual_tokens,batch.visual_mask,batch.task_ids,batch.task_mask,batch.concept_targets,batch.concept_mask,
                               modality_ids=batch.modality_ids,token_type_ids=batch.token_type_ids,
                               text_embeddings=batch.text_embeddings,text_mask=batch.text_mask,return_attention=True)
                        prefix=projection(out['projected_queries'])
                    actual+=2
                    stages={'input':batch.visual_tokens,'query_tokens':out['query_tokens'],
                            'projected_queries':out['projected_queries'],'language_prefix':prefix,**captures}
                    for j in range(2):
                        rows.append({'sample_id':records[start+j]['sample_id'],
                            'visual_mask':batch.visual_mask[j].clone(),'query_mask':out['query_mask'][j].clone(),
                            'stages':{k:v[j].detach().clone() for k,v in stages.items()}})
                raw[bank][condition]=rows
                print(bank,condition,'4 CPU sample forwards',flush=True)
            for h in handles:h.remove()
            assert all(torch.equal(qm.state_dict()[k],v) for k,v in qstate.items())
            assert all(torch.equal(projection.state_dict()[k],v) for k,v in pstate.items())
            state_audits[bank]={'strict_restore':True,'unchanged':True}
        assert actual==BUDGET['stage2_sample_forwards']
        with (HERE/'layer_tensors.pt').open('xb') as f:torch.save(raw,f)
        write('state_audit.json',{'banks':state_audits,'actual_budget':{**BUDGET,'stage2_sample_forwards':actual}})
        write('measurement_seal.json',{'sealed_before_summary':True,'artifacts':{n:sha(HERE/n) for n in ('registration.json','layer_tensors.pt','state_audit.json')}})
        summary={}
        for bank in raw:
            summary[bank]={}
            for condition in ('zero_visual','wrong_visual'):
                entries=[]
                for a,b in zip(raw[bank]['correct'],raw[bank][condition]):
                    stats={}
                    for stage in a['stages']:
                        maskkey='visual_mask' if stage in ('input','visual_projection') else 'query_mask'
                        assert torch.equal(a[maskkey],b[maskkey])
                        stats[stage]=relative_change(a['stages'][stage],b['stages'][stage],a[maskkey])
                    entries.append({'sample_id':a['sample_id'],'stages':stats})
                summary[bank][condition]=entries
        reference=torch.load(ROOT/'outputs/agrimoe_tiny_prefix_learnability_20261016_v1/direct_prefix.pt',map_location='cpu',weights_only=False)
        parity=[relative_change(reference['initial_prefix'][i],raw['parent']['correct'][i]['stages']['language_prefix'],reference['mask'][i]) for i in range(4)]
        write('result.json',{'status':'COMPLETE','diagnostic_only':True,'promote':False,
                            'CPU_vs_previous_BF16_prefix':parity,'interventions':summary})
        print('CPU_TRACE_COMPLETE',flush=True)
    except BaseException as e:
        write('failure.json',{'type':type(e).__name__,'message':str(e),'automatic_retry':False});raise


if __name__=='__main__':main()
