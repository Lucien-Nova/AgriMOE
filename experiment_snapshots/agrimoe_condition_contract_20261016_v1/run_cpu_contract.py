"""CPU-only Train-label intervention; labels are diagnostic, not deployable inputs."""
from dataclasses import replace
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))


def swap_concepts(sample,donor):
    if sample.stage2.semantics.task_id!=donor.stage2.semantics.task_id:
        raise ValueError('same task required')
    return replace(sample,stage2=replace(sample.stage2,semantics=donor.stage2.semantics))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def write(name,value):
    with (HERE/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    assert not (HERE/'registration.json').exists()
    assert not torch.cuda.is_available()
    from agrimoe.data import ConceptVocabulary,VisionLanguageCollator
    from agrimoe.models.query_former import Stage2QueryModel
    from agrimoe.models.fusion.projector_masked_v1 import install_mask_safe_projector
    from scripts.train_stage2_vlm_acceptance import UNIFIED_TASKS,load_query_config
    from scripts.diagnose_agrimoe_visual_dependence import transform_stage2_sample
    from scripts.agrimoe_development_repair import sanitize_sample
    trace=ROOT/'outputs/agrimoe_layer_trace_20261016_v1'
    spec=importlib.util.spec_from_file_location('sealed_cpu_trace',trace/'run_cpu_trace.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    reg=json.loads((trace/'registration.json').read_text());sel=reg['selection']
    for p,d in reg['inputs'].items():assert sha(p)==d,p
    for p,d in json.loads((trace/'measurement_seal.json').read_text())['artifacts'].items():assert sha(trace/p)==d,p
    paths={k:Path(next(p for p in reg['inputs'] if p.endswith(suffix))) for k,suffix in
           [('pack','plant_answer_margin_20261015_v1/pack.pt'),('parent','fixed/checkpoint_final.pt'),
            ('vocab','agri_vqa_unified_v1.json'),('query','concept_query.json')]}
    budget={'new_stage2_sample_forwards':12,'reused_blind_sample_measurements':4,
            'backward_calls':0,'optimizer_updates':0,'lm_forwards':0,'gpu_forwards':0}
    write('registration.json',{'budget':budget,'train_only':True,'promote':False,'selection':sel,
        'input_sha256':reg['inputs'],'prior_raw_sha256':sha(trace/'layer_tensors.pt'),'script_sha256':sha(__file__),
        'scope':'diagnostic label interventions only; no labels at deployment and no classification claim'})
    try:
        pack=torch.load(paths['pack'],map_location='cpu',weights_only=False)
        samples=[pack['train'][i] for i in sel['indices']]
        assert [s.stage2.sample_id for s in samples]==[r['sample_id'] for r in sel['records']]
        vocab=ConceptVocabulary.load(paths['vocab']);collator=VisionLanguageCollator(vocab)
        _,config=load_query_config(paths['query'])
        qm=Stage2QueryModel(256,128,256,len(UNIFIED_TASKS),vocab.size,2048,config,num_layers=2,num_heads=4)
        state=torch.load(paths['parent'],map_location='cpu',weights_only=False)['trainable_model']
        qstate={k[len('stage2_model.query_model.'):]:v for k,v in state.items() if k.startswith('stage2_model.query_model.')}
        qm.load_state_dict(qstate,strict=True);install_mask_safe_projector(qm.visual_projector)
        projection=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,2048))
        pstate={k[len('visual_to_language.'):]:v for k,v in state.items() if k.startswith('visual_to_language.')}
        projection.load_state_dict(pstate,strict=True)
        qm.eval().requires_grad_(False);projection.eval().requires_grad_(False)
        captures={}
        def hook(name):
            def capture(module,args,output):captures[name]=output.detach().clone()
            return capture
        handles=[]
        for i,name in enumerate(('input_layernorm','linear_1','gelu','linear_2')):
            handles.append(qm.visual_projector.projection[i].register_forward_hook(hook(name)))
        for name in ('modality_embedding','token_type_embedding','output_norm'):
            handles.append(getattr(qm.visual_projector,name).register_forward_hook(hook(name)))
        raw={};count=0
        for condition in ('gt_correct','gt_wrong_visual','gt_swapped_labels'):
            rows=[]
            for start in (0,2):
                subset=[]
                for i in range(start,start+2):
                    sample=samples[i];donor=samples[sel['donors'][i]]
                    if condition=='gt_wrong_visual':sample=transform_stage2_sample(sample,'wrong_visual',source=donor)
                    if condition=='gt_swapped_labels':sample=swap_concepts(sample,donor)
                    # Preserve the old training concept contract, but keep language questions/answers out.
                    subset.append(replace(sample,answer='__DIAGNOSTIC_ONLY__'))
                b=collator(subset).stage2
                assert b.concept_mask.any()
                with torch.inference_mode():
                    o=qm(b.visual_tokens,b.visual_mask,b.task_ids,b.task_mask,b.concept_targets,b.concept_mask,
                         modality_ids=b.modality_ids,token_type_ids=b.token_type_ids,
                         text_embeddings=b.text_embeddings,text_mask=b.text_mask,return_attention=True)
                    prefix=projection(o['projected_queries'])
                count+=2
                stages={'input':b.visual_tokens,**captures}
                stages['after_modality_add']=captures['linear_2']+captures['modality_embedding']
                stages['after_type_add']=stages['after_modality_add']+captures.get('token_type_embedding',0.)
                for j in range(2):
                    rows.append({'sample_id':sel['records'][start+j]['sample_id'],
                        'concept_observed':int(b.concept_mask[j].sum()),'concept_positives':int(b.concept_targets[j].sum()),
                        'query_mask':o['query_mask'][j].clone(),'prefix':prefix[j].clone(),
                        'visual_mask':b.visual_mask[j].clone(),'visual_stages':{k:v[j].clone() for k,v in stages.items()}})
            raw[condition]=rows
            print(condition,'4 CPU sample forwards',flush=True)
        for h in handles:h.remove()
        assert count==12
        assert all(torch.equal(qm.state_dict()[k],v) for k,v in qstate.items())
        assert all(torch.equal(projection.state_dict()[k],v) for k,v in pstate.items())
        old=torch.load(trace/'layer_tensors.pt',map_location='cpu',weights_only=False)
        raw['blind_correct_reused']=old['parent']['correct']
        for a,b in zip(raw['gt_correct'],raw['blind_correct_reused']):
            # Concepts must not alter the visual projector itself.
            assert torch.allclose(a['visual_stages']['output_norm'][a['visual_mask']],b['stages']['visual_projection'][b['visual_mask']],rtol=1e-5,atol=1e-6)
        with (HERE/'raw.pt').open('xb') as f:torch.save(raw,f)
        write('state_audit.json',{'strict_restore':True,'frozen_unchanged':True,'actual_budget':budget})
        write('measurement_seal.json',{'sealed_before_summary':True,'artifacts':{n:sha(HERE/n) for n in ('registration.json','raw.pt','state_audit.json')}})
        changes={}
        for cond in ('gt_wrong_visual','gt_swapped_labels'):
            changes[cond]=[helper.relative_change(a['prefix'],b['prefix'],a['query_mask']) for a,b in zip(raw['gt_correct'],raw[cond])]
        blind=[]
        for a,b in zip(raw['gt_correct'],raw['blind_correct_reused']):
            mask=b['query_mask'];assert bool(a['query_mask'][mask].all())
            blind.append({'train_valid_queries':int(a['query_mask'].sum()),'inference_valid_queries':int(mask.sum()),
                'shared_base_prefix_change':helper.relative_change(a['prefix'],b['stages']['language_prefix'],mask)})
        projector={}
        for key in ('input','input_layernorm','linear_1','gelu','linear_2','after_modality_add','after_type_add','output_norm'):
            projector[key]=[helper.relative_change(a['visual_stages'][key],b['visual_stages'][key],a['visual_mask'])
                            for a,b in zip(raw['gt_correct'],raw['gt_wrong_visual'])]
        write('result.json',{'status':'COMPLETE','diagnostic_only':True,'promote':False,
            'label_and_visual_interventions':changes,'train_vs_blind':blind,'visual_projector_steps':projector,
            'interpretation_boundary':'Train/inference concept-input discrepancy is confirmed; these prefix changes alone do not establish causality for generation errors.'})
        print('CONTRACT_DIAGNOSTIC_COMPLETE',flush=True)
    except BaseException as e:
        write('failure.json',{'type':type(e).__name__,'message':str(e),'automatic_retry':False});raise


if __name__=='__main__':main()
