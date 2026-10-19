"""Frozen-weight, Train-only causal prefix interventions and margin gradients."""
from __future__ import annotations
import argparse
import importlib.util
import os
from pathlib import Path
import sys
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
BANKS=('parent','label_blind')
CONDITIONS=('correct','wrong_prefix','pair_mean','zero_prefix','delta_x4','small_step_wrong')
BUDGET={'stage2_sample_forwards':16,'teacher_forced_sample_forwards':96,
        'prefix_autograd_calls':16,'fresh_generations':0,'optimizer_updates':0}


def require(ok,message):
    if not ok:raise ValueError(message)


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def matched():
    return load('trace_matched',ROOT/'outputs/agrimoe_label_blind_matched_20261016_v2/run_matched.py')


def interventions(p,w):
    require(p.shape==w.shape,'prefix shapes differ')
    mean=(p+w)/2
    return {'correct':p,'wrong_prefix':w,'pair_mean':mean,'zero_prefix':torch.zeros_like(p),
            'delta_x4':mean+4*(p-mean),'small_step_wrong':p+.01*(w-p)}


def geometry(p,w,g):
    delta=(w-p).float();g=g.float();p=p.float()
    dn=float(delta.norm());gn=float(g.norm())
    return {'prefix_norm':float(p.norm()),'swap_delta_norm':dn,
            'swap_relative_l2':dn/max(float(p.norm()),1e-30),
            'margin_gradient_norm':gn,'gradient_dot_swap':float((g*delta).sum()),
            'gradient_cos_swap':float((g*delta).sum())/max(gn*dn,1e-30)}


def summarize(rows):
    result={}
    for bank in BANKS:
        result[bank]={}
        for source in ('all','cddm','plantexpertvqa'):
            group=[r for r in rows if r['bank']==bank and (source=='all' or r['source']==source)]
            require(bool(group),'empty summary')
            n=len(group)
            result[bank][source]={'count':n,'conditions':{c:{
                'target_nll':sum(r['conditions'][c]['target_nll'] for r in group)/n,
                'margin':sum(r['conditions'][c]['margin'] for r in group)/n,
                'pairwise_target_wins':sum(r['conditions'][c]['margin']>0 for r in group)/n}
                for c in CONDITIONS},
                'correct_minus_wrong_margin':sum(r['conditions']['correct']['margin']-r['conditions']['wrong_prefix']['margin'] for r in group)/n,
                'gradient_dot_swap_mean':sum(r['geometry']['gradient_dot_swap'] for r in group)/n,
                'swap_relative_l2_mean':sum(r['geometry']['swap_relative_l2'] for r in group)/n,
                'margin_gradient_norm_mean':sum(r['geometry']['margin_gradient_norm'] for r in group)/n}
    return result


def snapshot(config,path):
    m=matched();tiny=m.load_tiny()
    require(config['schema']=='agrimoe.prefix_decision_trace.v1' and config['budget']==BUDGET,'contract differs')
    require(config['output_dir']==str(HERE) and config['promote'] is False,'scope differs')
    mc=tiny.read(m.HERE/'config.json')
    old,_,prior,source,context=m.snapshot(mc,m.HERE/'config.json')
    require(old==tiny.read(m.HERE/'prepare.json'),'matched snapshot changed')
    require(tiny.read(m.HERE/'completion_audit.json')['status']=='AUDIT_PASS','source audit missing')
    inputs=dict(old['inputs'])
    for spec in config['bindings'].values():
        require(tiny.sha(spec['path'])==spec['sha256'],'bound artifact changed: '+spec['path'])
        inputs[spec['path']]=spec['sha256']
    inputs[str(Path(path).resolve())]=tiny.sha(path)
    prior.shared.validate_resource_contract(config)
    return {'config':config,'inputs':inputs,'selection':old['selection'],'runtime':prior.shared.runtime_manifest()},tiny,prior,source,context


def audit(config,path):
    prepared,tiny,_,_,_=snapshot(config,path)
    require(prepared==tiny.read(HERE/'prepare.json'),'snapshot differs')
    seal=tiny.read(HERE/'measurement_seal.json')
    require(seal['sealed_before_summary'] is True,'missing seal')
    for n,d in seal['artifacts'].items():require(tiny.sha(HERE/n)==d,'seal differs')
    rows=tiny.read(HERE/'raw.json');result=tiny.read(HERE/'result.json')
    tensors=torch.load(HERE/'prefix_gradients.pt',map_location='cpu',weights_only=False)
    require(len(rows)==8 and len(tensors)==8,'row count differs')
    for row,t in zip(rows,tensors):
        require(row['bank']==t['bank'] and row['sample_id']==t['sample_id'],'tensor identity differs')
        require(geometry(t['prefix'],t['wrong'],t['donor_grad']-t['target_grad'])==row['geometry'],'gradient geometry differs')
        for item in row['conditions'].values():require(item['margin']==item['donor_nll']-item['target_nll'],'margin differs')
    require(result['summary']==summarize(rows),'summary differs')
    require(tiny.read(HERE/'actual_budget.json')==BUDGET==result['actual'],'budget differs')
    state=tiny.read(HERE/'state_audit.json')
    require(state['before']==state['after'] and state['all_parameter_gradients_none'],'frozen state differs')
    tiny.write(HERE/'completion_audit.json',{'status':'AUDIT_PASS','sealed_artifacts_verified':len(seal['artifacts']),
               'gradient_geometry_recomputed':True,'summary_recomputed':True,'optimizer_updates':0,'promote':False})
    excluded={'status.json','run.log','audit.log','exit_code.txt','audit_exit_code.txt','run_started.lock'}
    tiny.write(HERE/'evidence_manifest.json',{'artifacts':[{'path':str(p.relative_to(ROOT)),'sha256':tiny.sha(p)} for p in sorted(HERE.iterdir()) if p.is_file() and p.name not in excluded]})
    print('AUDIT_PASS',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('prepare','run','audit'),required=True)
    parser.add_argument('--config',type=Path,required=True)
    a=parser.parse_args();tiny=matched().load_tiny();config=tiny.read(a.config)
    if a.mode=='audit':audit(config,a.config);return
    prepared,tiny,prior,source,(paths,old,_) =snapshot(config,a.config)
    if a.mode=='prepare':
        require(not (HERE/'prepare.json').exists(),'already prepared')
        tiny.write(HERE/'registration.json',config);tiny.write(HERE/'prepare.json',prepared);return
    require(not any((HERE/n).exists() for n in ('run_started.lock','failure.json','result.json')),'repeated attempt')
    require(prepared==tiny.read(HERE/'prepare.json'),'registration differs')
    prior.shared.resource_guard(config);tiny.write(HERE/'run_started.lock',{'pid':os.getpid()})
    try:
        from scripts.diagnose_agrimoe_supervision import normalized_uuid
        from scripts.run_agrimoe_track_b import seed_everything
        require(torch.cuda.device_count()==1 and normalized_uuid(torch.cuda.get_device_properties(0).uuid)==config['resource']['gpu_uuid'],'wrong GPU')
        prior.shared.apply_allocator_cap(config);seed_everything(20261016)
        pack=torch.load(prior.cpu.checked(source['source_pack']),map_location='cpu',weights_only=False)
        records=prepared['selection']['records'];donors=prepared['selection']['donors']
        samples=[pack['train'][i] for i in prepared['selection']['indices']]
        require([prior.base.science.sample_id(s) for s in samples]==[r['sample_id'] for r in records],'sample identities differ')
        parent=source['banks']['parent'];model,bank,collator=prior.shared.build(paths,old,{'parent':parent,'adapted':parent});del bank
        prior.disable_language_checkpointing(model);model.requires_grad_(False);model.eval();prior.mode_guard(model)
        initial=prior.cpu.load_small_checkpoint(prior.cpu.checked(parent))['trainable_model']
        state_names=sorted(model.state_dict());before=prior.cpu.tensor_fingerprint(model.state_dict(),state_names)
        # Parent restores are expected; the second bank is an intentional frozen intervention.
        count={k:0 for k in BUDGET};rows=[];raw_tensors=[]
        for bank_name in BANKS:
            checkpoint=initial if bank_name=='parent' else torch.load(matched().HERE/'label_blind.pt',map_location='cpu',weights_only=False)['trainable_model']
            model.load_state_dict(checkpoint,strict=False)
            require(all(torch.equal(model.state_dict()[n].cpu(),v) for n,v in checkpoint.items()),'bank restore differs')
            for i,(sample,record) in enumerate(zip(samples,records)):
                tiny.write(HERE/'status.json',{'phase':'MEASURE','bank':bank_name,'sample':i+1,'total':4},dynamic=True)
                batch=collator(prior.base.blind([sample])).to('cuda:0')
                swapped=prior.base.transform_stage2_sample(sample,'wrong_visual',source=samples[donors[i]])
                wrong_batch=collator(prior.base.blind([swapped])).to('cuda:0')
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                    predictions=model.stage2_model(batch.stage2)['predictions']
                    p,mask=model._prepare_visual_prefix(predictions)
                    w,wm=model._prepare_visual_prefix(model.stage2_model(wrong_batch.stage2)['predictions'])
                count['stage2_sample_forwards']+=2
                require(torch.equal(mask,wm),'prefix mask mismatch')
                p,w=p.detach().float(),w.detach().float()
                candidates=[(sample.answer,record['entity']),(samples[donors[i]].answer,records[donors[i]]['entity'])]
                require(candidates[0][1]!=candidates[1][1],'donor species identical')
                contracts=[prior.base.token_contract(model.tokenizer,answer,entity,model.max_answer_tokens) for answer,entity in candidates]
                row={'bank':bank_name,'sample_id':record['sample_id'],'source':record['source'],'entity':record['entity'],
                     'donor_entity':records[donors[i]]['entity'],'question':batch.questions[0],
                     'candidate_answers':[x[0] for x in candidates],'token_contracts':contracts,'conditions':{}}
                gradients=[]
                for condition,z in interventions(p,w).items():
                    losses=[]
                    for candidate,(answer,_) in enumerate(candidates):
                        leaf=z.detach().clone().requires_grad_(condition=='correct')
                        with torch.set_grad_enabled(condition=='correct'),torch.autocast('cuda',dtype=torch.bfloat16):
                            inputs,attention,labels=model._language_inputs(leaf,mask,batch.questions,(answer,))
                            # Keep original semantic/routing inputs fixed across prefix interventions.
                            # Token-dependent MoE routing remains part of the decoder's response.
                            with model.moe_controller.route(batch.stage2,predictions['pooled_query'],
                                    decoder_visual_summary=model._decoder_visual_summary(batch,predictions),
                                    decoder_expert_features=model._decoder_expert_features(batch,predictions)):
                                output=model.language_model(inputs_embeds=inputs,attention_mask=attention,use_cache=False)
                            loss=prior.crop_loss(output.logits,labels,[contracts[candidate]],model.tokenizer.eos_token_id)
                        count['teacher_forced_sample_forwards']+=1
                        if condition=='correct':
                            grad,=torch.autograd.grad(loss,leaf)
                            require(bool(torch.isfinite(grad).all()),'nonfinite gradient')
                            gradients.append(grad.detach().cpu());count['prefix_autograd_calls']+=1
                        losses.append(float(loss.detach()))
                        del output,inputs,loss,leaf
                    row['conditions'][condition]={'target_nll':losses[0],'donor_nll':losses[1],'margin':losses[1]-losses[0]}
                require(all(v.grad is None for v in model.parameters()),'parameter gradient produced')
                row['geometry']=geometry(p.cpu(),w.cpu(),gradients[1]-gradients[0])
                rows.append(row);raw_tensors.append({'bank':bank_name,'sample_id':record['sample_id'],
                    'prefix':p.cpu(),'wrong':w.cpu(),'target_grad':gradients[0],'donor_grad':gradients[1],'mask':mask.cpu()})
                print(bank_name,record['sample_id'],'measured',flush=True)
        model.load_state_dict(initial,strict=False)
        after=prior.cpu.tensor_fingerprint(model.state_dict(),state_names)
        require(before==after,'model changed beyond intended bank switch')
        require(count==BUDGET,'budget differs')
        require(snapshot(config,a.config)[0]==prepared,'inputs changed')
        tiny.write(HERE/'raw.json',rows);tiny.save_torch(HERE/'prefix_gradients.pt',raw_tensors)
        tiny.write(HERE/'actual_budget.json',count)
        tiny.write(HERE/'state_audit.json',{'before':before,'after':after,'all_parameter_gradients_none':all(v.grad is None for v in model.parameters())})
        files=('registration.json','prepare.json','raw.json','prefix_gradients.pt','actual_budget.json','state_audit.json')
        tiny.write(HERE/'measurement_seal.json',{'sealed_before_summary':True,'artifacts':{n:tiny.sha(HERE/n) for n in files}})
        tiny.write(HERE/'result.json',{'status':'COMPLETE','summary':summarize(rows),'actual':count,'promote':False,
                   'scope':'Four Train, paired candidate NLL only; no new accuracy, no generation, no independent confirmation'})
        tiny.write(HERE/'status.json',{'phase':'COMPLETE','optimizer_updates':0},dynamic=True)
    except BaseException as exc:
        tiny.write(HERE/'failure.json',{'error_type':type(exc).__name__,'message':str(exc),'automatic_retry':False});raise

if __name__=='__main__':main()
