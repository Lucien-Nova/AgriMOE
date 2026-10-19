"""Matched crop-token CE versus paired image/species alignment, Train only."""
from __future__ import annotations
import argparse
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
ARMS=('crop_ce','species_pair')
PAIRS=((0,1),(2,3))
BUDGET={'optimizer_updates':64,'backward_calls':128,
        'training_stage2_sample_forwards':256,'training_teacher_forced_sample_forwards':512,
        'candidate_teacher_forced_sample_forwards':288,'candidate_prefix_sample_forwards':36,
        'fresh_generations':36,'pair_evaluation_stage2_sample_forwards':36,
        'pair_evaluation_teacher_forced_sample_forwards':72,
        'stage2_sample_forwards_upper_bound':364}
TRAINING={'updates_per_arm':32,'pair_micro_batch_size':1,'pair_gradient_accumulation':2,
          'positive_images_per_update':4,'positive_image_exposures_per_arm':128,
          'candidate_teacher_forced_exposures_per_arm':256,'seed':20261019,
          'lr':1e-4,'weight_decay':.01,'betas':[.9,.999],'eps':1e-8,'max_grad_norm':1.,
          'margin_nats':1.,'absolute_weight':.5,'interaction_weight':.5,
          'model_mode':'eval_with_grad','capacity_factor':2.,'auxiliary_weight':0.,
          'gradient_checkpointing':False,'checkpoint_rule':'fixed_final_32'}
SCOPE={'train_only':True,'promote':False,'automatic_retry':False,'data_expansion_started':False,
       'formal_test_used':False,'native_references_read':False,'independent_confirmation':False}


def require(ok,message):
    if not ok:raise ValueError(message)


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def prior_trace():
    return load('pair_prior_trace',ROOT/'outputs/agrimoe_prefix_decision_trace_20261016_v1/run_trace.py')


def objective(matrix,arm):
    require(arm in ARMS and matrix.shape==(2,2),'invalid loss matrix/arm')
    require(bool(torch.isfinite(matrix).all()),'nonfinite candidate losses')
    ce=(matrix[0,0]+matrix[1,1])/2
    left=matrix[0,1]-matrix[0,0]
    right=matrix[1,1]-matrix[1,0]
    absolute=(F.softplus(1.-left)+F.softplus(1.+right))/2
    interaction=F.softplus(1.-(left-right))
    # Traverse the same four loss graphs even for the CE control.
    loss=ce+0.*matrix.sum() if arm=='crop_ce' else ce+.5*absolute+.5*interaction
    return loss,{'ce':float(ce.detach()),'absolute':float(absolute.detach()),
                 'interaction':float(interaction.detach()),'left_margin':float(left.detach()),
                 'right_margin':float(right.detach()),'interaction_margin':float((left-right).detach())}


def pair_metrics(rows):
    values=[]
    for row in rows:
        a,b=row['matrix'];left=a[1]-a[0];right=b[1]-b[0]
        values.append({'source':row['source'],'left_margin':left,'right_margin':right,
            'target_accuracy':(int(left>0)+int(right<0))/2,
            'both_images_correct':left>0 and right<0,'interaction_margin':left-right})
    return {'pair_count':len(values),'target_accuracy':sum(x['target_accuracy'] for x in values)/len(values),
            'flip_fraction':sum(x['both_images_correct'] for x in values)/len(values),
            'interaction_margin':sum(x['interaction_margin'] for x in values)/len(values),'per_source':values}


def gate(after,control,pairs,audit):
    checks={'both_sources_flip':pairs['correct']['flip_fraction']==1.,
            'crop_rank_ge_75':after['correct']['crop_accuracy']>=.75,
            'crop_gain_vs_control_ge_25':after['correct']['crop_accuracy']-control['correct']['crop_accuracy']>=.25,
            'correct_minus_zero_ge_25':after['correct']['crop_accuracy']-after['zero_visual']['crop_accuracy']>=.25,
            'correct_minus_wrong_ge_25':after['correct']['crop_accuracy']-after['wrong_visual']['crop_accuracy']>=.25,
            'free_f1_not_worse_than_control':after['correct']['free_f1']>=control['correct']['free_f1'],
            **{k:audit[k] is True for k in ('finite','active_changed','frozen_invariant','exact_budget')}}
    return {'passed':all(checks.values()),'checks':checks,'diagnostic_only':True,'promote':False}


def snapshot(config,path):
    trace=prior_trace();m=trace.matched();tiny=m.load_tiny()
    require(config['schema']=='agrimoe.species_pair_alignment.v1' and config['training']==TRAINING
            and config['budget']==BUDGET and config['scope']==SCOPE,'fixed contract differs')
    require(config['output_dir']==str(HERE),'wrong output')
    tc=tiny.read(trace.HERE/'config.json')
    previous,_,prior,source,context=trace.snapshot(tc,trace.HERE/'config.json')
    require(previous==tiny.read(trace.HERE/'prepare.json'),'trace snapshot differs')
    require(tiny.read(trace.HERE/'completion_audit.json')['status']=='AUDIT_PASS','source audit missing')
    inputs=dict(previous['inputs'])
    for spec in config['bindings'].values():
        require(tiny.sha(spec['path'])==spec['sha256'],'bound input differs: '+spec['path'])
        inputs[spec['path']]=spec['sha256']
    inputs[str(Path(path).resolve())]=tiny.sha(path)
    prior.shared.validate_resource_contract(config)
    return {'config':config,'inputs':inputs,'selection':previous['selection'],
            'runtime':prior.shared.runtime_manifest()},tiny,prior,source,context


def pair_views(prior,samples,indices,condition):
    anchor=samples[indices[0]]
    views=[]
    for j in (indices if condition!='wrong_visual' else indices[::-1]):
        view=prior.base.transform_stage2_sample(anchor,'wrong_visual',source=samples[j])
        if condition=='zero_visual':view=prior.base.transform_stage2_sample(view,'zero_visual')
        require(condition in ('correct','wrong_visual','zero_visual'),'unknown condition')
        views.append(view)
    return views


def assert_context_equal(left,right,contract):
    contract.assert_label_blind(left);contract.assert_label_blind(right)
    require(left.questions==right.questions,'pair question differs')
    for name in ('task_ids','task_mask','text_embeddings','text_mask','concept_targets','concept_mask'):
        a,b=getattr(left.stage2,name),getattr(right.stage2,name)
        require(torch.equal(a,b) if isinstance(a,torch.Tensor) else a==b,'pair context differs: '+name)


def matrix_forward(model,collator,views,answers,contracts,prior,blind_contract,count,training=False,audit=None):
    batches=[collator(prior.base.blind([s])).to('cuda:0') for s in views]
    assert_context_equal(*batches,blind_contract)
    result=[]
    for i,batch in enumerate(batches):
        predictions=model.stage2_model(batch.stage2)['predictions']
        visual,mask=model._prepare_visual_prefix(predictions)
        if audit is not None and i==0:
            require(visual.requires_grad,'prefix detached');visual.retain_grad()
            audit['_prefix']=visual;audit['prefix_requires_grad']=True
        count['training_stage2_sample_forwards' if training else 'pair_evaluation_stage2_sample_forwards']+=1
        cells=[]
        for answer,contract in zip(answers,contracts):
            inputs,attention,labels=model._language_inputs(visual,mask,batch.questions,(answer,))
            with model.moe_controller.route(batch.stage2,predictions['pooled_query'],
                    decoder_visual_summary=model._decoder_visual_summary(batch,predictions),
                    decoder_expert_features=model._decoder_expert_features(batch,predictions)):
                output=model.language_model(inputs_embeds=inputs,attention_mask=attention,use_cache=False)
            cells.append(prior.crop_loss(output.logits,labels,[contract],model.tokenizer.eos_token_id))
            count['training_teacher_forced_sample_forwards' if training else 'pair_evaluation_teacher_forced_sample_forwards']+=1
        result.append(torch.stack(cells))
    return torch.stack(result)


def evaluate_pairs(model,collator,samples,records,contracts,prior,blind_contract,count):
    output={}
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for condition in ('correct','zero_visual','wrong_visual'):
            rows=[]
            for indices in PAIRS:
                matrix=matrix_forward(model,collator,pair_views(prior,samples,indices,condition),
                    [samples[i].answer for i in indices],[contracts[i] for i in indices],
                    prior,blind_contract,count)
                rows.append({'source':records[indices[0]]['source'],'sample_ids':[records[i]['sample_id'] for i in indices],
                             'matrix':matrix.detach().float().cpu().tolist()})
            output[condition]=rows
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('prepare','run'),required=True)
    parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();tiny=prior_trace().matched().load_tiny();config=tiny.read(args.config)
    prepared,tiny,prior,source,(paths,old,_)=snapshot(config,args.config)
    if args.mode=='prepare':
        require(not (HERE/'prepare.json').exists(),'already prepared')
        tiny.write(HERE/'registration.json',config);tiny.write(HERE/'prepare.json',prepared);return
    require(not any((HERE/n).exists() for n in ('run_started.lock','failure.json','result.json')),'repeated attempt')
    require(prepared==tiny.read(HERE/'prepare.json'),'registration differs')
    prior.shared.resource_guard(config);tiny.write(HERE/'run_started.lock',{'pid':os.getpid()})
    try:
        from scripts.diagnose_agrimoe_supervision import normalized_uuid
        from scripts.run_agrimoe_track_b import seed_everything
        require(torch.cuda.device_count()==1 and normalized_uuid(torch.cuda.get_device_properties(0).uuid)==config['resource']['gpu_uuid'],'wrong GPU')
        prior.shared.apply_allocator_cap(config);seed_everything(20261019)
        pack=torch.load(prior.cpu.checked(source['source_pack']),map_location='cpu',weights_only=False)
        records=prepared['selection']['records'];samples=[pack['train'][i] for i in prepared['selection']['indices']]
        require([prior.base.science.sample_id(s) for s in samples]==[r['sample_id'] for r in records],'sample identity differs')
        for left,right in PAIRS:
            require(records[left]['source']==records[right]['source'] and records[left]['entity']!=records[right]['entity'],'bad species pair')
        m=prior_trace().matched();blind_contract=m.load_contract()
        parent=source['banks']['parent'];model,bank,collator=prior.shared.build(paths,old,{'parent':parent,'adapted':parent});del bank
        prior.disable_language_checkpointing(model)
        initial=torch.load(m.HERE/'label_blind.pt',map_location='cpu',weights_only=False)['trainable_model']
        model.load_state_dict(initial,strict=False)
        names=tiny.read(paths['optimizer_audit'])['trainable_names'];active=prior.activate_bridge(model,names,initial)
        prior.mode_guard(model)
        require(all(torch.equal(model.state_dict()[n].cpu(),v) for n,v in initial.items()),'initial bank differs')
        frozen=sorted(set(model.state_dict())-set(active))
        frozen_before=prior.cpu.tensor_fingerprint(model.state_dict(),frozen)
        active_before=prior.cpu.tensor_fingerprint(model.state_dict(),active)
        contracts=[prior.base.token_contract(model.tokenizer,s.answer,r['entity'],model.max_answer_tokens) for s,r in zip(samples,records)]
        tiny.write(HERE/'token_contracts.json',contracts)
        count={k:0 for k in BUDGET};scores={};generations={};paired={};histories={};audits={}
        tiny.write(HERE/'status.json',{'phase':'EVALUATE_BEFORE'},dynamic=True)
        eval_prepared={'selection':prepared['selection'],'candidates':tiny.read(m.HERE/'prepare.json')['candidates']}
        scores['before'],generations['before']=tiny.evaluate(model,collator,samples,eval_prepared,prefix=None,mask=None,arm='connector',phase='before',prior=prior,count=count)
        paired['before']=evaluate_pairs(model,collator,samples,records,contracts,prior,blind_contract,count)
        for arm in ARMS:
            model.requires_grad_(False)
            for p in model.parameters():p.grad=None
            model.load_state_dict(initial,strict=False)
            require(all(torch.equal(model.state_dict()[n].cpu(),v) for n,v in initial.items()),'arm reset differs')
            active=prior.activate_bridge(model,names,initial);prior.mode_guard(model);seed_everything(20261019)
            require(prior.cpu.tensor_fingerprint(model.state_dict(),active)==active_before,'arm start differs')
            params=[dict(model.named_parameters())[n] for n in active]
            optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01,betas=(.9,.999),eps=1e-8)
            histories[arm]=[];first={}
            for update in range(1,33):
                optimizer.zero_grad(set_to_none=True);micro=[]
                for pair_index,indices in enumerate(PAIRS):
                    is_first=update==1 and pair_index==0
                    with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                        matrix=matrix_forward(model,collator,pair_views(prior,samples,indices,'correct'),
                            [samples[i].answer for i in indices],[contracts[i] for i in indices],prior,blind_contract,
                            count,training=True,audit=first if is_first else None)
                        loss,parts=objective(matrix,arm)
                    (loss/2).backward();count['backward_calls']+=1
                    if is_first:prior.first_backward_audit(model,names,first)
                    micro.append({'matrix':matrix.detach().float().cpu().tolist(),'loss':float(loss.detach()),**parts})
                    del matrix,loss
                require(all(p.grad is None for n,p in model.named_parameters() if n not in active),'frozen gradient')
                norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                require(float(norm)>0,'zero gradient');optimizer.step();count['optimizer_updates']+=1
                require(all(bool(torch.isfinite(p).all()) for p in params),'nonfinite active state')
                row={'update':update,'loss':sum(x['loss'] for x in micro)/2,'grad_norm':float(norm),'pairs':micro}
                histories[arm].append(row)
                tiny.write(HERE/'history_partial.json',histories,dynamic=True)
                status={'phase':'TRAIN','arm':arm,'update':update,'loss':row['loss']}
                tiny.write(HERE/'status.json',status,dynamic=True);print(status,flush=True)
            tiny.write(HERE/'status.json',{'phase':'EVALUATE_AFTER','arm':arm},dynamic=True)
            scores[arm],generations[arm]=tiny.evaluate(model,collator,samples,eval_prepared,prefix=None,mask=None,arm='connector',phase='after',prior=prior,count=count)
            paired[arm]=evaluate_pairs(model,collator,samples,records,contracts,prior,blind_contract,count)
            state=model.state_dict();a={'active_before':active_before,'active_after':prior.cpu.tensor_fingerprint(state,active),
                'frozen_before':frozen_before,'frozen_after':prior.cpu.tensor_fingerprint(state,frozen),
                'active_names':active,'first_backward':first,'finite':all(bool(torch.isfinite(state[n]).all()) for n in initial)}
            a['frozen_invariant']=a['frozen_before']==a['frozen_after'];a['active_changed']=a['active_before']!=a['active_after']
            require(all(a[k] for k in ('finite','frozen_invariant','active_changed')),'state audit failed')
            require(all(torch.equal(state[n].cpu(),v) for n,v in initial.items() if n not in active),'frozen small bank differs')
            audits[arm]=a
            tiny.save_torch(HERE/(arm+'.pt'),{'trainable_model':{n:state[n].detach().cpu() for n in initial},'active_names':active})
            del optimizer,params
        count['stage2_sample_forwards_upper_bound']=sum(count[k] for k in ('training_stage2_sample_forwards','candidate_prefix_sample_forwards','fresh_generations','pair_evaluation_stage2_sample_forwards'))
        require(count==BUDGET,'budget differs');require(snapshot(config,args.config)[0]==prepared,'input/runtime changed')
        for a in audits.values():a['exact_budget']=True
        for name,payload in [('candidate_scores',scores),('generations',generations),('paired_scores',paired),('history',histories),('state_audit',audits),('actual_budget',count)]:tiny.write(HERE/(name+'.json'),payload)
        files=('registration.json','prepare.json','token_contracts.json','candidate_scores.json','generations.json','paired_scores.json','history.json','state_audit.json','actual_budget.json','crop_ce.pt','species_pair.pt')
        tiny.write(HERE/'measurement_seal.json',{'sealed_before_summary':True,'artifacts':{n:tiny.sha(HERE/n) for n in files}})
        result={'status':'COMPLETE','before':tiny.summary(scores['before'],generations['before'],records,prior),
                'arms':{},'paired':{a:{c:pair_metrics(rows) for c,rows in cs.items()} for a,cs in paired.items()},'actual':count,'scope':SCOPE,'promote':False}
        for arm in ARMS:result['arms'][arm]={'after':tiny.summary(scores[arm],generations[arm],records,prior)}
        result['diagnostic_gate']=gate(result['arms']['species_pair']['after'],result['arms']['crop_ce']['after'],result['paired']['species_pair'],audits['species_pair'])
        tiny.write(HERE/'result.json',result);tiny.write(HERE/'status.json',{'phase':'COMPLETE','passed':result['diagnostic_gate']['passed']},dynamic=True)
    except BaseException as exc:
        tiny.write(HERE/'failure.json',{'error_type':type(exc).__name__,'message':str(exc),'automatic_retry':False});raise

if __name__=='__main__':main()
