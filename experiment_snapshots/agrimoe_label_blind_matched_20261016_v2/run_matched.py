"""Train-only matched concept-conditioning intervention; one fixed attempt."""
from __future__ import annotations
import argparse
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
ARMS = ('gt_conditioned', 'label_blind')
BUDGET = {'optimizer_updates':64, 'backward_calls':128,
          'training_teacher_forced_sample_forwards':256,
          'candidate_teacher_forced_sample_forwards':288,
          'candidate_prefix_sample_forwards':36, 'fresh_generations':36,
          'stage2_sample_forwards_upper_bound':328, 'old_probe_forwards':0}
TRAINING = {'updates_per_arm':32, 'micro_batch_size':2, 'gradient_accumulation':2,
            'effective_batch_size':4, 'exposures_per_arm':128, 'seed':20261016,
            'lr':1e-4, 'weight_decay':.01, 'betas':[.9,.999], 'eps':1e-8,
            'max_grad_norm':1., 'objective':'sample_mean_crop_token_ce',
            'model_mode':'eval_with_grad', 'capacity_factor':2., 'auxiliary_weight':0.,
            'gradient_checkpointing':False, 'checkpoint_rule':'fixed_final_32'}
SCOPE = {'train_only':True, 'formal_test_used':False, 'native_references_read':False,
         'independent_confirmation':False, 'promote':False, 'automatic_retry':False,
         'data_expansion_started':False, 'sft_started':False}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tiny():
    return load_module('matched_frozen_tiny', ROOT/'outputs/agrimoe_tiny_prefix_learnability_20261016_v1/run_probe.py')


def load_contract():
    return load_module('matched_blind_contract', ROOT/'outputs/agrimoe_condition_contract_20261016_v1/label_blind_contract.py')


def training_batch(collator, samples, arm):
    from scripts.agrimoe_development_repair import sanitize_sample
    require(arm in ARMS, 'unknown training arm')
    if arm == 'label_blind':
        return load_contract().LabelBlindCollator(collator)(samples)
    # Identical formatted question/answer; restore only the original Stage2 labels.
    formatted = [replace(sanitize_sample(s, format_question=True), stage2=s.stage2) for s in samples]
    batch = collator(formatted)
    require(bool(batch.stage2.concept_mask.any()), 'GT arm has no observed labels')
    return batch


def assert_matched(left, right):
    from dataclasses import fields
    require(left.questions == right.questions and left.answers == right.answers, 'text differs')
    for field in fields(left.stage2):
        if field.name in ('concept_targets', 'concept_mask'):
            continue
        a, b = getattr(left.stage2, field.name), getattr(right.stage2, field.name)
        equal = torch.equal(a,b) if isinstance(a,torch.Tensor) else a == b
        # Only wavelength metadata has a documented missing-value NaN sentinel.
        if isinstance(a,torch.Tensor):
            equal = equal and a.shape == b.shape and a.dtype == b.dtype
            if (not equal and field.name == 'token_wavelengths'
                    and a.shape == b.shape and a.dtype == b.dtype
                    and torch.is_floating_point(a)):
                equal = bool(((a == b) | (torch.isnan(a) & torch.isnan(b))).all())
        require(equal, 'non-concept batch field differs: '+field.name)
    load_contract().assert_label_blind(right)


def gate(after, before, audit):
    checks = {'correct_rank':after['correct']['crop_accuracy'] >= .75,
              'correct_rank_improved':after['correct']['crop_accuracy'] > before['correct']['crop_accuracy'],
              'correct_minus_zero':after['correct']['crop_accuracy']-after['zero_visual']['crop_accuracy'] >= .25,
              'correct_minus_wrong':after['correct']['crop_accuracy']-after['wrong_visual']['crop_accuracy'] >= .25,
              'free_f1_not_worse':after['correct']['free_f1'] >= before['correct']['free_f1'],
              **{k:audit[k] is True for k in ('finite','active_changed','frozen_invariant','exact_budget')}}
    return {'passed':all(checks.values()), 'checks':checks, 'diagnostic_only':True, 'promote':False}


def snapshot(config, config_path):
    tiny = load_tiny()
    require(config['schema'] == 'agrimoe.label_blind_matched.v2' and config['training'] == TRAINING
            and config['budget'] == BUDGET and config['scope'] == SCOPE, 'fixed contract changed')
    require(config['output_dir'] == str(HERE), 'output differs')
    previous = tiny.read(tiny.HERE/'config.json')
    prepared, prior, source, context = tiny.snapshot(previous, tiny.HERE/'config.json')
    require(prepared == tiny.read(tiny.HERE/'prepare.json'), 'prior registration changed')
    require(tiny.read(tiny.HERE/'completion_audit.json')['status'] == 'AUDIT_PASS', 'prior audit missing')
    inputs = dict(prepared['inputs'])
    for spec in config['bindings'].values():
        require(tiny.sha(spec['path']) == spec['sha256'], 'bound input changed: '+spec['path'])
        inputs[spec['path']] = spec['sha256']
    inputs[str(Path(config_path).resolve())] = tiny.sha(config_path)
    prior.shared.validate_resource_contract(config)
    return {'config':config, 'inputs':inputs, 'selection':prepared['selection'],
            'candidates':prepared['candidates'], 'runtime':prior.shared.runtime_manifest()}, tiny, prior, source, context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare','run'), required=True)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    tiny = load_tiny()
    config = tiny.read(args.config)
    prepared, tiny, prior, source, (paths, old, _) = snapshot(config, args.config)
    write = tiny.write
    if args.mode == 'prepare':
        require(not any((HERE/n).exists() for n in ('prepare.json','registration.json','run_started.lock')), 'already prepared')
        write(HERE/'registration.json', config)
        write(HERE/'prepare.json', prepared)
        return
    require(not any((HERE/n).exists() for n in ('run_started.lock','failure.json','result.json')), 'attempt already made')
    require(prepared == tiny.read(HERE/'prepare.json') and config == tiny.read(HERE/'registration.json'), 'registration changed')
    prior.shared.resource_guard(config)
    write(HERE/'run_started.lock', {'pid':os.getpid()})
    try:
        from scripts.diagnose_agrimoe_supervision import normalized_uuid
        from scripts.run_agrimoe_track_b import seed_everything
        require(torch.cuda.device_count() == 1 and normalized_uuid(torch.cuda.get_device_properties(0).uuid) == config['resource']['gpu_uuid'], 'wrong GPU')
        prior.shared.apply_allocator_cap(config)
        seed_everything(20261016)
        pack = torch.load(prior.cpu.checked(source['source_pack']), map_location='cpu', weights_only=False)
        records = prepared['selection']['records']
        samples = [pack['train'][i] for i in prepared['selection']['indices']]
        require([prior.base.science.sample_id(s) for s in samples] == [r['sample_id'] for r in records], 'sample identity differs')
        require(all(s.answer == r['answer'] for s,r in zip(samples,records)), 'answers differ')
        parent = source['banks']['parent']
        model, bank, collator = prior.shared.build(paths, old, {'parent':parent,'adapted':parent})
        del bank
        prior.disable_language_checkpointing(model)
        initial = prior.cpu.load_small_checkpoint(prior.cpu.checked(parent))['trainable_model']
        names = tiny.read(paths['optimizer_audit'])['trainable_names']
        active = prior.activate_bridge(model, names, initial)
        model.eval(); prior.mode_guard(model)
        state = model.state_dict()
        require(all(torch.equal(state[n].cpu(),v) for n,v in initial.items()), 'parent restore differs')
        frozen = sorted(set(state)-set(active))
        frozen_before = prior.cpu.tensor_fingerprint(state, frozen)
        active_before = prior.cpu.tensor_fingerprint(state, active)
        gt, blind = (training_batch(collator,samples,a) for a in ARMS)
        assert_matched(gt, blind)
        write(HERE/'input_contract_audit.json', {'identical_non_concept_fields':True,
              'gt_observed_concepts':gt.stage2.concept_mask.sum(1).tolist(),
              'blind_observed_concepts':blind.stage2.concept_mask.sum(1).tolist(),
              'same_questions':gt.questions == blind.questions, 'same_answers':gt.answers == blind.answers})
        contracts = [prior.base.token_contract(model.tokenizer, s.answer, r['entity'], model.max_answer_tokens)
                     for s,r in zip(samples,records)]
        write(HERE/'token_contracts.json', contracts)
        count = {k:0 for k in BUDGET}
        scores, generations, histories, audits = {}, {}, {}, {}
        write(HERE/'status.json', {'phase':'EVALUATE_BEFORE'}, dynamic=True)
        scores['before'], generations['before'] = tiny.evaluate(model,collator,samples,prepared,prefix=None,mask=None,arm='connector',phase='before',prior=prior,count=count)
        for arm in ARMS:
            # Reset all small-bank parameters and all optimizer state between arms.
            model.requires_grad_(False)
            for p in model.parameters():
                p.grad = None
            model.load_state_dict(initial, strict=False)
            require(all(torch.equal(model.state_dict()[n].cpu(),v) for n,v in initial.items()), 'arm parent differs')
            active = prior.activate_bridge(model,names,initial)
            require(prior.cpu.tensor_fingerprint(model.state_dict(),active) == active_before, 'arm start differs')
            seed_everything(20261016)
            prior.mode_guard(model)
            params = [dict(model.named_parameters())[n] for n in active]
            optimizer = torch.optim.AdamW(params,lr=1e-4,weight_decay=.01,betas=(.9,.999),eps=1e-8)
            histories[arm] = []; first = {}
            for update in range(1,33):
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for start in (0,2):
                    batch = training_batch(collator,samples[start:start+2],arm).to('cuda:0')
                    is_first = update == 1 and start == 0
                    with torch.enable_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
                        loss = prior.crop_forward(model,batch,contracts[start:start+2],first if is_first else None)
                    require(bool(torch.isfinite(loss)), 'nonfinite loss')
                    (loss/2).backward()
                    if is_first:
                        prior.first_backward_audit(model,names,first)
                    losses.append(float(loss.detach()))
                    count['backward_calls'] += 1
                    count['training_teacher_forced_sample_forwards'] += 2
                require(all(p.grad is None for n,p in model.named_parameters() if n not in active), 'frozen gradient')
                norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                require(float(norm)>0, 'zero active gradient')
                optimizer.step()
                require(all(bool(torch.isfinite(p).all()) for p in params), 'nonfinite active state')
                count['optimizer_updates'] += 1
                row = {'update':update,'loss':sum(losses)/2,'grad_norm':float(norm)}
                histories[arm].append(row)
                write(HERE/'history_partial.json',histories,dynamic=True)
                write(HERE/'status.json',{'phase':'TRAIN','arm':arm,**row},dynamic=True)
                print(arm, row, flush=True)
            write(HERE/'status.json',{'phase':'EVALUATE_AFTER','arm':arm},dynamic=True)
            scores[arm], generations[arm] = tiny.evaluate(model,collator,samples,prepared,prefix=None,mask=None,arm='connector',phase='after',prior=prior,count=count)
            state = model.state_dict()
            audit = {'frozen_before':frozen_before, 'frozen_after':prior.cpu.tensor_fingerprint(state,frozen),
                     'active_before':active_before,'active_after':prior.cpu.tensor_fingerprint(state,active),
                     'active_names':active,'first_backward':first,
                     'finite':all(bool(torch.isfinite(state[n]).all()) for n in initial)}
            audit['frozen_invariant'] = audit['frozen_before'] == audit['frozen_after']
            audit['active_changed'] = audit['active_before'] != audit['active_after']
            require(all(audit[k] for k in ('finite','frozen_invariant','active_changed')), 'state audit failed')
            require(all(torch.equal(state[n].cpu(),v) for n,v in initial.items() if n not in active), 'frozen small bank differs')
            audits[arm] = audit
            tiny.save_torch(HERE/(arm+'.pt'), {'trainable_model':{n:state[n].detach().cpu() for n in initial},'active_names':active})
            del optimizer,params
        count['stage2_sample_forwards_upper_bound'] = sum(count[k] for k in ('training_teacher_forced_sample_forwards','candidate_prefix_sample_forwards','fresh_generations'))
        require(count == BUDGET,'budget differs')
        require(snapshot(config,args.config)[0] == prepared,'inputs/runtime changed')
        for audit in audits.values():
            audit['exact_budget'] = True
        for name,payload in [('candidate_scores',scores),('generations',generations),('history',histories),('state_audit',audits),('actual_budget',count)]:
            write(HERE/(name+'.json'),payload)
        files = ('registration.json','prepare.json','input_contract_audit.json','token_contracts.json','candidate_scores.json','generations.json','history.json','state_audit.json','actual_budget.json','gt_conditioned.pt','label_blind.pt')
        write(HERE/'measurement_seal.json',{'sealed_before_summary':True,'artifacts':{n:tiny.sha(HERE/n) for n in files}})
        before = tiny.summary(scores['before'],generations['before'],records,prior)
        result = {'status':'COMPLETE','before':before,'arms':{},'actual':count,'scope':SCOPE,'promote':False}
        for arm in ARMS:
            after = tiny.summary(scores[arm],generations[arm],records,prior)
            result['arms'][arm] = {'after':after,'diagnostic_gate':gate(after,before,audits[arm])}
        write(HERE/'result.json',result)
        write(HERE/'status.json',{'phase':'COMPLETE','gates':{a:result['arms'][a]['diagnostic_gate']['passed'] for a in ARMS}},dynamic=True)
    except BaseException as exc:
        write(HERE/'failure.json',{'error_type':type(exc).__name__,'message':str(exc),'automatic_retry':False})
        raise


if __name__ == '__main__':
    main()
