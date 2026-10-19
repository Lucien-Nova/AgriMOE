"""Frozen-teacher Train-only bridge distillation; one fixed-budget attempt."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
BUDGET = {'optimizer_updates':32, 'backward_calls':64,
          'training_stage2_sample_forwards':128, 'prefix_measurement_stage2_sample_forwards':8,
          'candidate_teacher_forced_sample_forwards':192, 'candidate_prefix_sample_forwards':24,
          'fresh_generations':24, 'stage2_sample_forwards_upper_bound':184,
          'training_teacher_forced_sample_forwards':0, 'old_probe_forwards':0}
SCOPE = {'promote':False, 'sft_started':False, 'data_expansion_started':False,
         'automatic_retry':False, 'train_only':True, 'formal_test_used':False,
         'native_references_read':False, 'independent_confirmation':False}
TRAINING = {'updates':32, 'micro_batch_size':2, 'gradient_accumulation':2,
            'effective_batch_size':4, 'exposures':128, 'seed':20261016,
            'lr':1e-4, 'weight_decay':.01, 'betas':[.9,.999], 'eps':1e-8,
            'max_grad_norm':1., 'objective':'sample_mean_relative_masked_prefix_mse',
            'model_mode':'eval_with_grad', 'capacity_factor':2., 'auxiliary_weight':0.,
            'gradient_checkpointing':False, 'checkpoint_rule':'fixed_final_32'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def relative_mse(student, teacher, initial, mask):
    require(student.ndim == 3 and student.shape == teacher.shape == initial.shape,
            'prefix shapes differ')
    require(mask.shape == student.shape[:2], 'mask shape differs')
    require(not any(t.requires_grad for t in (teacher, initial, mask)), 'teacher/mask must be frozen')
    require(all(bool(torch.isfinite(t).all()) for t in (student, teacher, initial, mask)), 'nonfinite prefix')
    require(bool(((mask == 0) | (mask == 1)).all()), 'binary mask required')
    weights = mask.to(student.dtype).unsqueeze(-1)
    denom_tokens = mask.sum(1) * student.shape[-1]
    require(bool((denom_tokens > 0).all()), 'empty mask')
    baseline = (((initial - teacher).square() * weights).sum((1,2)) / denom_tokens)
    require(bool((baseline > 1e-12).all()), 'degenerate teacher displacement')
    return ((student - teacher).square() * weights).sum((1,2)) / denom_tokens / baseline


def gate(after, prefix_ratio, audit):
    checks = {'prefix_error_halved':prefix_ratio <= .5,
              'correct_rank':after['correct']['crop_accuracy'] >= .75,
              'correct_minus_zero':after['correct']['crop_accuracy'] - after['zero_visual']['crop_accuracy'] >= .25,
              'correct_minus_wrong':after['correct']['crop_accuracy'] - after['wrong_visual']['crop_accuracy'] >= .25,
              **{k:audit[k] is True for k in ('finite','active_changed','frozen_invariant','exact_budget')}}
    return {'passed':all(checks.values()), 'checks':checks, 'diagnostic_only':True, 'promote':False}


def load_tiny():
    path = ROOT / 'outputs/agrimoe_tiny_prefix_learnability_20261016_v1/run_probe.py'
    spec = importlib.util.spec_from_file_location('frozen_tiny_prefix', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot(config, config_path):
    tiny = load_tiny()
    require(config['schema'] == 'agrimoe.prefix_distill.v2' and
            config['budget'] == BUDGET and config['scope'] == SCOPE and config['training'] == TRAINING,
            'fixed contract changed')
    require(config['output_dir'] == str(HERE), 'output differs')
    previous = tiny.read(tiny.HERE / 'config.json')
    prepared, prior, source, context = tiny.snapshot(previous, tiny.HERE / 'config.json')
    require(prepared == tiny.read(tiny.HERE / 'prepare.json'), 'teacher registration changed')
    require(tiny.read(tiny.HERE / 'completion_audit.json')['status'] == 'AUDIT_PASS', 'teacher audit missing')
    manifest = tiny.read(tiny.HERE / 'paper_evidence_manifest.json')
    inputs = dict(prepared['inputs'])
    for item in manifest['artifacts']:
        path = ROOT / item['path']
        require(tiny.sha(path) == item['sha256'], f'teacher artifact changed: {path.name}')
        inputs[str(path)] = item['sha256']
    inputs[str(tiny.HERE / 'paper_evidence_manifest.json')] = tiny.sha(tiny.HERE / 'paper_evidence_manifest.json')
    for spec in config['bindings'].values():
        require(tiny.sha(spec['path']) == spec['sha256'], 'bound input changed')
        inputs[spec['path']] = spec['sha256']
    inputs[str(Path(config_path).resolve())] = tiny.sha(config_path)
    prior.shared.validate_resource_contract(config)
    new = {'config':config, 'inputs':inputs, 'selection':prepared['selection'],
           'candidates':prepared['candidates'], 'runtime':prior.shared.runtime_manifest()}
    return new, tiny, prior, source, context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare','run'), required=True)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    prepared, tiny, prior, source, (paths, old, _) = snapshot(config, args.config)
    write = tiny.write
    if args.mode == 'prepare':
        require(not any((HERE / n).exists() for n in ('prepare.json','registration.json','run_started.lock')), 'already prepared')
        write(HERE / 'registration.json', config)
        write(HERE / 'prepare.json', prepared)
        return
    require(not any((HERE / n).exists() for n in ('run_started.lock','failure.json','result.json')), 'attempt already made')
    require(prepared == tiny.read(HERE / 'prepare.json') and config == tiny.read(HERE / 'registration.json'), 'registration changed')
    prior.shared.resource_guard(config)
    write(HERE / 'run_started.lock', {'pid':os.getpid()})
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
        initial_state = prior.cpu.load_small_checkpoint(prior.cpu.checked(parent))['trainable_model']
        require(all(torch.equal(model.state_dict()[n].cpu(),v) for n,v in initial_state.items()), 'parent restore differs')
        names = tiny.read(paths['optimizer_audit'])['trainable_names']
        active = prior.activate_bridge(model, names, initial_state)
        require(not any(n.startswith('language_model.') for n in active), 'language trainable')
        model.eval(); prior.mode_guard(model)
        state = model.state_dict()
        frozen = sorted(set(state)-set(active))
        frozen_before = prior.cpu.tensor_fingerprint(state, frozen)
        active_before = prior.cpu.tensor_fingerprint(state, active)
        teacher_bank = torch.load(tiny.HERE / 'direct_prefix.pt', map_location='cpu', weights_only=False)
        teacher, initial, mask = [teacher_bank[k].to('cuda:0') for k in ('final_prefix','initial_prefix','mask')]
        relative_mse(initial, teacher, initial, mask)
        count = {k:0 for k in BUDGET}
        def prefix_forward(subset):
            batch = collator(prior.base.blind(subset)).to('cuda:0')
            return model._prepare_visual_prefix(model.stage2_model(batch.stage2)['predictions'])
        def measure():
            values, masks = [], []
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                for start in (0,2):
                    p,m = prefix_forward(samples[start:start+2])
                    values.append(p.float().detach().cpu()); masks.append(m.detach().cpu())
                    count['prefix_measurement_stage2_sample_forwards'] += 2
            p,m = torch.cat(values), torch.cat(masks)
            require(torch.equal(m,mask.cpu()), 'prefix mask differs')
            ratios = relative_mse(p,teacher.cpu(),initial.cpu(),m)
            return {'prefix':p,'mask':m,'relative_mse':ratios}
        measurements = {'before':measure()}
        require(torch.allclose(measurements['before']['prefix'], initial.cpu(), rtol=1e-5, atol=1e-5), 'initial prefix mismatch')
        scores, generations = {}, {}
        write(HERE / 'status.json', {'phase':'EVALUATE_BEFORE','update':0}, dynamic=True)
        scores['before'], generations['before'] = tiny.evaluate(model,collator,samples,prepared,prefix=None,mask=None,arm='connector',phase='before',prior=prior,count=count)
        params = [dict(model.named_parameters())[n] for n in active]
        optimizer = torch.optim.AdamW(params,lr=1e-4,weight_decay=.01,betas=(.9,.999),eps=1e-8)
        history, first = [], {}
        for update in range(1,33):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for start in (0,2):
                with torch.enable_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
                    visual, valid = prefix_forward(samples[start:start+2])
                    require(torch.equal(valid, mask[start:start+2]), 'training mask differs')
                    is_first = update == 1 and start == 0
                    if is_first:
                        visual.retain_grad()
                    loss = relative_mse(visual.float(),teacher[start:start+2],initial[start:start+2],valid).mean()
                (loss/2).backward()
                if is_first:
                    require(visual.grad is not None and bool(torch.isfinite(visual.grad).all()) and bool(visual.grad.abs().sum()>0), 'prefix gradient missing')
                    first = {'prefix_grad_finite_nonzero':True,'teacher_grad_none':teacher.grad is None,
                             'frozen_grad_none':all(p.grad is None for n,p in model.named_parameters() if n not in active)}
                    require(all(first.values()), 'gradient audit failed')
                losses.append(float(loss.detach()))
                count['backward_calls'] += 1; count['training_stage2_sample_forwards'] += 2
            require(all(p.grad is None for n,p in model.named_parameters() if n not in active), 'frozen gradient')
            norm = torch.nn.utils.clip_grad_norm_(params,1.)
            require(bool(torch.isfinite(norm)), 'nonfinite gradient')
            optimizer.step(); count['optimizer_updates'] += 1
            history.append({'update':update,'loss':sum(losses)/2,'grad_norm':float(norm)})
            status = {'phase':'TRAIN','update':update,'loss':sum(losses)/2}
            write(HERE / 'history_partial.json',history,dynamic=True)
            write(HERE / 'status.json',status,dynamic=True)
            print(json.dumps(status),flush=True)
        measurements['after'] = measure()
        write(HERE / 'status.json', {'phase':'EVALUATE_AFTER','update':32}, dynamic=True)
        scores['after'], generations['after'] = tiny.evaluate(model,collator,samples,prepared,prefix=None,mask=None,arm='connector',phase='after',prior=prior,count=count)
        state = model.state_dict()
        audit = {'frozen_before':frozen_before,'frozen_after':prior.cpu.tensor_fingerprint(state,frozen),
                 'active_before':active_before,'active_after':prior.cpu.tensor_fingerprint(state,active),
                 'active_names':active,'first_backward':first,'finite':all(bool(torch.isfinite(state[n]).all()) for n in initial_state)}
        audit['frozen_invariant'] = audit['frozen_before'] == audit['frozen_after']
        audit['active_changed'] = audit['active_before'] != audit['active_after']
        require(audit['frozen_invariant'] and audit['active_changed'] and audit['finite'], 'state audit failed')
        require(all(torch.equal(state[n].cpu(),v) for n,v in initial_state.items() if n not in active), 'small frozen bank differs')
        count['stage2_sample_forwards_upper_bound'] = sum(count[k] for k in ('training_stage2_sample_forwards','prefix_measurement_stage2_sample_forwards','candidate_prefix_sample_forwards','fresh_generations'))
        require(count == BUDGET,'budget differs')
        audit['exact_budget'] = True
        require(snapshot(config,args.config)[0] == prepared,'inputs/runtime changed')
        tiny.save_torch(HERE / 'prefix_measurements.pt',measurements)
        tiny.save_torch(HERE / 'connector.pt', {'trainable_model':{n:state[n].detach().cpu() for n in initial_state},'active_names':active})
        for name,payload in [('candidate_scores',scores),('generations',generations),('history',history),('state_audit',audit),('actual_budget',count)]:
            write(HERE / (name+'.json'),payload)
        files = ('registration.json','prepare.json','prefix_measurements.pt','connector.pt','candidate_scores.json','generations.json','history.json','state_audit.json','actual_budget.json')
        write(HERE / 'measurement_seal.json',{'sealed_before_summary':True,'artifacts':{n:tiny.sha(HERE/n) for n in files}})
        before = tiny.summary(scores['before'],generations['before'],records,prior)
        after = tiny.summary(scores['after'],generations['after'],records,prior)
        ratios = {phase:measurements[phase]['relative_mse'].tolist() for phase in ('before','after')}
        result = {'status':'COMPLETE','before':before,'after':after,'prefix_relative_mse':ratios,
                  'diagnostic_gate':gate(after,sum(ratios['after'])/4,audit),'actual':count,'scope':SCOPE,'promote':False}
        write(HERE / 'result.json',result)
        write(HERE / 'status.json',{'phase':'COMPLETE','passed':result['diagnostic_gate']['passed']},dynamic=True)
    except BaseException as exc:
        write(HERE / 'failure.json',{'error_type':type(exc).__name__,'message':str(exc),'automatic_retry':False})
        raise


if __name__ == '__main__':
    main()
