"""Preregistered Train-only prefix-interface and connector learnability checks."""
from __future__ import annotations
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
SCHEMA = 'agrimoe.tiny_prefix_learnability.v1'
SEED = 20261016
ARMS = ('direct_prefix', 'connector')
CONDITIONS = ('correct', 'zero_visual', 'wrong_visual')
TRAINING = {'updates_per_arm': 32, 'micro_batch_size': 2, 'gradient_accumulation': 2,
            'effective_batch_size': 4, 'exposures_per_arm': 128, 'seed': SEED,
            'direct_lr': .01, 'direct_weight_decay': 0., 'connector_lr': 1e-4,
            'connector_weight_decay': .01, 'betas': [.9, .999], 'eps': 1e-8,
            'max_grad_norm': 1., 'capacity_factor': 2., 'auxiliary_weight': 0.,
            'model_mode': 'eval_with_grad', 'gradient_checkpointing': False,
            'objective': 'sample_mean_crop_token_ce', 'checkpoint_rule': 'fixed_final_32'}
BUDGET = {'initialization_stage2_sample_forwards': 4,
          'training_teacher_forced_sample_forwards': 256,
          'candidate_teacher_forced_sample_forwards': 384,
          'candidate_prefix_sample_forwards': 48, 'fresh_generations': 48,
          'stage2_sample_forwards_upper_bound': 356, 'backward_calls': 128,
          'optimizer_updates': 64, 'old_probe_forwards': 0}
GATE = {'correct_rank_ge': .75, 'correct_minus_zero_ge': .25,
        'correct_minus_wrong_ge': .25, 'promote': False}
SCOPE = {'train_only': True, 'old_probe_used': False, 'development_used': False,
         'formal_test_used': False, 'native_references_read': False,
         'independent_confirmation': False, 'promote': False, 'sft_started': False,
         'data_expansion_started': False, 'automatic_retry': False}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, payload, dynamic=False):
    path = Path(path)
    require(dynamic or not path.exists(), f'artifact exists: {path.name}')
    require(not dynamic or path.name in ('history_partial.json', 'status.json'), 'immutable artifact')
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('x') as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def load_prior(spec):
    require(sha(spec['path']) == spec['sha256'], 'prior code changed')
    spec_obj = importlib.util.spec_from_file_location('immutable_crop_alignment', spec['path'])
    module = importlib.util.module_from_spec(spec_obj)
    spec_obj.loader.exec_module(module)
    return module


def select_rows(rows):
    result = []
    for source in sorted({r['source'] for r in rows}):
        entities = sorted({r['entity'] for r in rows if r['source'] == source})[:2]
        require(len(entities) == 2, 'two entities per source required')
        for entity in entities:
            group = [r for r in rows if r['source'] == source and r['entity'] == entity]
            result.append(min(group, key=lambda r: hashlib.sha256(
                f"{SEED}:{r['sample_id']}".encode()).hexdigest()))
    require(len(result) == 4 and len({r['sample_id'] for r in result}) == 4, 'four unique rows required')
    return result


def snapshot(config, config_path):
    require(config['schema'] == SCHEMA and config['training'] == TRAINING and
            config['budget'] == BUDGET and config['gate'] == GATE and config['scope'] == SCOPE,
            'fixed experiment contract differs')
    require(Path(config['output_dir']).resolve() == HERE, 'separate output required')
    require({Path(v['path']).resolve() for v in config['code'].values()} ==
            {HERE / 'run_probe.py', HERE / 'test_probe.py'}, 'local code binding differs')
    require(Path(config['protocol']['path']).resolve() == HERE / 'protocol.md', 'protocol binding differs')
    prior = load_prior(config['prior_code'])
    prior.shared.validate_resource_contract(config)
    inputs = {}
    prior.collect_specs(config, inputs)
    old_path = prior.cpu.checked(config['prior_registration'])
    old_config = read(old_path)
    old_prepared, source, context = prior.snapshot(old_config, old_path)
    require(old_prepared == read(prior.HERE / 'prepare.json'), 'old prepare changed')
    require(read(prior.HERE / 'completion_audit.json')['status'] == 'AUDIT_PASS', 'old audit missing')
    require((prior.HERE / 'exit_code.txt').read_text().strip() == '0', 'old run incomplete')
    inputs.update(old_prepared['inputs'])
    for filename in ('prepare.json', 'completion_audit.json', 'result.json', 'alignment_seal.json'):
        path = prior.HERE / filename
        inputs[str(path.resolve())] = sha(path)
    config_path = Path(config_path).resolve()
    inputs[str(config_path)] = sha(config_path)
    records = select_rows(old_prepared['metadata']['train'])
    full_ids = [r['sample_id'] for r in old_prepared['metadata']['train']]
    indices = [full_ids.index(r['sample_id']) for r in records]
    donors = [next(j for j, other in enumerate(records) if j != i and other['source'] == row['source'])
              for i, row in enumerate(records)]
    selection = {'records': records, 'indices': indices, 'donors': donors,
                 'rule': 'source_sorted_first_two_entities_min_sha256_seed_colon_sample_id'}
    prepared = {'config': config, 'runtime': prior.shared.runtime_manifest(), 'inputs': inputs,
                'selection': selection, 'candidates': old_prepared['candidates']}
    return prepared, prior, source, context


def prepare(config, config_path):
    require(not any((HERE / n).exists() for n in ('prepare.json', 'registration.json', 'run_started.lock', 'failure.json')),
            'registration already attempted')
    prepared, _, _, _ = snapshot(config, config_path)
    write(HERE / 'registration.json', config)
    write(HERE / 'prepare.json', prepared)


@contextmanager
def temporary_prefix(model, prefix, mask):
    # Restore the original instance attribute topology, not merely a bound method.
    own = '_prepare_visual_prefix' in model.__dict__
    original = model.__dict__.get('_prepare_visual_prefix')
    model._prepare_visual_prefix = lambda predictions: (prefix, mask)
    try:
        yield
    finally:
        if own:
            model._prepare_visual_prefix = original
        else:
            del model._prepare_visual_prefix


def prefix_condition(prefix, mask, indices, donors, condition):
    chosen = prefix[indices]
    if condition == 'zero_visual':
        chosen = torch.zeros_like(chosen)
    elif condition == 'wrong_visual':
        chosen = prefix[[donors[i] for i in indices]]
    else:
        require(condition == 'correct', 'unknown condition')
    return chosen, mask[indices]


def gate(after, audit):
    checks = {'correct_rank': after['correct']['crop_accuracy'] >= .75,
              'correct_minus_zero': after['correct']['crop_accuracy'] - after['zero_visual']['crop_accuracy'] >= .25,
              'correct_minus_wrong': after['correct']['crop_accuracy'] - after['wrong_visual']['crop_accuracy'] >= .25,
              **{k: audit[k] is True for k in ('finite', 'active_changed', 'frozen_invariant', 'exact_budget')}}
    return {'passed': all(checks.values()), 'checks': checks, 'diagnostic_only': True, 'promote': False}


def summary(scores, generated, records, prior):
    result = {}
    for condition, rows in scores.items():
        item = prior.base.metrics.rank_summary(rows)
        raw = generated[condition]
        require([r['sample_id'] for r in raw] == [r['sample_id'] for r in records], 'raw ordering differs')
        em = [prior.cpu.normalized_exact_match(r['prediction'], m['answer']) for r, m in zip(raw, records)]
        f1 = [prior.cpu.answer_token_f1(r['prediction'], m['answer']) for r, m in zip(raw, records)]
        nll = [r['crop_nll'][r['candidate_entities'].index(r['entity'])] for r in rows]
        item.update(free_em=sum(em)/4, free_f1=sum(f1)/4, target_crop_nll=sum(nll)/4)
        for source in item['per_source']:
            inds = [i for i, r in enumerate(records) if r['source'] == source]
            item['per_source'][source].update(free_em=sum(em[i] for i in inds)/2,
                free_f1=sum(f1[i] for i in inds)/2, target_crop_nll=sum(nll[i] for i in inds)/2)
        result[condition] = item
    return result


def evaluate(model, collator, samples, prepared, prefix, mask, arm, phase, prior, count):
    scores, raw = {}, {}
    records, donors = prepared['selection']['records'], prepared['selection']['donors']
    for condition in CONDITIONS:
        scores[condition], raw[condition] = [], []
        for start in (0, 2):
            inds = list(range(start, start + 2))
            subset = [samples[i] for i in inds]
            if arm == 'connector':
                subset = [prior.base.transform_stage2_sample(s, condition, source=samples[donors[i]])
                          for i, s in zip(inds, subset)]
                patch = nullcontext()
            else:
                visual, valid = prefix_condition(prefix, mask, inds, donors, condition)
                patch = temporary_prefix(model, visual, valid)
            batch = collator(prior.base.blind(subset)).to('cuda:0')
            with patch, torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                scores[condition].extend(prior.base.score_candidates(model, batch, records[start:start+2], prepared['candidates']))
                predictions = model.generate(batch, max_new_tokens=96, min_new_tokens=2)
            require(len(predictions) == 2, 'generation count differs')
            raw[condition].extend({'sample_id': r['sample_id'], 'prediction': str(p)}
                                 for r, p in zip(records[start:start+2], predictions))
            count['candidate_teacher_forced_sample_forwards'] += 16
            count['candidate_prefix_sample_forwards'] += 2
            count['fresh_generations'] += 2
        print(f'{arm} {phase} {condition}:4 samples', flush=True)
    return scores, raw


def save_torch(path, value):
    with path.open('xb') as stream:
        torch.save(value, stream)


def run(config, config_path):
    require(not any((HERE / n).exists() for n in ('run_started.lock', 'failure.json', 'result.json')),
            'run already attempted')
    prepared = read(HERE / 'prepare.json')
    current, prior, source, (paths, old, _) = snapshot(config, config_path)
    require(current == prepared and read(HERE / 'registration.json') == config, 'prepared inputs changed')
    prior.shared.resource_guard(config)
    write(HERE / 'run_started.lock', {'pid': os.getpid()})
    try:
        from scripts.diagnose_agrimoe_supervision import normalized_uuid
        from scripts.run_agrimoe_track_b import seed_everything
        require(torch.cuda.device_count() == 1 and normalized_uuid(torch.cuda.get_device_properties(0).uuid) ==
                config['resource']['gpu_uuid'], 'CUDA device differs')
        prior.shared.apply_allocator_cap(config)
        pack = torch.load(prior.cpu.checked(source['source_pack']), map_location='cpu', weights_only=False)
        records = prepared['selection']['records']
        samples = [pack['train'][i] for i in prepared['selection']['indices']]
        require([prior.base.science.sample_id(s) for s in samples] == [r['sample_id'] for r in records], 'pack identity differs')
        require(all(s.answer == r['answer'] for s, r in zip(samples, records)), 'original answers changed')
        parent = source['banks']['parent']
        model, bank, collator = prior.shared.build(paths, old, {'parent': parent, 'adapted': parent})
        del bank
        prior.disable_language_checkpointing(model)
        initial = prior.cpu.load_small_checkpoint(prior.cpu.checked(parent))['trainable_model']
        names = read(paths['optimizer_audit'])['trainable_names']
        contracts = [prior.base.token_contract(model.tokenizer, s.answer, r['entity'], model.max_answer_tokens)
                     for s, r in zip(samples, records)]
        for choices in prepared['candidates'].values():
            for choice in choices:
                prior.base.token_contract(model.tokenizer, choice['answer'], choice['entity'], model.max_answer_tokens)
        write(HERE / 'token_contracts.json', contracts)
        count = {k: 0 for k in BUDGET}
        prefixes, masks = [], []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for start in (0, 2):
                batch = collator(prior.base.blind(samples[start:start+2])).to('cuda:0')
                visual, valid = model._prepare_visual_prefix(model.stage2_model(batch.stage2)['predictions'])
                prefixes.append(visual.float().detach().clone()); masks.append(valid.detach().clone())
                count['initialization_stage2_sample_forwards'] += 2
        require(prefixes[0].shape[1:] == prefixes[1].shape[1:], 'prefix shapes differ')
        init_prefix, mask = torch.cat(prefixes), torch.cat(masks)
        for i, donor in enumerate(prepared['selection']['donors']):
            require(torch.equal(mask[i], mask[donor]), 'donor mask/length differs')
        scores, generated, histories, audits = {}, {}, {}, {}
        for arm in ARMS:
            seed_everything(SEED)
            model.requires_grad_(False)
            for p in model.parameters():
                p.grad = None
            model.load_state_dict(initial, strict=False)
            require(all(torch.equal(model.state_dict()[n].cpu(), v) for n, v in initial.items()), 'parent restore differs')
            model.eval(); prior.mode_guard(model)
            prefix = torch.nn.Parameter(init_prefix.clone()) if arm == 'direct_prefix' else init_prefix
            active = [] if arm == 'direct_prefix' else prior.activate_bridge(model, names, initial)
            params = [prefix] if arm == 'direct_prefix' else [dict(model.named_parameters())[n] for n in active]
            frozen = sorted(set(model.state_dict()) - set(active))
            frozen_before = prior.cpu.tensor_fingerprint(model.state_dict(), frozen)
            active_state = lambda: {'prefix': prefix} if arm == 'direct_prefix' else {n: model.state_dict()[n] for n in active}
            active_before = prior.cpu.tensor_fingerprint(active_state(), list(active_state()))
            scores[arm], generated[arm] = {}, {}
            write(HERE / 'status.json', {'phase': 'EVALUATE_BEFORE', 'arm': arm, 'update': 0}, dynamic=True)
            scores[arm]['before'], generated[arm]['before'] = evaluate(model, collator, samples, prepared, prefix, mask, arm, 'before', prior, count)
            require(frozen_before == prior.cpu.tensor_fingerprint(model.state_dict(), frozen), 'baseline changed frozen state')
            lr = .01 if arm == 'direct_prefix' else 1e-4
            optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0. if arm == 'direct_prefix' else .01,
                                          betas=(.9, .999), eps=1e-8)
            require(len(optimizer.state) == 0, 'optimizer not fresh')
            histories[arm], first = [], {}
            for update in range(1, 33):
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for start in (0, 2):
                    batch = collator([prior.sanitize_sample(s, format_question=True) for s in samples[start:start+2]]).to('cuda:0')
                    patch = temporary_prefix(model, prefix[start:start+2], mask[start:start+2]) if arm == 'direct_prefix' else nullcontext()
                    first_micro = update == 1 and start == 0
                    with torch.enable_grad(), patch, torch.autocast('cuda', dtype=torch.bfloat16):
                        loss = prior.crop_forward(model, batch, contracts[start:start+2], first if first_micro else None)
                    (loss / 2).backward()
                    if first_micro:
                        prior.first_backward_audit(model, names, first)
                    losses.append(float(loss.detach()))
                    count['backward_calls'] += 1; count['training_teacher_forced_sample_forwards'] += 2
                require(all(p.grad is None for n, p in model.named_parameters() if n not in active), 'frozen gradient')
                require(any(p.grad is not None for p in params), 'missing gradients')
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                require(float(norm) > 0, 'zero active gradient')
                optimizer.step()
                require(all(bool(torch.isfinite(p).all()) for p in params), 'nonfinite active state')
                count['optimizer_updates'] += 1
                histories[arm].append({'update': update, 'exposures': update * 4,
                    'sample_ids': [r['sample_id'] for r in records], 'micro_crop_losses': losses,
                    'mean_crop_loss': sum(losses)/2, 'preclip_norm': float(norm)})
                status = {'phase': 'TRAIN', 'arm': arm, 'update': update, 'mean_crop_loss': sum(losses)/2}
                write(HERE / 'history_partial.json', histories, dynamic=True)
                write(HERE / 'status.json', status, dynamic=True)
                print(json.dumps(status), flush=True)
            write(HERE / 'status.json', {'phase': 'EVALUATE_AFTER', 'arm': arm, 'update': 32}, dynamic=True)
            scores[arm]['after'], generated[arm]['after'] = evaluate(model, collator, samples, prepared, prefix, mask, arm, 'after', prior, count)
            frozen_after = prior.cpu.tensor_fingerprint(model.state_dict(), frozen)
            active_after = prior.cpu.tensor_fingerprint(active_state(), list(active_state()))
            audits[arm] = {'frozen_before': frozen_before, 'frozen_after': frozen_after,
                'active_before': active_before, 'active_after': active_after,
                'active_names': ['external_prefix'] if arm == 'direct_prefix' else active,
                'frozen_names': frozen, 'first_backward': first, 'finite': True,
                'active_changed': active_before != active_after, 'frozen_invariant': frozen_before == frozen_after}
            require(audits[arm]['active_changed'] and audits[arm]['frozen_invariant'], 'state invariant failed')
            if arm == 'direct_prefix':
                save_torch(HERE / 'direct_prefix.pt', {'initial_prefix': init_prefix.cpu(), 'final_prefix': prefix.detach().cpu(), 'mask': mask.cpu()})
            else:
                save_torch(HERE / 'connector.pt', {'trainable_model': {n: model.state_dict()[n].detach().cpu() for n in initial}, 'active_names': active})
            del optimizer, params
        count['stage2_sample_forwards_upper_bound'] = sum(count[k] for k in
            ('initialization_stage2_sample_forwards', 'training_teacher_forced_sample_forwards', 'candidate_prefix_sample_forwards', 'fresh_generations'))
        require(count == BUDGET, 'operation budget differs')
        require(snapshot(config, config_path)[0] == prepared, 'input/runtime changed during run')
        for audit in audits.values():
            audit['exact_budget'] = True
        write(HERE / 'candidate_scores.json', scores); write(HERE / 'generations.json', generated)
        write(HERE / 'history.json', histories); write(HERE / 'state_audit.json', audits)
        files = ('registration.json', 'prepare.json', 'token_contracts.json', 'candidate_scores.json', 'generations.json',
                 'history.json', 'state_audit.json', 'direct_prefix.pt', 'connector.pt')
        write(HERE / 'measurement_seal.json', {'sealed_before_summary': True, 'artifacts': {n: sha(HERE / n) for n in files}})
        result = {'status': 'COMPLETE', 'arms': {}, 'actual': count, 'scope': SCOPE, 'promote': False}
        for arm in ARMS:
            before = summary(scores[arm]['before'], generated[arm]['before'], records, prior)
            after = summary(scores[arm]['after'], generated[arm]['after'], records, prior)
            result['arms'][arm] = {'before': before, 'after': after, 'diagnostic_gate': gate(after, audits[arm])}
        write(HERE / 'result.json', result)
        write(HERE / 'status.json', {'phase': 'COMPLETE', 'gates': {a: result['arms'][a]['diagnostic_gate']['passed'] for a in ARMS}}, dynamic=True)
    except BaseException as exc:
        write(HERE / 'failure.json', {'error_type': type(exc).__name__, 'message': str(exc), 'automatic_retry': False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--mode', choices=('prepare', 'run'), required=True)
    args = parser.parse_args()
    (prepare if args.mode == 'prepare' else run)(read(args.config), args.config)


if __name__ == '__main__':
    main()
