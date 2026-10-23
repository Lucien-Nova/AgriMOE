"""One bounded expanded-data contract trial: no performance scoring or promotion."""
from __future__ import annotations
import argparse
from pathlib import Path
from scripts import agrimoe_expanded_contract_v2 as p


def optimizer_groups(names, parameters):
    extra = p.shared.prior.EXTRA_NAME
    groups = [{'params': [parameters[n] for n in names if n != extra], 'lr': 1e-5}]
    if extra in names: groups.append({'params': [parameters[extra]], 'lr': 1e-3})
    return groups


def train_arm(model, names, pack, collator, tables, spec, requests, arm, device='cuda:0'):
    import torch
    from contextlib import nullcontext
    from scripts import train_agrimoe_direct_visual_residual_v4 as old
    from scripts.agrimoe_training_targets_v1 import training_batch
    from scripts.agrimoe_accumulated_step_v1 import AccumulatedStepAudit
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
    parameters = dict(model.named_parameters())
    optimizer = torch.optim.AdamW(optimizer_groups(names, parameters), lr=1e-5,
        weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    stepper = AccumulatedStepAudit(model, optimizer, names)
    reports, receipts, semantic_receipts, visual_receipts = [], [], [], []
    for step in range(8):
        def losses():
            for offset in range(4):
                position = step * 4 + offset; index = p.TRAIN_INDICES[position]
                sample = pack['train'][index]; row = pack['metadata']['train'][index]
                batch = training_batch([sample], collator)
                p.shared.require(torch.equal(batch.stage2.visual_tokens[0], sample.stage2.visual_tokens), 'Actual Train visual')
                visual_receipts.append({'kind': 'train', 'arm': arm, 'condition': 'correct',
                    'position': position, 'sample_id': str(sample.stage2.sample_id), 'visual_sha256': visual_sha(sample)})
                batch = batch.to(device)
                semantic = (tables[row['source']].to(device), spec['classes'][row['source']].index(row['entity']), 0.1)
                semantic_receipts.append({'sample_id': str(sample.stage2.sample_id), 'target': semantic[1],
                    'table_sha256': p.shared.legacy.fingerprint({'table': semantic[0].detach().cpu()})})
                requests.begin('train', arm, 'correct', position)
                context = torch.autocast('cuda', dtype=torch.bfloat16) if device.startswith('cuda') else nullcontext()
                with torch.enable_grad(), context:
                    loss, _ = old.full_answer_loss(model, batch, semantic, (sample.answer,), receipts)
                requests.end()
                yield loss
        report = stepper.step(losses)
        by_id = {id(parameters[n]): n for n in names}
        report['optimizer_groups'] = [{'names': [by_id[id(v)] for v in g['params']],
            'lr': g['lr'], 'weight_decay': g['weight_decay'], 'betas': list(g['betas']),
            'eps': g['eps']} for g in optimizer.param_groups]
        reports.append(report)
    states = {n: {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
                  for k, v in optimizer.state.get(parameters[n], {}).items()} for n in names}
    return reports, states, receipts, semantic_receipts, visual_receipts


def worker(config, path):
    import torch
    from scripts import train_agrimoe_direct_visual_residual_v4 as old
    from scripts.agrimoe_training_targets_v1 import training_batch
    from scripts.agrimoe_accumulated_step_v1 import AccumulatedStepAudit
    from scripts.agrimoe_visual_semantic_targets_v1 import build_tables
    from scripts.train_agrimoe_mean_residual_v1 import Requests
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract
    from scripts.agrimoe_arm_integrity_v1 import capture_arm_integrity, assert_arm_integrity
    from scripts.run_agrimoe_track_b import seed_everything

    out = p.validate(config, True)
    p.shared.worker_precheck(config, path, out)
    pack = p.checked_pack(config)
    model, parent, collator, unused_old_pack, crop, blind = p.shared.load_parent(config)
    del unused_old_pack
    roles = p.shared.read(p.shared.legacy.checked(config['bindings']['optimizer_audit']))['trainable_names']
    spec = p.semantic_spec(pack, model.tokenizer)
    with torch.no_grad():
        tables = build_tables(spec, lambda ids: model.language_model.get_input_embeddings()(
            torch.tensor(ids, dtype=torch.long, device='cuda:0')).detach().float().cpu())
    torch.save({'spec': spec, 'tables': tables}, out / 'private_semantic_targets.pt')
    initial = p.shared.legacy.fingerprint(model.state_dict())
    raw, reports, receipts, runtime = {}, {}, {}, {}
    semantic_receipts, visual_receipts = {}, []
    dev = [pack['development'][i] for i in p.DEV_INDICES]
    from scripts.diagnose_agrimoe_visual_path_v1 import build_donors
    donors = build_donors(dev)
    with Requests(model, out / 'partial_request_trace.json') as requests:
        def generate(arm, condition):
            rows = []
            for index, sample in enumerate(dev):
                if condition == 'zero_visual':
                    sample = crop.base.transform_stage2_sample(sample, 'zero_visual')
                if condition == 'wrong_visual':
                    sample = crop.base.transform_stage2_sample(sample, 'wrong_visual', source=dev[donors[index]['donor_index']])
                batch = collator(crop.base.blind([sample]))
                p.shared.require(torch.equal(batch.stage2.visual_tokens[0], sample.stage2.visual_tokens), 'Actual generation visual')
                from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
                visual_receipts.append({'kind': 'gen', 'arm': arm, 'condition': condition, 'position': index,
                    'sample_id': str(sample.stage2.sample_id), 'visual_sha256': visual_sha(sample)})
                batch = batch.to('cuda:0')
                blind.assert_label_blind(batch)
                crop.mode_guard(model)
                requests.begin('gen', arm, condition, index)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    answers = model.generate(batch, max_new_tokens=96, min_new_tokens=2)
                requests.end()
                p.shared.require(len(answers) == 1 and isinstance(answers[0], str), 'Generation shape')
                rows.append({'sample_id': str(sample.stage2.sample_id), 'prediction': answers[0]})
            raw[arm + '_' + condition] = rows
        seed_everything(20261040)
        generate('parent', 'correct')
        for arm in ('control', 'candidate'):
            model.requires_grad_(False)
            for parameter in model.parameters(): parameter.grad = None
            model.load_state_dict(parent, strict=False); model.eval()
            p.shared.require(p.shared.legacy.fingerprint(model.state_dict()) == initial, 'Common fresh parent')
            names = old.active_names(model, roles, arm, parent)
            arm_integrity = capture_arm_integrity(model, names)
            frozen_before = arm_integrity['frozen_sha256']
            seed_everything(20261040)
            reports[arm], states, receipts[arm], semantic_receipts[arm], visuals = train_arm(
                model, names, pack, collator, tables, spec, requests, arm)
            visual_receipts.extend(visuals)
            parameters = dict(model.named_parameters())
            frozen_after = p.shared.legacy.fingerprint({n: v for n, v in model.state_dict().items() if n not in names})
            assert_arm_integrity(model, arm_integrity)
            p.shared.require(frozen_before == frozen_after, 'Frozen model changed')
            torch.save({'trainable_model': {n: model.state_dict()[n].detach().cpu().clone() for n in parent},
                        'optimizer_states': states}, out / (arm + '.pt'))
            runtime[arm] = {'active_names': names, 'frozen_before': frozen_before,
                            'frozen_after': frozen_after, 'initial_full': initial,
                            'controls': arm_integrity['controls'], 'trainable_elements': sum(parameters[n].numel() for n in names)}
            for condition in ('correct', 'zero_visual', 'wrong_visual'): generate(arm, condition)
        trace = requests.records
    for name, value in [('private_raw_generations.json', raw), ('private_step_reports.json', reports),
                        ('private_target_receipts.json', receipts), ('private_semantic_receipts.json', semantic_receipts),
                        ('private_visual_receipts.json', visual_receipts), ('request_trace.json', trace),
                        ('runtime.json', {'arms': runtime, 'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                                          'optimizer_updates': 16, 'backward_calls': 64})]:
        p.shared.write(out / name, value)
    p.shared.write(out / 'measurement_seal.json', {'sealed_before_analysis': True,
                    'artifacts': {n: p.shared.digest(out / n) for n in p.SEALED}})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('validate', 'run', 'worker', 'audit'), default='validate')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--config-sha256'); parser.add_argument('--authorize-gpu-uuid')
    args = parser.parse_args(argv); config = p.shared.read(args.config)
    p.validate(config, args.mode != 'validate')
    if args.mode != 'validate': p.shared.require(args.config_sha256 == p.shared.digest(args.config), 'Explicit config SHA')
    if args.mode == 'run':
        p.shared.run(config, args.config.resolve(), args.authorize_gpu_uuid,
                     'scripts.train_agrimoe_expanded_contract_v2', p.validate)
    elif args.mode == 'worker': worker(config, args.config.resolve())
    elif args.mode == 'audit':
        from scripts.audit_agrimoe_expanded_contract_v2 import audit
        audit(config, args.config_sha256); print('CPU_AUDIT_PASS: integrity only, no performance claim')
    else: print('METADATA_VALID: no model loaded')


if __name__ == '__main__': main()
