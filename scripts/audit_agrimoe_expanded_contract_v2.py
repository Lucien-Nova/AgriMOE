"""Independent CPU reconstruction of expanded smoke receipts; no full-model replay."""
from __future__ import annotations
from pathlib import Path
from scripts import agrimoe_expanded_contract_v2 as p


def audit_training_receipts(pack, tokenizer, records, semantic, spec, tables):
    from scripts.agrimoe_training_targets_v1 import assert_original_answers
    expected, expected_semantic = [], []
    for index in p.TRAIN_INDICES:
        sample = pack['train'][index]; meta = pack['metadata']['train'][index]
        assert_original_answers((sample.answer,), (sample.answer,))
        p.shared.require(sample.stage2.sample_id == meta['sample_id'], 'Original Train identity')
        ids = tokenizer.encode(sample.answer, add_special_tokens=False, truncation=True, max_length=256) + [tokenizer.eos_token_id]
        expected.append({'sample_id': meta['sample_id'], 'answer_token_ids': ids})
        expected_semantic.append({'sample_id': meta['sample_id'],
            'target': spec['classes'][meta['source']].index(meta['entity']),
            'table_sha256': p.shared.legacy.fingerprint({'table': tables[meta['source']]})})
    p.shared.require(set(records) == set(semantic) == {'control', 'candidate'}, 'Receipt arms')
    p.shared.require(all(v == expected for v in records.values()), 'Actual original target receipts differ')
    p.shared.require(all(v == expected_semantic for v in semantic.values()), 'Actual semantic receipts differ')


def expected_trace():
    rows = []
    def generation(arm, condition):
        rows.extend({'kind': 'gen', 'arm': arm, 'condition': condition, 'position': i} for i in range(12))
    generation('parent', 'correct')
    for arm in ('control', 'candidate'):
        rows.extend({'kind': 'train', 'arm': arm, 'condition': 'correct', 'position': i} for i in range(32))
        for condition in ('correct', 'zero_visual', 'wrong_visual'): generation(arm, condition)
    return rows


def audit_trace(trace):
    p.shared.require(len(trace) == 148, 'Request count')
    for row, expected in zip(trace, expected_trace()):
        p.shared.require(set(row) == set(expected) | {'stage2', 'lm'}
            and all(row[k] == v for k, v in expected.items()) and row['stage2'] == 1
            and (1 <= row['lm'] <= 96 if row['kind'] == 'gen' else row['lm'] == 1), 'Request trace differs')


def audit(config, config_sha):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from scripts.agrimoe_visual_semantic_targets_v1 import build_tables
    from scripts.audit_agrimoe_direct_visual_residual_v4 import check_reports
    from scripts.diagnose_agrimoe_visual_path_v1 import build_donors
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
    from scripts.diagnose_agrimoe_visual_dependence import transform_stage2_sample

    out = p.validate(config, True)
    pro, receipt = p.shared.verify_seal_and_receipt(config, config_sha, out, p.SEALED)
    pack = p.checked_pack(config)
    source = p.shared.read(p.shared.legacy.checked(config['bindings']['source_config']))
    qwen = source['qwen']; root = Path(qwen['path'])
    for name, sha in qwen['files'].items(): p.shared.legacy.checked({'path': str(root / name), 'sha256': sha})
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    spec = p.semantic_spec(pack, tokenizer)
    index = p.shared.read(root / 'model.safetensors.index.json')
    shard = index['weight_map']['model.embed_tokens.weight']
    p.shared.require(shard in qwen['files'], 'Embedding shard not pinned')
    with safe_open(str(root / shard), framework='pt', device='cpu') as handle:
        rows = handle.get_slice('model.embed_tokens.weight')
        tables = build_tables(spec, lambda ids: torch.stack([rows[i] for i in ids]))
    saved = torch.load(out / 'private_semantic_targets.pt', map_location='cpu', weights_only=False)
    p.shared.require(saved['spec'] == spec and set(saved['tables']) == set(tables)
                    and all(torch.equal(saved['tables'][s], tables[s]) for s in tables), 'Original embedding prototype differs')
    audit_training_receipts(pack, tokenizer, p.shared.read(out / 'private_target_receipts.json'),
                            p.shared.read(out / 'private_semantic_receipts.json'), spec, tables)
    trace = p.shared.read(out / 'request_trace.json'); audit_trace(trace)
    runtime = p.shared.read(out / 'runtime.json')
    p.shared.require(runtime['optimizer_updates'] == 16 and runtime['backward_calls'] == 64
                    and 0 < runtime['peak_reserved_bytes'] <= 20 * 1024**3, 'Runtime budget')
    parent = torch.load(p.shared.legacy.checked(config['bindings']['parent']), map_location='cpu', weights_only=False)['trainable_model']
    extra = p.shared.prior.EXTRA_NAME
    roles = p.shared.read(p.shared.legacy.checked(config['bindings']['optimizer_audit']))['trainable_names']
    reports = p.shared.read(out / 'private_step_reports.json')
    p.shared.require(set(reports) == set(runtime['arms']) == {'control', 'candidate'}, 'Runtime arms')
    details = {}
    for arm in ('control', 'candidate'):
        saved = torch.load(out / (arm + '.pt'), map_location='cpu', weights_only=False)
        values = saved['trainable_model']; r = runtime['arms'][arm]
        names = roles['bridge'] + roles['lora'] + ([extra] if arm == 'candidate' else [])
        p.shared.require(set(values) == set(parent) | {extra} and r['active_names'] == names, 'Bank whitelist')
        p.shared.require(all(torch.isfinite(v).all() for v in values.values()), 'Nonfinite weights')
        p.shared.require(all(torch.equal(v, values[n]) for n, v in parent.items() if n not in names), 'Frozen bank changed')
        p.shared.require(r['frozen_before'] == r['frozen_after'], 'Full frozen runtime fingerprint')
        if arm == 'control': p.shared.require(torch.count_nonzero(values[extra]) == 0, 'Control W must remain zero')
        else: p.shared.require(torch.count_nonzero(values[extra]) > 0, 'Candidate W unchanged')
        p.shared.require(any(not torch.equal(values[n], parent[n]) for n in roles['lora']), 'LoRA unchanged')
        check_reports(reports[arm], names, saved['optimizer_states'], updates=8)
        groups = [{'names': roles['bridge'] + roles['lora'], 'lr': 1e-5, 'weight_decay': .01, 'betas': [.9, .999], 'eps': 1e-8}]
        if arm == 'candidate': groups.append({'names': [extra], 'lr': 1e-3, 'weight_decay': .01, 'betas': [.9, .999], 'eps': 1e-8})
        p.shared.require(all(row['optimizer_groups'] == groups for row in reports[arm]), 'Optimizer groups differ')
        p.shared.require(r['trainable_elements'] == sum(values[n].numel() for n in names), 'Parameter count')
        details[arm] = {'trainable_elements': r['trainable_elements'], 'residual_l2': float(values[extra].double().norm())}
    p.shared.require(runtime['arms']['control']['initial_full'] == runtime['arms']['candidate']['initial_full'], 'Initial parents differ')
    raw = p.shared.read(out / 'private_raw_generations.json')
    expected_groups = {r['arm'] + '_' + r['condition'] for r in expected_trace() if r['kind'] == 'gen'}
    p.shared.require(set(raw) == expected_groups, 'Generation groups')
    dev = [pack['development'][i] for i in p.DEV_INDICES]
    for rows in raw.values():
        p.shared.require(len(rows) == 12 and all(set(r) == {'sample_id', 'prediction'} and r['sample_id'] == str(s.stage2.sample_id)
                     and isinstance(r['prediction'], str) for r, s in zip(rows, dev)), 'Generation identity')
    donors = build_donors(dev); visuals = []
    for row in expected_trace():
        if row['kind'] == 'train': sample = pack['train'][p.TRAIN_INDICES[row['position']]]
        else:
            sample = dev[row['position']]
            if row['condition'] == 'zero_visual': sample = transform_stage2_sample(sample, 'zero_visual')
            if row['condition'] == 'wrong_visual': sample = transform_stage2_sample(sample, 'wrong_visual', source=dev[donors[row['position']]['donor_index']])
        visuals.append({**row, 'sample_id': str(sample.stage2.sample_id), 'visual_sha256': visual_sha(sample)})
    actual_visuals = p.shared.read(out / 'private_visual_receipts.json')
    # Generation receipts are emitted immediately; training receipts append after each arm.
    # Both still follow parent/train/controlconditions/train/candidateconditions trace order.
    p.shared.require(actual_visuals == visuals, 'Actual collated visual receipts differ')
    summary = {'status': 'CPU_AUDIT_PASS', 'purpose': 'expanded_data_integrity_only',
               'optimizer_updates': 16, 'backward_calls': 64, 'generation_requests': 84,
               'actual_training_target_receipts_verified': 64, 'semantic_receipts_verified': 64,
               'actual_visual_receipts_verified': 148, 'training': details,
               'elapsed_seconds': receipt['elapsed_seconds'], 'source_commit': pro['project_commit'],
               'controller_commit': pro['controller_commit'], 'config_sha256': config_sha,
               'promote': False, 'claim_sota': False, 'independent_confirmation': False,
               'performance_scoring_performed': False, 'limitation': 'CPUreceipts/sealedbanks,not independentGPUweightreplay'}
    p.shared.write(out / 'audit_summary.json', summary)
    return summary
