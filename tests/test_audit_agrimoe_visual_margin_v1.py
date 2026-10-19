"""CPU-only independent margin-audit tests using the actual runner contracts."""
import ast
import copy
import inspect
import json
from types import SimpleNamespace

import pytest
import torch

from scripts import audit_agrimoe_visual_margin_v1 as audit
from scripts import tune_agrimoe_visual_margin_v1 as runner


def test_runner_auditor_contracts_match():
    for name in ('SCHEMA', 'TRAINING', 'GROUP_LEARNING_RATES', 'MARGIN_CONTRACT',
                 'ENTITY_CONTRACT', 'BUDGET', 'SCOPE', 'GATE', 'ARMS', 'SEALED_FILES',
                 'COMMON_SEALED_FILES', 'SOURCE_TRAIN_ID_SHA256'):
        assert getattr(audit, name) == getattr(runner, name)
    tree = ast.parse(inspect.getsource(audit))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert all('tune_agrimoe' not in alias.name for alias in node.names)
            assert 'tune_agrimoe' not in (getattr(node, 'module', None) or '')


@pytest.fixture
def records():
    train, raw = [], []
    for i in range(512):
        dataset = 'plants' if i < 256 else 'crops'
        task = 1 if i % 256 < 8 else 0
        answer = ['Tomato', 'This is an apple leaf', 'Yes', ' '.join(['entity'] * 13)][i % 4]
        sid = f'{dataset}::{i}'
        stage = SimpleNamespace(sample_id=sid, semantics=SimpleNamespace(task_id=task),
                                pair_id=f'pair{i}', visual_tokens=torch.tensor([[float(i)]]))
        train.append(SimpleNamespace(stage2=stage, answer=answer))
        if task == 1:
            raw.append({'sample_id': sid, 'stage2_task_id': task, 'dataset': dataset, 'answer': answer})
    prepared = {'train_ids': [s.stage2.sample_id for s in train],
                'train_task_ids': [s.stage2.semantics.task_id for s in train],
                'donor_plan': runner.donor_plan(train)}
    return prepared, {'fixed512_task1_raw_records': raw}


def test_actual_runner_donor_schema_recomputed(records):
    prepared, summary = records
    report = audit.validate_donor_plan(prepared, summary)
    assert report['rows_independently_checked'] == 512
    assert report['eligible_count'] == 8
    assert report['donor_reuse_count'] > 0
    for i, row in enumerate(prepared['donor_plan']['rows']):
        if not row['eligible']:
            assert row['donor_index'] == i


@pytest.mark.parametrize('mutation', ['order', 'signature', 'mask', 'bool_index', 'donor',
                                     'pair', 'hash', 'counts', 'summary', 'tasks'])
def test_donor_mutations_rejected(records, mutation):
    prepared, summary = copy.deepcopy(records)
    rows = prepared['donor_plan']['rows']
    if mutation == 'order': rows[0], rows[1] = rows[1], rows[0]
    elif mutation == 'signature': rows[0]['signature'] = ['apple']
    elif mutation == 'mask': rows[0]['eligible'] = 1
    elif mutation == 'bool_index': rows[2]['donor_index'] = True
    elif mutation == 'donor': rows[0]['donor_id'] = rows[0]['sample_id']
    elif mutation == 'pair': rows[0]['donor_pair_id'] = rows[0]['pair_id']
    elif mutation == 'hash': rows[0]['donor_visual_sha256'] = 'f' * 64
    elif mutation == 'counts': prepared['donor_plan']['donor_reuse_count'] += 1
    elif mutation == 'summary': summary['fixed512_task1_raw_records'][0]['answer'] = 'Apple'
    elif mutation == 'tasks': prepared['train_task_ids'][0] = True
    with pytest.raises(ValueError): audit.validate_donor_plan(prepared, summary)


def test_total_normalized_length_unicode_and_boolean_entities():
    assert not audit.entity_signature('plant ' * 20 + 'ＴＯＭＡＴＯ')
    assert not runner.entity_signature('plant ' * 20 + 'ＴＯＭＡＴＯ')
    assert audit.entity_signature('ＴＯＭＡＴＯ') == {'tomato'}
    assert audit.entity_signature('entity ' * 12) == {'entity'}
    assert not audit.entity_signature('entity ' * 13)
    assert not audit.entity_signature('Yes / No this is a leaf')
    assert audit.entity_signature('THE IMAGE SHOWS AN APPLE') == {'apple'}


def trace(prepared, arm):
    steps = []
    for i in range(64):
        lo = i * 8
        micros = []
        for j in range(4):
            start = lo + j * 2
            rows = prepared['donor_plan']['rows'][start:start+2]
            tasks = prepared['train_task_ids'][start:start+2]
            mask = [r['eligible'] for r in rows]
            positive = torch.tensor([.8, 1.3])
            negative = torch.tensor([.7, 1.9])
            correct = {'per_sample_language_loss': positive, 'moe_loss': torch.tensor(.03),
                       'stage2_loss': torch.tensor(99.)}
            wrong = {'per_sample_language_loss': negative, 'moe_loss': torch.tensor(900.)}
            total, language, vector, mean = runner.margin_objective(correct, wrong, tasks, mask, arm)
            micros.append({'micro': j, 'sample_ids': prepared['train_ids'][start:start+2],
                           'task_ids': tasks, 'eligible_mask': mask,
                           'donor_ids': [r['donor_id'] for r in rows],
                           'raw_per_sample_language_loss': positive.tolist(),
                           'wrong_per_sample_language_loss': negative.tolist(),
                           'margin_vector': vector.tolist(), 'margin_mean': mean.item(),
                           'weighted_total': total.item(), 'wrong_regularizer_weight': 0.,
                           'weighted_language_loss': language.item(), 'moe_loss': .03})
        steps.append({'task_ids': prepared['train_task_ids'][lo:lo+8],
                      'counterfactual_forwards': (i+1)*8, 'micro_trace': micros,
                      'mean_loss': sum(m['weighted_total'] for m in micros)/4, 'moe_loss': .03})
    return steps


@pytest.mark.parametrize('arm', audit.ARMS)
def test_actual_runner_margin_objective_trace_all_micros(records, arm):
    prepared, _ = records
    report = audit.validate_margin_trace(trace(prepared, arm), prepared, arm)
    assert report['micro_formulas_recomputed'] == 256
    assert report['margin_coefficient'] == (.1 if arm == 'visual_margin' else 0.)


@pytest.mark.parametrize('field,value', [('margin_mean', 9.), ('margin_vector', [0., 0.]),
    ('raw_per_sample_language_loss', [float('nan'), 1.]), ('wrong_per_sample_language_loss', [3., 3.]),
    ('eligible_mask', [1, 1]), ('donor_ids', ['bad', 'bad']), ('weighted_total', 9.),
    ('wrong_regularizer_weight', 1.), ('weighted_language_loss', 3.), ('moe_loss', float('inf'))])
def test_margin_trace_mutations_rejected(records, field, value):
    prepared, _ = records
    steps = trace(prepared, 'visual_margin')
    steps[0]['micro_trace'][0][field] = value
    with pytest.raises(ValueError): audit.validate_margin_trace(steps, prepared, 'visual_margin')


def checkpoint_fixture():
    roles = {r: [r] for r in ('bridge', 'lora', 'moe')}
    initial = {r: torch.zeros(2) for r in roles}
    final = {'arm': 'visual_margin', 'updates': 64,
             'trainable_model': {r: torch.ones(2) for r in roles}}
    start = {'arm': 'visual_margin', 'active_names': roles,
             'group_learning_rates': audit.GROUP_LEARNING_RATES['visual_margin'],
             'frozen_names': ['base.weight'], 'fresh_optimizer_state_entries': 0,
             'initial_small_fingerprint': audit.tensor_fingerprint(initial, list(initial)),
             'initial_small_fingerprint_scope': 'small_checkpoint_cpu',
             'frozen_fingerprint_scope': 'full_runtime_frozen', 'trainable_parameter_count': 6,
             'initial_fingerprint': 'a'*64, 'frozen_fingerprint': 'b'*64}
    return initial, final, start, {'unchanged': True, 'before': 'b'*64, 'after': 'b'*64}, roles


def test_full_runtime_not_claimed_as_cpu_checkpoint_verification():
    report = audit.validate_checkpoint(*checkpoint_fixture(), 'visual_margin')
    assert report['full_base_independently_verified'] is False
    assert report['small_tensor_count'] == 3


@pytest.mark.parametrize('mutation', ['small_hash', 'full_conflict', 'frozen_changed', 'shape', 'lr', 'no_change', 'fresh'])
def test_checkpoint_mutations_rejected(mutation):
    initial, final, start, frozen, roles = checkpoint_fixture()
    if mutation == 'small_hash': start['initial_small_fingerprint'] = 'c'*64
    elif mutation == 'full_conflict': start['frozen_names'] = ['bridge']
    elif mutation == 'frozen_changed': frozen['after'] = 'c'*64
    elif mutation == 'shape': final['trainable_model']['bridge'] = torch.ones(3)
    elif mutation == 'lr': start['group_learning_rates'] = {**start['group_learning_rates'], 'moe': 2.5e-5}
    elif mutation == 'no_change': final['trainable_model']['moe'] = initial['moe'].clone()
    elif mutation == 'fresh': start['fresh_optimizer_state_entries'] = 1
    with pytest.raises(ValueError): audit.validate_checkpoint(initial, final, start, frozen, roles, 'visual_margin')


def test_incomplete_seal_fails_before_reference_read(tmp_path):
    config = {'output_dir': str(tmp_path)}
    for name, data in [('result.json', {'status': 'COMPLETE'}),
                       ('pipeline_status.json', {'phase': 'COMPLETE'}), ('registration.json', config)]:
        (tmp_path/name).write_text(json.dumps(data))
    (tmp_path/'exit_code.txt').write_text('0')
    (tmp_path/'prediction_seal.json').write_text(json.dumps({
        'schema': 'agrimoe.visual_margin.seal.v1', 'sealed_before_scoring': True,
        'registration_sha256': audit.sha256_file(tmp_path/'registration.json'), 'artifacts': {}}))
    with pytest.raises(ValueError, match='incomplete'): audit.preflight(tmp_path, config)


def test_real_config_metadata_only_smoke():
    path = audit.ROOT / 'configs/development/agrimoe_visual_margin_20261014_v1.json'
    if not path.exists():
        pytest.skip('operator registration not present')
    config = audit.read_json(path)
    for key, name in [('schema', 'SCHEMA'), ('training', 'TRAINING'), ('scope', 'SCOPE'),
                      ('gate', 'GATE'), ('group_learning_rates', 'GROUP_LEARNING_RATES'),
                      ('margin_contract', 'MARGIN_CONTRACT'), ('entity_contract', 'ENTITY_CONTRACT'),
                      ('budget', 'BUDGET')]:
        assert config[key] == getattr(audit, name) == getattr(runner, name)
    source = audit.read_json(audit.checked(config['source_registration']))
    source_audit = audit.read_json(audit.checked(config['source_audit']))
    prepare_path = audit.resolve(source['output_dir']) / 'prepare.json'
    prepared = audit.read_json(audit.checked({'path': str(prepare_path),
                                            'sha256': source_audit['prepare_sha256']}))
    report = audit.read_json(audit.checked(config['supervision_report']))
    inputs = {str(prepare_path.resolve()): source_audit['prepare_sha256']}
    inputs.update({str(audit.resolve(v['path']).resolve()): v['sha256']
                   for v in report['inputs'].values()})
    # Metadata bindings only: no cache/checkpoint load, no scoring, no output creation.
    audit.verify_source(config, prepared, inputs)
    manifests = config['paper_evidence_manifests']
    assert manifests[:3] == source['paper_evidence_manifests']
    assert sorted(len(audit.read_json(audit.checked(m))['artifacts']) for m in manifests) == [32, 37, 39, 56]


def test_ordered_64_updates_and_actual_lr_rejected_on_drift():
    active = {r: [r] for r in ('bridge', 'lora', 'moe')}
    ids = [str(i) for i in range(512)]
    roles = {r: {'registered_tensors': 1, 'gradient_tensors': 1, 'changed_tensors': 1,
                 'preclip_norm': .1, 'update_norm': .01, 'parameter_norm': 1.} for r in active}
    steps = [{'update': i+1, 'exposures': (i+1)*8, 'sample_ids': ids[i*8:i*8+8],
              'mean_loss': 1., 'moe_loss': .1, 'preclip_global_norm': 1.,
              'roles': copy.deepcopy(roles), 'group_learning_rates': audit.GROUP_LEARNING_RATES['joint']}
             for i in range(64)]
    assert audit.validate_trace(steps, ids, active)['updates'] == 64
    for mutation in ('order', 'lr', 'updates'):
        changed = copy.deepcopy(steps)
        if mutation == 'order': changed[0]['sample_ids'].reverse()
        elif mutation == 'lr': changed[0]['group_learning_rates']['moe'] = 2.5e-5
        else: changed.pop()
        with pytest.raises(ValueError): audit.validate_trace(changed, ids, active)


@pytest.mark.parametrize('field,value', [('gain', .019), ('ci_lower', 0.), ('max_task_drop', -.021)])
def test_independent_gate_rejects_threshold_failures(field, value):
    comparison = {'paired_macro_token_f1': {'gain': .02, 'ci_lower': .001, 'max_task_drop': -.02},
                  'before': {'micro_token_f1': .5}, 'after': {'micro_token_f1': .5}}
    assert audit.gate(comparison)
    changed = copy.deepcopy(comparison)
    changed['paired_macro_token_f1'][field] = value
    assert not audit.gate(changed)
    comparison['after']['micro_token_f1'] = .499
    assert not audit.gate(comparison)
