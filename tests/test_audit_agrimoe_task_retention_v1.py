import copy
import json

import pytest
import torch

from scripts import audit_agrimoe_task_retention_v1 as audit
from scripts import tune_agrimoe_task_retention_v1 as runner


def test_runner_auditor_contracts_match():
    for name in ('TRAINING', 'GROUP_LEARNING_RATES', 'WEIGHT_CONTRACT', 'SCOPE', 'GATE', 'ARMS', 'SEALED_FILES'):
        assert getattr(audit, name) == getattr(runner, name)


def trace(arm):
    tasks = [0, 0, 1, 2, 3, 4, 5, 1] * 64
    ids = [str(i) for i in range(512)]
    weights, norm = audit.weight_contract(tasks, arm)
    steps = []
    for i in range(64):
        lo = i * 8
        micros = []
        for j in range(4):
            start = lo + j * 2
            w = weights[start:start+2]
            raw = [0.8, 1.3]
            language = sum(x * v for x, v in zip(raw, w)) / 2 / norm
            micros.append({'micro': j, 'sample_ids': ids[start:start+2],
                           'task_ids': tasks[start:start+2], 'weights': w, 'normalizer': norm,
                           'raw_per_sample_language_loss': raw,
                           'weighted_per_sample_language_loss': [x*v for x, v in zip(raw, w)],
                           'weighted_language_loss': language, 'moe_loss': .03})
        steps.append({'task_ids': tasks[lo:lo+8], 'weights': weights[lo:lo+8], 'normalizer': norm,
                      'micro_trace': micros, 'mean_loss': sum(m['weighted_language_loss']+.03 for m in micros)/4,
                      'moe_loss': .03})
    return steps, {'train_task_ids': tasks, 'train_ids': ids}


@pytest.mark.parametrize('arm', audit.ARMS)
def test_trace_formulas_and_no_target_micro_use_fixed_normalizer(arm):
    steps, prepared = trace(arm)
    report = audit.validate_weight_trace(steps, prepared, arm)
    assert report['micro_formulas_recomputed'] == 256
    assert report['fixed_train_normalizer'] == (1 if arm == 'joint' else 1.25)
    if arm == 'plant_weight2':
        assert steps[0]['micro_trace'][0]['weighted_language_loss'] == pytest.approx(1.05/1.25)


@pytest.mark.parametrize('field,value', [('normalizer',1.), ('weights',[1.,2.]),
                                        ('weighted_language_loss',9.), ('moe_loss',float('nan')),
                                        ('sample_ids',['wrong','wrong'])])
def test_changed_trace_fails(field, value):
    steps, prepared = trace('plant_weight2')
    steps[0]['micro_trace'][0][field] = value
    with pytest.raises(ValueError):
        audit.validate_weight_trace(steps, prepared, 'plant_weight2')


def fixture_checkpoint():
    roles = {r:[r] for r in ('bridge','lora','moe')}
    initial = {r:torch.zeros(2) for r in roles}
    final = {'arm':'joint', 'updates':64, 'trainable_model':{r:torch.ones(2) for r in roles}}
    start = {'arm':'joint', 'active_names':roles, 'group_learning_rates':audit.GROUP_LEARNING_RATES['joint'],
             'frozen_names':['base.weight'], 'fresh_optimizer_state_entries':0,
             'initial_small_fingerprint':audit.tensor_fingerprint(initial,list(initial)),
             'initial_small_fingerprint_scope':'small_checkpoint_cpu',
             'frozen_fingerprint_scope':'full_runtime_frozen','trainable_parameter_count':6,
             'initial_fingerprint':'a'*64, 'frozen_fingerprint':'b'*64}
    frozen = {'unchanged':True, 'before':'b'*64, 'after':'b'*64}
    return initial, final, start, frozen, roles


def test_full_runtime_and_small_cpu_scope_are_distinct():
    args = fixture_checkpoint()
    report = audit.validate_checkpoint(*args, 'joint')
    assert report['full_base_independently_verified'] is False
    assert report['small_tensor_count'] == 3


@pytest.mark.parametrize('mutation', ['small_hash','full_conflict','frozen_changed','shape','lr','no_change'])
def test_checkpoint_rejects_mutations(mutation):
    initial, final, start, frozen, roles = fixture_checkpoint()
    if mutation == 'small_hash': start['initial_small_fingerprint'] = 'c'*64
    if mutation == 'full_conflict': start['frozen_names'] = ['bridge']
    if mutation == 'frozen_changed': frozen['after'] = 'c'*64
    if mutation == 'shape': final['trainable_model']['bridge'] = torch.ones(3)
    if mutation == 'lr': start['group_learning_rates'] = {**start['group_learning_rates'], 'moe':2.5e-5}
    if mutation == 'no_change': final['trainable_model']['moe'] = initial['moe'].clone()
    with pytest.raises(ValueError): audit.validate_checkpoint(initial, final, start, frozen, roles, 'joint')


@pytest.mark.parametrize('bad', [True, -1, 6, 1.3])
def test_unknown_tasks_fail(bad):
    with pytest.raises(ValueError): audit.weight_contract([bad]*512, 'plant_weight2')


def test_seal_rejects_missing_artifact_before_references(tmp_path):
    config = {'output_dir':str(tmp_path)}
    def put(name, data): (tmp_path/name).write_text(json.dumps(data))
    put('result.json', {'status':'COMPLETE'}); put('pipeline_status.json', {'phase':'COMPLETE'})
    put('registration.json', config); (tmp_path/'exit_code.txt').write_text('0')
    put('prediction_seal.json', {'sealed_before_scoring':True,
                                'registration_sha256':audit.sha256_file(tmp_path/'registration.json'),
                                'artifacts':{}})
    with pytest.raises(ValueError, match='incomplete'): audit.preflight(tmp_path, config)
