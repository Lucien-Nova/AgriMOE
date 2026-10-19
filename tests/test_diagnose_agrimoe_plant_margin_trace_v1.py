import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    'plant_margin_trace', Path(__file__).resolve().parents[1]
    / 'scripts/diagnose_agrimoe_plant_margin_trace_v1.py')
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def sealed(tmp_path):
    base, plant = tmp_path / 'run', tmp_path / 'plant'
    base.mkdir(); plant.mkdir()
    (base / 'exit_code.txt').write_text('0\n')
    scope = {'formal_test_used': False, 'native_references_read': False,
             'development_only': True, 'previously_consumed': True,
             'consumed_development_read': True}
    prepared = {'train_ids': [f'train::{i}' for i in range(512)],
                'calibration_ids': [f'dev::{i}' for i in range(256)],
                'margin_contract': {'task_id': 1, 'margin': .1, 'coefficient': .1,
                                    'wrong_regularizer_weight': 0.0}}
    write(base / 'prepare.json', prepared)
    write(base / 'registration.json', {'registered': True})
    for name in ('report.json', 'rows.json', 'train_summary.json'):
        write(plant / name, {'scope': scope})
    report = {'scope': scope, 'outputs': {'rows.json': {
        'sha256': diagnostic.digest(plant / 'rows.json')}}}
    write(plant / 'report.json', report)
    hashes = {name: diagnostic.digest(plant / name) for name in
              ('report.json', 'rows.json', 'train_summary.json')}
    write(plant / 'paper_evidence_manifest.json', {'artifacts': [
        {'path': str(plant / name), 'sha256': h} for name, h in hashes.items()]})
    result = {'status': 'COMPLETE', 'scope': scope,
              'train_id_sha256': diagnostic.identity(prepared['train_ids']),
              'calibration_id_sha256': diagnostic.identity(prepared['calibration_ids']),
              'supervision_report': {'sha256': hashes['report.json']},
              'train_summary': {'sha256': hashes['train_summary.json']}}
    write(base / 'result.json', result)
    seal = {'schema': 'agrimoe.visual_margin.seal.v1', 'sealed_before_scoring': True,
            'registration_sha256': diagnostic.digest(base / 'registration.json'),
            'cohort_id_sha256': result['calibration_id_sha256'],
            'artifacts': {'prepare.json': diagnostic.digest(base / 'prepare.json')}}
    write(base / 'prediction_seal.json', seal)
    audit = {'status': 'AUDIT_PASS', 'scope': scope,
             'joint_seal_sha256': diagnostic.digest(base / 'prediction_seal.json'),
             'registration_sha256': seal['registration_sha256'],
             'config_sha256': seal['registration_sha256'], 'sealed_artifacts': seal['artifacts'],
             'result_sha256': diagnostic.digest(base / 'result.json'),
             'prepare_sha256': diagnostic.digest(base / 'prepare.json')}
    write(base / 'completion_audit.json', audit)
    return base, plant


def test_verified_inputs(sealed):
    prepared, verified = diagnostic.verify_inputs(*sealed)
    assert len(prepared['train_ids']) == 512
    assert 'plant/rows.json' in verified


@pytest.mark.parametrize('case', ['exit', 'audit', 'seal', 'artifact', 'plant', 'scope'])
def test_fail_closed(sealed, case):
    base, plant = sealed
    if case == 'exit':
        (base / 'exit_code.txt').write_text('1')
    elif case == 'audit':
        audit = diagnostic.read(base / 'completion_audit.json')
        audit['status'] = 'FAIL'
        write(base / 'completion_audit.json', audit)
    elif case == 'seal':
        seal = diagnostic.read(base / 'prediction_seal.json')
        seal['sealed_before_scoring'] = False
        write(base / 'prediction_seal.json', seal)
    elif case == 'artifact':
        (base / 'prepare.json').write_text('{}')
    elif case == 'plant':
        (plant / 'rows.json').write_text('{}')
    else:
        audit = diagnostic.read(base / 'completion_audit.json')
        audit['scope']['formal_test_used'] = True
        write(base / 'completion_audit.json', audit)
    with pytest.raises(ValueError):
        diagnostic.verify_inputs(base, plant)


def test_path_escape_rejected(tmp_path):
    with pytest.raises(ValueError, match='escapes'):
        diagnostic.safe_artifact(tmp_path, '../forbidden.json')


def test_scores_and_distribution_no_species_alias():
    assert diagnostic.score('This is a TOMATO leaf!', 'this is a tomato leaf.') == {'em': 1, 'f1': 1.0}
    assert diagnostic.score('maize', 'corn')['em'] == 0
    stats = diagnostic.concentration(['Tomato!', 'tomato', 'Apple'])
    assert stats['top1'] == 'tomato'
    assert stats['top1_fraction'] == pytest.approx(2 / 3)
    assert stats['hhi'] == pytest.approx(5 / 9)


def test_transitions_keep_sample_identity():
    rows = [{'sample_id': str(i), 'scores': {'a': {'em': a, 'f1': a},
                                           'b': {'em': b, 'f1': b}}}
            for i, (a, b) in enumerate([(1, 0), (0, 1), (1, 1), (0, 0)])]
    stats = diagnostic.transition(rows, 'a', 'b')
    assert set(stats['counts'].values()) == {1}
    assert stats['f1_degraded'] == stats['f1_improved'] == 1
    assert stats['per_sample'][0]['sample_id'] == '0'
    assert stats['per_sample'][0]['transition'] == 'correct_to_wrong'


def trace_fixture():
    updates, ids, plans, tasks = [], [], [], []
    for step in range(1, 65):
        micros = []
        for micro in range(4):
            batch_ids = [f'source::{(step - 1) * 8 + micro * 2 + i}' for i in range(2)]
            ids.extend(batch_ids); tasks.extend([1, 0])
            plans.extend({'sample_id': sid, 'eligible': i == 0, 'donor_id': sid}
                         for i, sid in enumerate(batch_ids))
            micros.append({'micro': micro, 'sample_ids': batch_ids, 'task_ids': [1, 0],
                           'eligible_mask': [True, False], 'donor_ids': batch_ids,
                           'correct_per_sample_language_loss': [.2, .4],
                           'wrong_per_sample_language_loss': [.25, .4],
                           'raw_per_sample_language_loss': [.2, .4], 'margin_vector': [.05, 0.]})
        updates.append({'update': step, 'micro_trace': micros,
                        'sample_ids': ids[-8:], 'task_ids': tasks[-8:]})
    return updates, {'train_ids': ids, 'train_task_ids': tasks, 'donor_plan': {'rows': plans}}


def test_trace_eligible_denominator_and_windows():
    updates, prepared = trace_fixture()
    rows = diagnostic.flatten_trace(updates, prepared)
    stats = diagnostic.loss_summary(rows)
    assert stats['n'] == 512 and stats['eligible_n'] == 256
    assert stats['eligible_margin_active_fraction'] == 1
    assert stats['eligible_hinge_mean'] == pytest.approx(.05)
    assert stats['hinge_mean_all_samples'] == pytest.approx(.025)
    assert stats['eligible_wrong_minus_correct_mean'] == pytest.approx(.05)
    assert len([r for r in rows if r['update'] <= 16]) == 128
    assert len([r for r in rows if r['update'] >= 49]) == 128
    assert diagnostic.loss_summary([])['eligible_margin_active_fraction'] is None


@pytest.mark.parametrize('case', ['nan', 'hinge', 'ids', 'mask', 'order'])
def test_trace_rejects_misalignment_and_nonfinite(case):
    updates, prepared = trace_fixture()
    micro = updates[0]['micro_trace'][0]
    if case == 'nan':
        micro['correct_per_sample_language_loss'][0] = float('nan')
    elif case == 'hinge':
        micro['margin_vector'][0] = 0.
    elif case == 'ids':
        micro['sample_ids'][0] = 'unknown'
    elif case == 'mask':
        micro['eligible_mask'][1] = True
    else:
        prepared['train_ids'] = list(reversed(prepared['train_ids']))
    with pytest.raises(ValueError):
        diagnostic.flatten_trace(updates, prepared)


def test_training_joint_hinge_not_applied_and_source_groups(tmp_path):
    updates, prepared = trace_fixture()
    for arm in ('joint', 'visual_margin'):
        write(tmp_path / arm / 'updates.json', updates)
    result = diagnostic.training(prepared, tmp_path)
    assert not result['joint']['per_sample'][0]['objective_margin_applied']
    assert result['visual_margin']['per_sample'][0]['objective_margin_applied']
    assert result['joint']['groups']['task1/source']['overall']['n'] == 256
    assert all(r['correct_loss_margin_minus_joint'] == 0 for r in result['paired_arm_deltas'])


def test_common_seal_must_match_audit_artifact_map(sealed):
    base, plant = sealed
    audit = diagnostic.read(base / 'completion_audit.json')
    audit['sealed_artifacts'] = {}
    write(base / 'completion_audit.json', audit)
    with pytest.raises(ValueError, match='common seal'):
        diagnostic.verify_inputs(base, plant)


def test_development_alignment_and_source_transitions(tmp_path):
    base, plant = tmp_path / 'run', tmp_path / 'plant'
    sid = 'plantexpertvqa::one'
    prepared = {'calibration_ids': [sid]}
    for arm, answer in [('parent', 'Tomato'), ('joint', 'Grape'), ('visual_margin', 'Grape')]:
        write(base / ('parent_reference.json' if arm == 'parent' else arm + '/predictions.json'),
              {'status': 'SEALED', 'ordered_id_hash': diagnostic.identity([sid]),
               'rows': [{'sample_id': sid, 'task': 'plantexpertvqa::task1', 'prediction': answer}]})
    write(plant / 'rows.json', {'rows': [{'sample_id': sid, 'stage2_task_id': 1,
                                         'dataset': 'plantexpertvqa', 'answer': 'Tomato',
                                         'predictions': {'parent': {'raw': 'Tomato'}}}]})
    result = diagnostic.development(prepared, base, plant)
    stats = result['by_source']['plantexpertvqa']
    assert stats['arms']['parent']['em_count'] == 1
    assert stats['arms']['joint']['outputs']['top1_fraction'] == 1
    assert stats['transitions']['parent_to_joint']['counts']['correct_to_wrong'] == 1
    prepared['calibration_ids'] = ['wrong-id']
    with pytest.raises(ValueError, match='alignment'):
        diagnostic.development(prepared, base, plant)
