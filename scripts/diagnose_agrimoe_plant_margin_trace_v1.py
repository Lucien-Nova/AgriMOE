"""Read-only, stdlib-only CPU trace analysis; no model/cache/Test/Native access."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'outputs/agrimoe_visual_margin_20261014_v1'
PLANT = ROOT / 'outputs/agrimoe_plant_supervision_20261014_v1'
OUTPUT = ROOT / 'outputs/agrimoe_plant_margin_trace_20261015_v1'
ARMS = ('parent', 'joint', 'visual_margin')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def identity(ids):
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()


def safe_artifact(base, name):
    path = (base / name).resolve()
    require(path.is_relative_to(base.resolve()), 'artifact escapes input directory')
    require(path.suffix in ('.json', '.pt'), 'unexpected sealed artifact type')
    return path


def verify_inputs(base=INPUT, plant=PLANT):
    # Fail closed before interpreting any predictions or training traces.
    require((base / 'exit_code.txt').read_text().strip() == '0', 'nonzero/missing exit0')
    audit = read(base / 'completion_audit.json')
    require(audit['status'] == 'AUDIT_PASS', 'completion audit not PASS')
    seal = read(base / 'prediction_seal.json')
    require(seal['sealed_before_scoring'] is True, 'seal not before scoring')
    require(seal['schema'] == 'agrimoe.visual_margin.seal.v1', 'unexpected seal schema')
    require(digest(base / 'prediction_seal.json') == audit['joint_seal_sha256'], 'seal hash mismatch')
    require(seal['artifacts'] == audit['sealed_artifacts'], 'common seal differs from audit')
    require(seal['registration_sha256'] == audit['registration_sha256'] ==
            audit['config_sha256'] == digest(base / 'registration.json'), 'registration mismatch')
    verified = {}
    for name, expected in sorted(seal['artifacts'].items()):
        path = safe_artifact(base, name)
        require(digest(path) == expected, 'sealed hash mismatch: ' + name)
        verified[name] = expected  # Checkpoint bytes hashed only, never deserialized.
    for name, key in [('result.json', 'result_sha256'), ('prepare.json', 'prepare_sha256')]:
        require(digest(base / name) == audit[key], name + ' audit hash mismatch')
        verified[name] = audit[key]
    result, prepared = read(base / 'result.json'), read(base / 'prepare.json')
    for scope in (audit['scope'], result['scope']):
        require(scope['formal_test_used'] is False and scope['native_references_read'] is False
                and scope['development_only'] is True and scope['previously_consumed'] is True,
                'unsafe evidence scope')
    require(result['status'] == 'COMPLETE', 'run incomplete')
    require(identity(prepared['calibration_ids']) == seal['cohort_id_sha256'] ==
            result['calibration_id_sha256'], 'cohort identity mismatch')
    require(identity(prepared['train_ids']) == result['train_id_sha256'], 'train identity mismatch')
    require(len(prepared['train_ids']) == len(set(prepared['train_ids'])) == 512 and
            len(prepared['calibration_ids']) == len(set(prepared['calibration_ids'])) == 256,
            'fixed512/consumed256 required')
    require(prepared['margin_contract'] == {'task_id': 1, 'margin': .1, 'coefficient': .1,
                                          'wrong_regularizer_weight': 0.0}, 'margin contract differs')
    # Explicit allowlist: never traverse manifests into caches or protected Test/Native files.
    manifest = read(plant / 'paper_evidence_manifest.json')
    entries = {Path(item['path']).name: item for item in manifest['artifacts']}
    for name in ('report.json', 'rows.json', 'train_summary.json'):
        require(digest(plant / name) == entries[name]['sha256'], 'plant manifest mismatch: ' + name)
        verified['plant/' + name] = entries[name]['sha256']
    require(result['supervision_report']['sha256'] == verified['plant/report.json'] and
            result['train_summary']['sha256'] == verified['plant/train_summary.json'],
            'plant evidence not linked to completed run')
    plant_report = read(plant / 'report.json')
    require(plant_report['outputs']['rows.json']['sha256'] == verified['plant/rows.json'],
            'plant rows not anchored to supervision report')
    for scope in (plant_report['scope'], read(plant / 'rows.json')['scope']):
        require(scope['formal_test_used'] is False and scope['native_references_read'] is False
                and scope['consumed_development_read'] is True, 'unsafe plant scope')
    return prepared, verified


def normalize(text):
    return ' '.join(re.findall(r'[a-z0-9]+', text.lower()))


def score(prediction, answer):
    p, a = normalize(prediction), normalize(answer)
    pc, ac = Counter(p.split()), Counter(a.split())
    f1 = 2 * sum((pc & ac).values()) / (sum(pc.values()) + sum(ac.values())) if pc and ac else float(pc == ac)
    return {'em': int(p == a), 'f1': f1}


def mean(values):
    return sum(values) / len(values) if values else None


def concentration(texts):
    counts = Counter(map(normalize, texts))
    n = sum(counts.values())
    ordered = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    return {'n': n, 'unique': len(counts), 'top1': ordered[0][0] if n else None,
            'top1_fraction': ordered[0][1] / n if n else None,
            'hhi': sum((v / n) ** 2 for v in counts.values()) if n else None,
            'frequencies': [{'text': k, 'count': v} for k, v in ordered]}


def transition(rows, before, after):
    categories = Counter()
    changes = []
    for row in rows:
        a, b = row['scores'][before], row['scores'][after]
        label = ('correct_to_correct' if b['em'] else 'correct_to_wrong') if a['em'] else (
            'wrong_to_correct' if b['em'] else 'wrong_to_wrong')
        categories[label] += 1
        changes.append({'sample_id': row['sample_id'], 'transition': label,
                        'f1_delta': b['f1'] - a['f1']})
    return {'counts': {k: categories[k] for k in ('correct_to_correct', 'correct_to_wrong',
                                                'wrong_to_correct', 'wrong_to_wrong')},
            'f1_improved': sum(c['f1_delta'] > 1e-12 for c in changes),
            'f1_degraded': sum(c['f1_delta'] < -1e-12 for c in changes),
            'per_sample': changes}


def development(prepared, base=INPUT, plant=PLANT):
    predictions = {}
    for arm in ARMS:
        payload = read(base / ('parent_reference.json' if arm == 'parent' else arm + '/predictions.json'))
        ids = [r['sample_id'] for r in payload['rows']]
        require(payload['status'] == 'SEALED' and ids == prepared['calibration_ids'] and
                payload['ordered_id_hash'] == identity(ids), 'prediction alignment mismatch: ' + arm)
        predictions[arm] = {r['sample_id']: r for r in payload['rows']}
    references = read(plant / 'rows.json')['rows']
    expected = {sid for sid, row in predictions['parent'].items() if row['task'].endswith('::task1')}
    require(len(references) == len({r['sample_id'] for r in references}) and
            {r['sample_id'] for r in references} == expected, 'plant reference identity mismatch')
    rows = []
    for ref in references:
        sid = ref['sample_id']
        require(ref['stage2_task_id'] == 1 and ref['dataset'] == sid.split('::')[0], 'reference task/source mismatch')
        # Parent anchor must be identical to the supervision diagnosis; older joint is not reused.
        require(ref['predictions']['parent']['raw'] == predictions['parent'][sid]['prediction'],
                'plant parent anchor mismatch')
        raw = {arm: predictions[arm][sid]['prediction'] for arm in ARMS}
        rows.append({'sample_id': sid, 'source': ref['dataset'], 'answer': ref['answer'],
                     'predictions': raw, 'scores': {a: score(raw[a], ref['answer']) for a in ARMS}})
    summaries = {}
    for source in ['all'] + sorted({r['source'] for r in rows}):
        subset = [r for r in rows if source == 'all' or r['source'] == source]
        summaries[source] = {
            'n': len(subset), 'reference_distribution': concentration([r['answer'] for r in subset]),
            'arms': {a: {'em_count': sum(r['scores'][a]['em'] for r in subset),
                         'em': mean([r['scores'][a]['em'] for r in subset]),
                         'f1': mean([r['scores'][a]['f1'] for r in subset]),
                         'outputs': concentration([r['predictions'][a] for r in subset])} for a in ARMS},
            'transitions': {a + '_to_' + b: transition(subset, a, b) for a, b in
                            [('parent', 'joint'), ('parent', 'visual_margin'), ('joint', 'visual_margin')]}}
    return {'by_source': summaries, 'per_sample': rows}


def flatten_trace(updates, prepared):
    require(len(updates) == 64, '64 updates required')
    rows = []
    plans = {r['sample_id']: r for r in prepared['donor_plan']['rows']}
    for step, update in enumerate(updates, 1):
        require(update['update'] == step and len(update['micro_trace']) == 4, 'update topology mismatch')
        step_ids, step_tasks = [], []
        for index, micro in enumerate(update['micro_trace']):
            fields = ('sample_ids', 'task_ids', 'eligible_mask', 'donor_ids',
                      'correct_per_sample_language_loss', 'wrong_per_sample_language_loss',
                      'raw_per_sample_language_loss', 'margin_vector')
            require(micro['micro'] == index and all(len(micro[k]) == 2 for k in fields),
                    'micro alignment mismatch')
            for i, sid in enumerate(micro['sample_ids']):
                task, eligible = micro['task_ids'][i], micro['eligible_mask'][i]
                c, w, m = (micro[k][i] for k in ('correct_per_sample_language_loss',
                                                'wrong_per_sample_language_loss', 'margin_vector'))
                require(type(task) is int and 0 <= task <= 5 and type(eligible) is bool,
                        'invalid task/mask')
                require(all(math.isfinite(v) and v >= 0 for v in (c, w, m)), 'nonfinite/negative loss')
                require(sid in plans and eligible == plans[sid]['eligible'] and
                        micro['donor_ids'][i] == plans[sid]['donor_id'] and
                        (not eligible or task == 1), 'donor/mask mismatch')
                require(c == micro['raw_per_sample_language_loss'][i] and
                        math.isclose(m, max(0., .1 + c - w) if eligible else 0., abs_tol=2e-6),
                        'margin arithmetic mismatch')
                rows.append({'sample_id': sid, 'source': sid.split('::')[0], 'task': task,
                             'update': step, 'eligible': eligible, 'donor_id': micro['donor_ids'][i],
                             'correct_loss': c, 'wrong_loss': w, 'wrong_minus_correct': w - c,
                             'hinge': m, 'active': eligible and m > 0,
                             'objective_margin_applied': False})
            step_ids.extend(micro['sample_ids']); step_tasks.extend(micro['task_ids'])
        require(step_ids == update['sample_ids'] and step_tasks == update['task_ids'],
                'update/micro IDs mismatch')
    require([r['sample_id'] for r in rows] == prepared['train_ids'] and
            [r['task'] for r in rows] == prepared['train_task_ids'], 'ordered train identity mismatch')
    return rows


def loss_summary(rows):
    eligible = [r for r in rows if r['eligible']]
    return {'n': len(rows), 'eligible_n': len(eligible),
            'correct_loss_mean': mean([r['correct_loss'] for r in rows]),
            'wrong_loss_mean': mean([r['wrong_loss'] for r in rows]),
            'eligible_wrong_minus_correct_mean': mean([r['wrong_minus_correct'] for r in eligible]),
            'eligible_correct_lower_fraction': mean([r['wrong_minus_correct'] > 0 for r in eligible]),
            'eligible_margin_active_fraction': mean([r['active'] for r in eligible]),
            'eligible_margin_satisfied_fraction': mean([r['wrong_minus_correct'] >= .1 for r in eligible]),
            'eligible_hinge_mean': mean([r['hinge'] for r in eligible]),
            'hinge_mean_all_samples': mean([r['hinge'] for r in rows])}


def training(prepared, base=INPUT):
    output = {}
    for arm in ('joint', 'visual_margin'):
        rows = flatten_trace(read(base / arm / 'updates.json'), prepared)
        for row in rows:
            row['objective_margin_applied'] = arm == 'visual_margin' and row['eligible']
        groups = {'all': rows}
        for task in range(6):
            groups['task' + str(task)] = [r for r in rows if r['task'] == task]
        for source in sorted({r['source'] for r in rows if r['task'] == 1}):
            groups['task1/' + source] = [r for r in rows if r['task'] == 1 and r['source'] == source]
        summaries = {}
        for name, group in groups.items():
            first, last = [r for r in group if r['update'] <= 16], [r for r in group if r['update'] >= 49]
            a, b = loss_summary(first), loss_summary(last)
            summaries[name] = {'overall': loss_summary(group), 'first16': a, 'last16': b,
                               'last_minus_first': {k: b[k] - a[k] if a[k] is not None and b[k] is not None else None
                                                    for k in a if k not in ('n', 'eligible_n')}}
        output[arm] = {'groups': summaries, 'per_sample': rows}
    output['paired_arm_deltas'] = [
        {'sample_id': a['sample_id'], 'task': a['task'], 'source': a['source'], 'update': a['update'],
         'correct_loss_margin_minus_joint': b['correct_loss'] - a['correct_loss'],
         'gap_margin_minus_joint': b['wrong_minus_correct'] - a['wrong_minus_correct']}
        for a, b in zip(output['joint']['per_sample'], output['visual_margin']['per_sample'])]
    return output


def run():
    prepared, hashes = verify_inputs()
    print('PASS: exit0, completion audit, shared seal and plant manifest verified', flush=True)
    dev, train = development(prepared), training(prepared)
    return {
        'schema': 'agrimoe.plant_margin_trace.v1', 'status': 'COMPLETE',
        'scope': {'cpu_only': True, 'gpu_used': False, 'cache_read': False, 'model_forwards': 0,
                  'formal_test_used': False, 'native_references_read': False, 'promote': False},
        'verification': {'exit_code': 0, 'completion_audit': 'AUDIT_PASS', 'common_seal_verified': True,
                         'input_sha256': hashes,
                         'completion_audit_sha256': digest(INPUT / 'completion_audit.json'),
                         'prediction_seal_sha256': digest(INPUT / 'prediction_seal.json'),
                         'script_sha256': digest(Path(__file__)),
                         'test_sha256': digest(ROOT / 'tests/test_diagnose_agrimoe_plant_margin_trace_v1.py')},
        'definitions': {'correct_wrong': 'Correct/wrong refer to visual conditioning, NOT generation correctness.',
                        'em_f1': 'Existing lowercase alphanumeric token normalization; no species aliases or label repair.',
                        'activation': 'Eligible hinge > 0; joint logs the hinge but does not optimize it.',
                        'windows': 'Updates 1-16 vs 49-64, different single-exposure samples; not paired pre/post.',
                        'noneligible': 'Wrong-input loss outside eligibility is not evidence of plant visual discrimination.'},
        'development_task1': dev, 'training_trace': train,
        'plant_supervision_context': {
            'prediction_summary_by_dataset': read(PLANT / 'report.json')['prediction_summary_by_dataset'],
            'fixed512_task1': read(PLANT / 'train_summary.json').get('fixed512_task1'),
        },
        'key_findings': {
            'parent_concentration_not_resolved': {
                'conclusion': 'Parent is itself strongly Tomato-concentrated on PlantExpertVQA; replaying it is not a concentration fix.',
                'source': 'plantexpertvqa',
                'arms': {a: dev['by_source']['plantexpertvqa']['arms'][a] for a in ARMS}},
            'tested_margin_did_not_recover_plant': {
                'conclusion': 'This margin/budget did not recover consumed-Dev plant accuracy; high hinge activation persists.',
                'all_task1_em_counts': {a: dev['by_source']['all']['arms'][a]['em_count'] for a in ARMS},
                'eligible_train': {a: train[a]['groups']['task1']['overall']
                                   for a in ('joint', 'visual_margin')}},
            'other_task_correct_loss_first_last': {
                a: {str(t): [train[a]['groups']['task' + str(t)]['first16']['correct_loss_mean'],
                             train[a]['groups']['task' + str(t)]['last16']['correct_loss_mean']]
                    for t in (0, 2, 3, 4, 5)} for a in ('joint', 'visual_margin')},
            'shared_update_interference_causal_verdict': 'NOT_IDENTIFIED: compatible pattern, not causal proof.',
            'replay_boundary': 'No replay or new inference performed here. Any downstream raw-seal recombination is posthoc REPLAY, not new inference or promotion.'},
        'interpretation': {
            'shared_update_interference': 'Compatible with task competition if plant generation degrades while other task losses fall, but no isolated updates/gradient-conflict intervention here; not causal identification.',
            'visual_margin_sufficiency': 'Assess recovery and eligible gap/activation jointly. Persistent hinge and absent generation recovery support insufficiency of this tested margin/budget, not impossibility of visual supervision.',
            'limits': ['Consumed Development only; no formal generalization claim.',
                       'Online teacher-forced losses are not free-generation accuracy.',
                       'Wrong conditioning also changes stochastic forward realizations; small gaps are not pure visual effects.',
                       'Single seed, shared schedule; window composition and label/output concentration are confounders.']}}


def main():
    # Refuse overwrite, including when another worker creates the directory first.
    OUTPUT.mkdir(parents=True, exist_ok=False)
    try:
        report = run()
        (OUTPUT / 'report.json').write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
        summary = report['development_task1']['by_source']['all']
        print(json.dumps({'status': 'COMPLETE', 'task1_n': summary['n'],
                          'em_counts': {a: summary['arms'][a]['em_count'] for a in ARMS}}, sort_keys=True))
        (OUTPUT / 'run.log').write_text('PASS exit0/completion audit/common seal/plant hashes\n'
                                       + json.dumps({'task1_n': summary['n'], 'arms': summary['arms']}, sort_keys=True)
                                       + '\nCOMPLETE; CPU stdlib only; no cache/model/Test/Native access\n')
        (OUTPUT / 'exit_code.txt').write_text('0\n')
    except Exception as exc:
        (OUTPUT / 'run.log').write_text('FAILED: ' + str(exc) + '\n')
        (OUTPUT / 'exit_code.txt').write_text('1\n')
        raise


if __name__ == '__main__':
    main()
