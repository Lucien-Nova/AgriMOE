"""Independent CPU recomputation; reads only already jointly sealed predictions."""
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from agrimoe.trainers.vision_language_trainer import answer_token_f1, normalized_exact_match

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def checked(spec):
    path = Path(spec['path'])
    if not path.is_absolute(): path = ROOT / path
    assert digest(path) == spec['sha256'], str(path)
    return path

assert read(OUT / 'pipeline_status.json')['phase'] == 'COMPLETE'
assert (OUT / 'exit_code').read_text().strip() == '0'
config = read(OUT / 'registration.json')
seal = read(OUT / 'prediction_seal.json')
assert seal['sealed_before_scoring'] is True
assert seal['registration_sha256'] == digest(OUT / 'registration.json')
for name, sha in seal['artifacts'].items(): assert digest(OUT / name) == sha, name
for spec in config['artifacts'].values(): checked(spec)
for spec in config['code'].values(): checked(spec)
result = read(OUT / 'result.json')
assert result['promote'] is False and result['optimizer_updates'] == 0
assert result['choice_count'] == 0 and result['cohort_count'] == 256
assert result['candidate_status'] == 'NOT_APPLICABLE_NO_PUBLIC_CHOICE_CONTRACT'
assert all(result[key] is None for key in ('projector_candidate', 'combined_candidate', 'candidate_after_projector'))
assert read(OUT / 'prepare.json')['choice_indices'] == []
for name in ('candidate_before', 'candidate_projector_only', 'candidate_after'):
    assert read(OUT / (name + '.json'))['rows'] == []
    assert read(OUT / (name + '.scored.json')) == []
assert read(OUT / 'greedy_before.json') == read(checked(config['artifacts']['baseline_predictions']))
raw = [read(OUT / (name + '.json')) for name in ('greedy_before', 'greedy_after')]
scored = [read(OUT / (name + '.scored.json')) for name in ('greedy_before', 'greedy_after')]
ids = [r['sample_id'] for r in raw[0]['rows']]
assert len(ids) == len(set(ids)) == 256
id_sha = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
assert id_sha == config['cohort_id_sha256'] == read(OUT / 'prepare.json')['cohort_id_sha256']
for sealed, rows in zip(raw, scored):
    assert sealed['status'] == 'SEALED' and sealed['ordered_id_hash'] == id_sha
    assert [r['sample_id'] for r in sealed['rows']] == ids
    assert len(rows) == 256
    for a, b in zip(sealed['rows'], rows):
        assert all(a[k] == b[k] for k in ('sample_id', 'task', 'prediction'))
        assert math.isclose(b['token_f1'], answer_token_f1(b['prediction'], b['reference']), abs_tol=1e-12)
for a, b in zip(*scored):
    assert a['sample_id'] == b['sample_id'] and a['reference'] == b['reference'] and a['task'] == b['task']

def recompute(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['task']].append((answer_token_f1(row['prediction'], row['reference']),
                                     normalized_exact_match(row['prediction'], row['reference'])))
    flat = [v for vals in groups.values() for v in vals]
    return {'count': len(flat), 'micro_token_f1': sum(v[0] for v in flat) / len(flat),
            'micro_exact_match': sum(v[1] for v in flat) / len(flat),
            'macro_dataset_task_token_f1': sum(sum(v[0] for v in vs) / len(vs) for vs in groups.values()) / len(groups),
            'macro_dataset_task_exact_match': sum(sum(v[1] for v in vs) / len(vs) for vs in groups.values()) / len(groups)}

for label, rows in zip(('before', 'after'), scored):
    for key, value in recompute(rows).items():
        assert math.isclose(value, result['greedy'][label][key], abs_tol=1e-12), key
paired = defaultdict(list)
for a, b in zip(*scored):
    paired[a['task']].append((answer_token_f1(a['prediction'], a['reference']), answer_token_f1(b['prediction'], b['reference'])))
def gain(groups):
    return sum(sum(y - x for x, y in values) / len(values) for values in groups.values()) / len(groups)
rng = random.Random(20261013)
bootstrap = sorted(gain({task: [values[rng.randrange(len(values))] for _ in values]
                         for task, values in paired.items()}) for _ in range(2000))
ci = {'gain': gain(paired), 'ci_lower': bootstrap[49], 'ci_upper': bootstrap[1950]}
for key, value in ci.items(): assert math.isclose(value, result['greedy']['paired_macro_token_f1'][key], abs_tol=1e-12)
changed = sum(a['prediction'] != b['prediction'] for a, b in zip(*scored))
assert changed == result['greedy']['changed_predictions']
old = read(checked(config['artifacts']['source_registration']))
protected = read(checked(old['inputs']['protected_assets_manifest']))['assets']
assert len(protected) == 9
for spec in protected: checked(spec)
prior = read(checked(config['artifacts']['prior_evidence_manifest']))['artifacts']
assert len(prior) == 20
for spec in prior: checked(spec)
audit = {'status': 'AUDIT_PASS', 'cohort_count': 256, 'candidate_count': 0,
         'joint_seal_verified': True, 'independently_recomputed_greedy': True,
         'independently_recomputed_bootstrap': ci, 'changed_predictions': changed,
         'protected_assets_verified': 9, 'prior_evidence_artifacts_verified': 20,
         'optimizer_updates': 0, 'native_references_read': False, 'formal_test_used': False,
         'task_deltas': {task: sum(y-x for x,y in vals) / len(vals) for task, vals in paired.items()}}
with (OUT / 'completion_audit.json').open('x') as f:
    json.dump(audit, f, indent=2); f.write('\n')
print(json.dumps(audit, indent=2))
