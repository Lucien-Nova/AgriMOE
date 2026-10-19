"""CPU-only artifact coherence and independent metric recomputation, not GPU replay."""
import hashlib
import json
import math
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_agrimoe_connector_alignment_v1 as cpu
from scripts import validate_agrimoe_task_isolation_shared_v1 as shared
from scripts.agrimoe_crop_signal_metrics_v1 import rank_summary


def read(name):
    return json.loads((HERE / name).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    prepared, config = read('prepare.json'), read('registration.json')
    assert prepared['config'] == config
    assert prepared['runtime'] == shared.runtime_manifest()
    for path, expected in prepared['inputs'].items():
        assert digest(path) == expected, path
    seal = read('measurement_seal.json')
    assert seal['sealed_before_summary'] is True
    for name, expected in seal['artifacts'].items():
        assert digest(HERE / name) == expected, name
    result = read('result.json')
    assert result['status'] == 'COMPLETE' and result['promote'] is False
    assert result['actual'] == config['budget'], 'exact operation budget differs'
    records = prepared['selection']['records']
    ids = [row['sample_id'] for row in records]
    assert len(ids) == len(set(ids)) == 4
    assert len({r['source'] for r in records}) == 2
    assert all(len({r['entity'] for r in records if r['source'] == s}) == 2 for s in {r['source'] for r in records})
    prefix_bank = torch.load(HERE / 'direct_prefix.pt', map_location='cpu', weights_only=False)
    assert prefix_bank['initial_prefix'].shape == prefix_bank['final_prefix'].shape
    assert prefix_bank['final_prefix'].shape[0] == 4
    assert bool(torch.isfinite(prefix_bank['final_prefix']).all())
    assert not torch.equal(prefix_bank['initial_prefix'], prefix_bank['final_prefix'])
    connector_bank = torch.load(HERE / 'connector.pt', map_location='cpu', weights_only=False)
    old_config = json.loads(cpu.checked(config['prior_registration']).read_text())
    old_source = json.loads(cpu.checked(old_config['source_registration']).read_text())
    parent = cpu.load_small_checkpoint(cpu.checked(old_source['banks']['parent']))['trainable_model']
    final = connector_bank['trainable_model']
    active = set(connector_bank['active_names'])
    assert set(parent) == set(final) and active <= set(parent)
    assert not any(n.startswith('language_model.') for n in active)
    changed = []
    for name in parent:
        assert parent[name].shape == final[name].shape and parent[name].dtype == final[name].dtype
        assert bool(torch.isfinite(final[name]).all())
        if not torch.equal(parent[name], final[name]):
            assert name in active, name
            changed.append(name)
    assert changed
    scores, generations = read('candidate_scores.json'), read('generations.json')
    histories, states = read('history.json'), read('state_audit.json')
    outcomes = {}
    for arm in ('direct_prefix', 'connector'):
        history = histories[arm]
        assert len(history) == 32
        assert [sid for row in history for sid in row['sample_ids']] == ids * 32
        for update, row in enumerate(history, 1):
            assert row['update'] == update and row['exposures'] == update * 4
            assert len(row['micro_crop_losses']) == 2
            assert all(math.isfinite(v) and v >= 0 for v in row['micro_crop_losses'])
            assert math.isfinite(row['preclip_norm']) and row['preclip_norm'] > 0
            assert abs(row['mean_crop_loss'] - sum(row['micro_crop_losses']) / 2) < 1e-10
        state = states[arm]
        assert state['frozen_before'] == state['frozen_after']
        assert state['active_before'] != state['active_after']
        if arm == 'direct_prefix':
            assert cpu.tensor_fingerprint({'prefix': prefix_bank['initial_prefix']}, ['prefix']) == state['active_before']
            assert cpu.tensor_fingerprint({'prefix': prefix_bank['final_prefix']}, ['prefix']) == state['active_after']
        else:
            assert cpu.tensor_fingerprint(parent, list(active)) == state['active_before']
            assert cpu.tensor_fingerprint(final, list(active)) == state['active_after']
        first = state['first_backward']
        assert first['prefix_gradient_finite'] is True and first['prefix_gradient_norm'] > 0
        assert first['language_gradients_none'] is True and first['moe_gradients_none'] is True
        for phase in ('before', 'after'):
            for condition in ('correct', 'zero_visual', 'wrong_visual'):
                rows = scores[arm][phase][condition]
                raw = generations[arm][phase][condition]
                assert [r['sample_id'] for r in rows] == [r['sample_id'] for r in raw] == ids
                summary = rank_summary(rows)
                stored = result['arms'][arm][phase][condition]
                for key in ('count', 'whole_accuracy', 'crop_accuracy'):
                    assert summary[key] == stored[key]
                em = [cpu.normalized_exact_match(r['prediction'], m['answer']) for r, m in zip(raw, records)]
                f1 = [cpu.answer_token_f1(r['prediction'], m['answer']) for r, m in zip(raw, records)]
                assert abs(stored['free_em'] - sum(em) / 4) < 1e-10
                assert abs(stored['free_f1'] - sum(f1) / 4) < 1e-10
                for source in summary['per_source']:
                    for key, value in summary['per_source'][source].items():
                        assert stored['per_source'][source][key] == value
                    inds = [i for i, row in enumerate(records) if row['source'] == source]
                    assert stored['per_source'][source]['free_em'] == sum(em[i] for i in inds) / 2
                    assert abs(stored['per_source'][source]['free_f1'] - sum(f1[i] for i in inds) / 2) < 1e-10
        after = result['arms'][arm]['after']
        checks = {'correct_rank': after['correct']['crop_accuracy'] >= .75,
                  'correct_minus_zero': after['correct']['crop_accuracy'] - after['zero_visual']['crop_accuracy'] >= .25,
                  'correct_minus_wrong': after['correct']['crop_accuracy'] - after['wrong_visual']['crop_accuracy'] >= .25}
        reported = result['arms'][arm]['diagnostic_gate']
        assert all(reported['checks'][key] == value for key, value in checks.items())
        assert reported['passed'] == all(reported['checks'].values())
        outcomes[arm] = {'diagnostic_gate_passed': reported['passed'], 'recomputed_checks': checks}
    report = {'status': 'AUDIT_PASS', 'verification_model_forwards': 0, 'promote': False,
              'independent_confirmation': False, 'arms': outcomes,
              'result_sha256': digest(HERE / 'result.json'), 'seal_sha256': digest(HERE / 'measurement_seal.json'),
              'limits': ['CPU coherence and recomputed scores, not GPU replay.',
                         'Direct per-sample prefix optimization is not image understanding.',
                         'Four Train samples cannot establish generalization or a data scaling law.']}
    with (HERE / 'completion_audit.json').open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
