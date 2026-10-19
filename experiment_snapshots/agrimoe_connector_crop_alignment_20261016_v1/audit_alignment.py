"""CPU-only verification of sealed alignment measurements and parameter deltas."""
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import torch
from scripts import audit_agrimoe_connector_alignment_v1 as cpu
from scripts import validate_agrimoe_task_isolation_shared_v1 as shared
from scripts.agrimoe_crop_signal_metrics_v1 import rank_summary


def read(name):
    return json.loads((HERE / name).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    prepared, config = read('prepare.json'), read('registration.json')
    assert prepared['config'] == config
    assert shared.runtime_manifest() == prepared['runtime']
    for path, digest in prepared['inputs'].items():
        assert sha(path) == digest, path
    seal = read('alignment_seal.json')
    assert seal['sealed_before_summary'] is True
    for name, digest in seal['artifacts'].items():
        assert sha(HERE / name) == digest, name
    result, audit = read('result.json'), read('frozen_audit.json')
    assert result['status'] == 'COMPLETE' and result['promote'] is False
    assert all(audit[k] is True for k in ('finite', 'active_changed', 'frozen_invariant', 'exact_budget'))
    assert audit['frozen_before'] == audit['frozen_after']
    assert audit['active_before'] != audit['active_after']
    assert not any(n.startswith('language_model.') for n in audit['active_names'])
    history = read('history.json')
    ids = [r['sample_id'] for r in prepared['metadata']['train']]
    assert len(ids) == len(set(ids)) == 64 and len(history) == 64
    assert [sid for r in history for sid in r['sample_ids']] == ids * 8
    for i, row in enumerate(history, 1):
        assert row['update'] == i and row['exposures'] == i * 8
        assert len(row['micro_crop_losses']) == 4
        assert all(math.isfinite(x) and x >= 0 for x in row['micro_crop_losses'])
        assert math.isfinite(row['preclip_norm']) and row['preclip_norm'] > 0
        assert abs(row['mean_crop_loss'] - sum(row['micro_crop_losses']) / 4) < 1e-10
    for key, expected in config['budget'].items():
        if key in result['actual']:
            assert result['actual'][key] == expected, key
    assert result['actual']['stage2_sample_forwards_upper_bound'] == 832
    bank = torch.load(HERE / 'checkpoint_final.pt', map_location='cpu', weights_only=False)
    parent = cpu.load_small_checkpoint(cpu.checked(bank['parent']))['trainable_model']
    final = bank['trainable_model']
    active = set(audit['active_names'])
    assert set(final) == set(parent) and active <= set(parent)
    changed = []
    for name in parent:
        assert parent[name].shape == final[name].shape and parent[name].dtype == final[name].dtype
        assert bool(torch.isfinite(final[name]).all()), name
        if not torch.equal(parent[name], final[name]):
            assert name in active, name
            changed.append(name)
    assert changed
    assert cpu.tensor_fingerprint(final, list(active)) == audit['active_after']
    bridge = torch.load(HERE / 'bridge_final.pt', map_location='cpu', weights_only=False)['trainable_model']
    assert set(bridge) == active and all(torch.equal(bridge[n], final[n]) for n in active)
    scores, generated = read('candidate_scores.json'), read('generations.json')
    summaries = {}
    for phase in ('before', 'after'):
        summaries[phase] = {}
        for key, rows in scores[phase].items():
            split = 'train' if key == 'train_correct' else 'probe'
            meta = prepared['metadata'][split]
            assert [r['sample_id'] for r in rows] == [r['sample_id'] for r in meta]
            summary = rank_summary(rows)
            stored = result[phase][key]
            for metric in ('whole_accuracy', 'crop_accuracy', 'count'):
                assert summary[metric] == stored[metric]
            for source, values in summary['per_source'].items():
                for metric, value in values.items():
                    assert stored['per_source'][source][metric] == value
            if split == 'probe':
                raw = generated[phase][key]
                assert [r['sample_id'] for r in raw] == [r['sample_id'] for r in meta]
                em = sum(cpu.normalized_exact_match(r['prediction'], m['answer']) for r, m in zip(raw, meta)) / 16
                f1 = sum(cpu.answer_token_f1(r['prediction'], m['answer']) for r, m in zip(raw, meta)) / 16
                assert stored['free_em'] == em and abs(stored['free_f1'] - f1) < 1e-10
            summaries[phase][key] = stored
    before, after = summaries['before'], summaries['after']
    expected = {
        'train_rank': after['train_correct']['crop_accuracy'] >= .75,
        'probe_gain': after['probe_correct']['crop_accuracy'] - before['probe_correct']['crop_accuracy'] >= .125,
        'correct_minus_zero': after['probe_correct']['crop_accuracy'] - after['probe_zero_visual']['crop_accuracy'] >= .125,
        'correct_minus_wrong': after['probe_correct']['crop_accuracy'] - after['probe_wrong_visual']['crop_accuracy'] >= .125,
        'free_em': after['probe_correct']['free_em'] >= before['probe_correct']['free_em'],
        **{k: True for k in ('finite', 'active_changed', 'frozen_invariant', 'exact_budget')}}
    assert result['diagnostic_gate']['checks'] == expected
    assert result['diagnostic_gate']['passed'] == all(expected.values())
    report = {'status': 'AUDIT_PASS', 'scope': 'CPU verification, not GPU replay or independent confirmation',
              'optimizer_updates': 64, 'train_exposures': 512, 'changed_bridge_tensors': len(changed),
              'frozen_saved_tensors_unchanged': True, 'full_frozen_state_runtime_fingerprint_equal': True,
              'diagnostic_gate_passed': all(expected.values()), 'promote': False,
              'seal_sha256': sha(HERE / 'alignment_seal.json'), 'result_sha256': sha(HERE / 'result.json')}
    with (HERE / 'completion_audit.json').open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
