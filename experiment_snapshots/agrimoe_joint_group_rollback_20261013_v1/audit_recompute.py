"""CPU-only post-run audit of sealed Development group rollback evidence."""
import hashlib
import json
import math
from pathlib import Path

from scripts import diagnose_agrimoe_joint_group_rollback_v1 as diagnostic
from scripts import evaluate_agrimoe_contract_repairs_v1 as contracts
from scripts import tune_agrimoe_connector_alignment_v1 as connector
from scripts import tune_agrimoe_regularizer_lifecycle_v1 as source

OUT = Path(__file__).resolve().parent
ROOT = diagnostic.ROOT


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def equal(actual, expected):
    if isinstance(expected, dict):
        require(set(actual) == set(expected), 'object keys differ')
        for key in expected:
            equal(actual[key], expected[key])
    elif isinstance(expected, list):
        require(len(actual) == len(expected), 'list count differs')
        for a, b in zip(actual, expected):
            equal(a, b)
    elif isinstance(expected, float):
        require(math.isfinite(actual) and abs(actual - expected) < 1e-12, 'metric differs')
    else:
        require(actual == expected, 'value differs')


def main():
    import torch
    require(not torch.cuda.is_initialized(), 'CPU-only audit required')
    config = json.loads((OUT / 'registration.json').read_text())
    prepared = json.loads((OUT / 'prepare.json').read_text())
    result = json.loads((OUT / 'result.json').read_text())
    seal = json.loads((OUT / 'prediction_seal.json').read_text())
    require((OUT / 'exit_code.txt').read_text().strip() == '0', 'nonzero exit')
    require(result['status'] == 'COMPLETE' and result['promote'] is False, 'completion/promotion differs')
    equal(result['budget'], diagnostic.BUDGET)
    equal(result['scope'], diagnostic.SCOPE)
    require(seal['sealed_before_scoring'] is True, 'not sealed before scoring')
    require(seal['registration_sha256'] == digest(OUT / 'registration.json'), 'registration seal differs')
    require(seal['prepare_sha256'] == digest(OUT / 'prepare.json'), 'prepare seal differs')
    expected = {f'{arm}/{name}' for arm in diagnostic.ARMS for name in ('predictions.json', 'rollback_audit.json')}
    expected.update(('joint_reference.json', 'parent_reference.json'))
    require(set(seal['artifacts']) == expected, 'common seal incomplete')
    for name, sha in seal['artifacts'].items():
        require(digest(OUT / name) == sha, 'artifact hash differs: ' + name)
    for name, sha in prepared['inputs_sha256'].items():
        require(digest(Path(name)) == sha, 'registered input changed: ' + name)
    old_manifest = ROOT / 'outputs/agrimoe_connector_alignment_20261013_v2/paper_evidence_manifest.json'
    old = json.loads(old_manifest.read_text())
    for entry in old['artifacts']:
        p = ROOT / entry['path']
        require(p.stat().st_size == entry['size'] and digest(p) == entry['sha256'], 'old evidence changed')
    equal(json.loads((OUT / 'protected_assets_before.json').read_text()), prepared['protected_assets'])
    equal(json.loads((OUT / 'protected_assets_verified.json').read_text()), prepared['protected_assets'])
    for entry in prepared['protected_assets']:
        p = Path(entry['path'])
        if not p.is_absolute():
            p = ROOT / p
        require(p.stat().st_size == entry['size'] and digest(p) == entry['sha256'], 'protected asset changed')
    joint = torch.load(contracts.checked(config['artifacts']['joint_checkpoint']), map_location='cpu', weights_only=True)['trainable_model']
    registration = json.loads(contracts.checked(config['artifacts']['connector_registration']).read_text())
    _, paths, _ = connector.validate(registration)
    fixed = torch.load(paths['checkpoint'], map_location='cpu', weights_only=True)['trainable_model']
    groups = diagnostic.validate_groups(prepared['groups'], joint)
    require(set(fixed) == set(joint), 'parent topology differs')
    joint_scored = json.loads((ROOT / 'outputs/agrimoe_connector_alignment_20261013_v2/joint/scored.json').read_text())
    # Pair reference answers come only from previously scored Development rows.
    parent_rows = json.loads((OUT / 'parent_reference.json').read_text())['rows']
    parent_scored = [{**row, 'reference': ref['reference'], 'token_f1': source.token_f1(row['prediction'], ref['reference'])}
                     for row, ref in zip(parent_rows, joint_scored)]
    table = {}
    for arm in diagnostic.ARMS:
        audit = json.loads((OUT / arm / 'rollback_audit.json').read_text())
        target = [] if arm == 'joint_replay' else groups[arm[len('rollback_'):]]
        equal(audit['replaced_keys'], target)
        require(audit['optimizer_updates'] == 0 and audit['non_target_joint_unchanged'] is True, 'rollback audit differs')
        require(audit['non_target_before'] == audit['non_target_after'], 'non-target state differs')
        require(audit['inference_state_before'] == audit['inference_state_after'] and audit['inference_state_unchanged'], 'inference changed state')
        require(audit['fixed_parent_fingerprint'] == connector.tensor_fingerprint(fixed, fixed), 'fixed state differs')
        require(audit['joint_fingerprint'] == connector.tensor_fingerprint(joint, joint), 'joint state differs')
        require(audit['joint_target_fingerprint'] == connector.tensor_fingerprint(joint, target), 'joint target differs')
        require(audit['fixed_target_fingerprint'] == audit['replacement_fingerprint'] == connector.tensor_fingerprint(fixed, target), 'replacement target differs')
        raw = json.loads((OUT / arm / 'predictions.json').read_text())
        require(raw['status'] == 'SEALED' and [r['sample_id'] for r in raw['rows']] == prepared['sample_ids'], 'cohort/order differs')
        require(all('reference' not in r for r in raw['rows']), 'reference in predictions')
        require([r['task'] for r in raw['rows']] == [r['task'] for r in joint_scored], 'task differs')
        scored = [{**row, 'reference': ref['reference'], 'token_f1': source.token_f1(row['prediction'], ref['reference'])}
                  for row, ref in zip(raw['rows'], joint_scored)]
        equal(scored, json.loads((OUT / arm / 'scored.json').read_text()))
        for label, ref in [('vs_joint', joint_scored), ('vs_parent', parent_scored)]:
            equal(contracts.compare(ref, scored), result['comparisons'][arm][label])
        if arm == 'joint_replay':
            require(raw['rows'] == json.loads((OUT / 'joint_reference.json').read_text())['rows'], 'replay differs')
        cells = {task: contracts.metrics([r for r in scored if r['task'] == task]) for task in sorted({r['task'] for r in scored})}
        table[arm] = {'metrics': contracts.metrics(scored), 'dataset_task_metrics': cells,
                      'plant_identification': contracts.metrics([r for r in scored if r['task'].endswith('::task1')])}
    report = {'status': 'AUDIT_PASS', 'scope': 'Exploratory consumed Development, not independent confirmation',
              'result_sha256': digest(OUT / 'result.json'), 'auditor_sha256': digest(Path(__file__)),
              'registered_inputs_checked': len(prepared['inputs_sha256']), 'old_evidence_checked': len(old['artifacts']),
              'protected_assets_checked': len(prepared['protected_assets']), 'bootstrap_comparisons_recomputed': 8,
              'optimizer_updates': 0, 'promote': False, 'metrics': table}
    source._write_json(OUT / 'completion_audit.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
