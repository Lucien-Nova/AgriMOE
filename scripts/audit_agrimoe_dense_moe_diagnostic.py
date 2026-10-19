"""Reanalyze a sealed, genuinely trained Dense/MoE continuation contrast on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.verify_agrimoe_diagnostic_assets import ROOT, digest


def checked(spec):
    path = ROOT / spec['path']
    if not path.is_file() or path.is_symlink() or digest(path) != spec['sha256']:
        raise ValueError(f'Historical artifact identity mismatch: {path}')
    return path


def paired_rows(report):
    records = report['records']
    if len({row['id_sha256'] for row in records}) != len(records):
        raise ValueError('duplicate historical sample hash')
    return [{'sample_id': row['id_sha256'], 'dataset': row['dataset'],
             'task_category': str(row['task']), 'token_f1': row['numeric_f1']}
            for row in records]


def run(config_path):
    from scripts import evaluate_agrimoe_canonical_contract_dev as canonical
    from agrimoe.evaluation.formal_vlm import paired_stratified_bootstrap
    config = json.loads(config_path.read_text())
    if config['status'] != 'DENSE_MOE_REANALYSIS_REGISTERED' or config['new_optimizer_updates'] or config['new_model_forwards']:
        raise ValueError('invalid zero-training reanalysis registration')
    checked(config['science_registration'])
    source, paths, data = canonical.load_fixed_registration(checked(config['source_registration']),
                config['source_registration']['sha256'], verify_data=True)
    registration_path = checked(config['canonical_registration'])
    registration = json.loads(registration_path.read_text())
    if source != json.loads((ROOT / source['output_dir'] / 'registration.json').read_text()):
        raise ValueError('historical execution registration drift')
    if source['calibration_id_sha256'] != registration['calibration_id_sha256']:
        raise ValueError('historical calibration identity drift')
    reports, training = {}, {}
    for arm in ('dense', 'token_moe'):
        baseline = registration['baseline_rawright'][arm]
        for kind in ('checkpoint', 'summary'):
            checked({'path': baseline[f'{kind}_path'], 'sha256': baseline[f'{kind}_sha256']})
        report = json.loads(checked(config['canonical_reports'][arm]).read_text())
        if report['protocol_sha256'] != digest(registration_path) or report['status'] != 'AGRIMOE_CANONICAL_ARM_COMPLETE':
            raise ValueError('canonical report registration drift')
        if report['weight_fingerprint_sha256'] != report['weight_fingerprint_after_sha256'] or report['optimizer_updates'] or report['formal_test_used']:
            raise ValueError('canonical weight/no-update boundary failed')
        if report['summary'] != canonical.summarize(report['records']):
            raise ValueError('canonical summary cannot be reconstructed')
        if len(report['records']) != config['sample_count'] or set(row['id_sha256'] for row in report['records']) != set(source['calibration_id_sha256']):
            raise ValueError('canonical sample identity drift')
        folder = ROOT / source['output_dir'] / arm
        summary = json.loads((folder / 'summary.json').read_text())
        updates = json.loads((folder / 'updates.json').read_text())
        optimizer = json.loads((folder / 'optimizer_start_audit.json').read_text())
        if len(updates) != 32 or [row['update'] for row in updates] != list(range(1, 33)) or [row['exposures'] for row in updates] != [128 * i for i in range(1, 33)]:
            raise ValueError('historical training update/exposure budget failed')
        if summary['optimizer_updates'] != 32 or summary['train_exposures'] != 4096 or summary['sealed_test_used'] or summary['retained_used']:
            raise ValueError('historical training boundary failed')
        if optimizer['moment_entries_at_start'] or optimizer['optimizer_moments_restored'] or optimizer['parent_checkpoint_sha256'] != source['input_sha256']['checkpoint']:
            raise ValueError('historical common-parent/fresh-moment audit failed')
        if arm == 'dense' and (not summary['dense_audit']['shared_ffn_only'] or summary['dense_audit']['controller'] is not None or 'moe' in summary['parameter_counts']):
            raise ValueError('dense was not an actual trained unwrapped model')
        if any(row['roles'][role]['changed_tensors'] <= 0 for row in updates for role in ('bridge', 'lora')):
            raise ValueError('historical shared roles did not update')
        reports[arm] = report
        training[arm] = {'updates': 32, 'exposures': 4096, 'fresh_moments': True,
            'parent_sha256': optimizer['parent_checkpoint_sha256'], 'parameter_counts': summary['parameter_counts'],
            'dense_audit': summary['dense_audit'], 'updates_sha256': digest(folder / 'updates.json')}
    contrast = paired_stratified_bootstrap(paired_rows(reports['token_moe']), paired_rows(reports['dense']),
        metric='token_f1', repeats=config['bootstrap_repeats'], seed=config['bootstrap_seed'])
    result = {'status': 'DENSE_MOE_DIAGNOSTIC_REANALYSIS_COMPLETE', 'registration_sha256': digest(config_path),
        'sample_count': config['sample_count'], 'training': training,
        'data_stream_audit': {'reconstructed_train_ids': len(data['train']), 'reconstructed_calibration_ids': len(data['calibration']),
            'shared_registered_deterministic_train_order_verified': True, 'per_update_runtime_id_trace_available': False},
        'metrics': {arm: reports[arm]['summary']['macro_dataset_task_answer_token_f1'] for arm in reports},
        'token_moe_minus_dense': contrast, 'evidence_supports_this_conditional_contrast': contrast['ci95_lower'] > 0,
        'new_optimizer_updates': 0, 'new_model_forwards': 0, 'formal_improvement_claim': False,
        'caveats': config['caveats']}
    output = ROOT / config['output']
    if output.exists():
        raise ValueError('refusing to overwrite reanalysis result')
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'metrics': result['metrics'], 'contrast': contrast}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == '__main__':
    main()
