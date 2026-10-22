"""Run the fixed seven remaining registrations serially; stop on integrity failure, never retry."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts import agrimoe_campaign_20261022_v4 as campaign
from scripts.agrimoe_prefix_probe_protocol_v1 import digest, read, require

ROOT = campaign.ROOT


def replace_json(path, value):
    temporary = path.with_suffix(path.suffix + '.pending')
    require(not temporary.exists(), 'Pending state already exists')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def public_result(trial, config, audit):
    require(audit['status'] == 'CPU_AUDIT_PASS', 'Audit failed')
    return {
        'experiment_id': trial, 'seed': config['training']['seed'],
        'residual_learning_rate': config['training']['residual_learning_rate'],
        'audit_status': audit['status'], 'metrics_and_gate': audit['metrics_and_gate'],
        'train_loss_aggregates': audit['train_loss_aggregates'],
        'training': audit['training'], 'elapsed_seconds': audit['elapsed_seconds'],
        'peak_reserved_bytes': audit['peak_reserved_bytes'],
        'source_commit': audit['source_commit'], 'controller_commit': audit['controller_commit'],
        'config_sha256': audit['config_sha256'], 'promote': False, 'claim_sota': False,
        'independent_confirmation': False,
    }


def execute(trial, log_dir):
    path = ROOT / f'configs/development/{trial}.json'
    config = read(path)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    command = [sys.executable, '-m', 'scripts.train_agrimoe_direct_visual_residual_v4',
               '--config', str(path), '--config-sha256', digest(path)]
    with (log_dir / (trial + '.launcher.log')).open('x') as log:
        subprocess.run(command + ['--mode', 'run', '--authorize-gpu-uuid',
                                  config['resource']['gpu_uuid']],
                       cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                       timeout=7240, check=True)
    with (log_dir / (trial + '.cpu_audit.log')).open('x') as log:
        subprocess.run(command + ['--mode', 'audit'], cwd=ROOT, env=env,
                       stdout=log, stderr=subprocess.STDOUT, timeout=600, check=True)
    audit_path = ROOT / config['output_dir'] / 'audit_summary.json'
    result = public_result(trial, config, read(audit_path))
    result['audit_sha256'] = digest(audit_path)
    return result


def run_queue(log_dir):
    current = read(campaign.CAMPAIGN)
    require(current['execution_enabled'] is True, 'Campaign closed')
    trials = current['approved_trial_ids']
    from scripts.agrimoe_direct_residual_protocol_v4 import TRIALS
    require(trials == list(TRIALS) and len(trials) == 7, 'Fixed queue differs')
    require(not log_dir.exists(), 'Queue cannot restart or overwrite')
    log_dir.mkdir(parents=True, exist_ok=False)
    results = []
    failure = None
    try:
        for trial in trials:
            print('START ' + trial, flush=True)
            result = execute(trial, log_dir)
            results.append(result)
            path = ROOT / 'experiment_results' / (trial + '_summary.json')
            campaign.write(path, result)
            campaign.write(log_dir / (trial + '.public_summary.json'), result)
            print('AUDITED ' + trial, flush=True)
    except BaseException as exc:
        failure = type(exc).__name__
        print('STOP integrity_or_execution_failure ' + failure, flush=True)
        raise
    finally:
        # Close even on failure. Never refund/retry a reserved trial or reopen automatically.
        current = read(campaign.CAMPAIGN)
        current.update(execution_enabled=False,
                       status='closed_seven_trials_audited' if len(results) == 7 else 'closed_queue_failure',
                       completed_trial_ids=[r['experiment_id'] for r in results])
        replace_json(campaign.CAMPAIGN, current)
        controller = campaign.CAMPAIGN.parent.parent
        workflow_path = controller / 'workflow.json'
        workflow = read(workflow_path)
        workflow.update(execution_enabled=False, mode='setup_only',
                        active_campaign_status=current['status'])
        replace_json(workflow_path, workflow)
        report = {'campaign_id': current['campaign_id'], 'status': current['status'],
                  'trials': results, 'completed_trials': len(results), 'failure_type': failure,
                  'promote': False, 'claim_sota': False, 'independent_confirmation': False,
                  'elapsed_launcher_seconds': sum(r['elapsed_seconds'] for r in results),
                  'scope': '64Train/16 repeatedly consumed probes; exploratory, not independent confirmation',
                  'recipe_retention_gate': current['recipe_retention_gate'],
                  'prior_charged_failure': current['prior_charged_failure'],
                  'user_grant_total_opportunities': 8}
        campaign.write(ROOT / 'experiment_results/research_campaign_20261022_v4_summary.json', report)
        campaign.write(controller / 'reports/research_campaign_20261022_v4_result.json', report)
        campaign.write(log_dir / 'queue_completion.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-dir', type=Path, required=True)
    args = parser.parse_args()
    allowed = ROOT / 'outputs/agrimoe_residual_campaign_20261022_v4_queue'
    require(args.log_dir.resolve() == allowed, 'Fixed local queue output required')
    run_queue(allowed)


if __name__ == '__main__':
    main()
