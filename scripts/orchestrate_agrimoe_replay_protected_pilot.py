"""One-shot sealed pipeline: train -> Development -> stop, without automatic retries."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal', type=Path, required=True)
    parser.add_argument('--seal-sha256', required=True)
    args = parser.parse_args()
    if sha(args.seal) != args.seal_sha256:
        raise ValueError('Execution seal changed')
    seal = json.loads(args.seal.read_text())
    for spec in seal['artifacts'] + seal['protected_artifacts']:
        if sha(ROOT / spec['path']) != spec['sha256']:
            raise ValueError(f"Artifact changed: {spec['path']}")
    contract = json.loads((ROOT / seal['contract_audit']).read_text())
    if contract.get('passed') is not True:
        raise ValueError('Data contract has not passed; no GPU training allowed')
    config_path = ROOT / seal['science_config']
    config = json.loads(config_path.read_text())
    state_dir = ROOT / seal['pipeline_dir']
    state_dir.mkdir(parents=True, exist_ok=False)
    state = {'status': 'STARTING', 'pid': os.getpid(), 'seal_sha256': args.seal_sha256,
             'started_at': datetime.now().astimezone().isoformat(), 'stages': [],
             'automatic_retries': 0, 'formal_test_forwards': 0,
             'plantdoc_confirmation_forwards': 0, 'automatic_fullscale_training': False}
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false', NCCL_P2P_DISABLE='1', NCCL_IB_DISABLE='1',
               NCCL_SOCKET_IFNAME='ens5f0',
               CUDA_VISIBLE_DEVICES=','.join(config['resources']['gpu_uuids']))
    runner = ROOT / 'scripts/tune_agrimoe_replay_protected_dev.py'
    evaluator = ROOT / 'scripts/evaluate_agrimoe_replay_protected_dev.py'
    eval_config = ROOT / seal['evaluation_config']
    contract_path = ROOT / seal['contract_audit']
    base = [str(runner), '--config', str(config_path), '--config-sha256', sha(config_path),
            '--contract-audit', str(contract_path), '--contract-audit-sha256', sha(contract_path)]
    if 'training_amendment' in seal:
        amendment_path = ROOT / seal['training_amendment']
        base.extend(['--training-amendment', str(amendment_path),
                     '--training-amendment-sha256', sha(amendment_path)])
    stages = [
        ('resource_and_parent_validate', [sys.executable, *base, '--mode', 'validate'], env, 600),
        ('communication', [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                           '--nproc_per_node=2', *base, '--mode', 'communication'], env, 600),
        ('training', [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                      '--nproc_per_node=2', *base, '--mode', 'run'], env, 10800),
        ('checkpoint_binding', [sys.executable, str(evaluator), '--mode', 'bind-checkpoints',
                                '--evaluation-config', str(eval_config)], env, 600),
        ('development_cpu_validate', [sys.executable, str(evaluator), '--mode', 'validate',
                                     '--evaluation-config', str(eval_config)], env, 1800),
        ('development_predict_score', [sys.executable, str(evaluator), '--mode', 'run',
                                       '--evaluation-config', str(eval_config), '--device', 'cuda:0'],
         dict(env, CUDA_VISIBLE_DEVICES=config['resources']['gpu_uuids'][1]), 10800),
    ]
    try:
        for name, command, stage_env, timeout in stages:
            # Reject source changes even after a long-running previous stage.
            for spec in seal['artifacts']:
                if sha(ROOT / spec['path']) != spec['sha256']:
                    raise ValueError(f"Sealed artifact changed: {spec['path']}")
            state.update(status='RUNNING', phase=name)
            record = {'name': name, 'command': command,
                      'started_at': datetime.now().astimezone().isoformat()}
            state['stages'].append(record)
            write(state_dir / 'status.json', state)
            started = time.monotonic()
            with (state_dir / f'{name}.log').open('x') as log:
                result = subprocess.run(command, cwd=ROOT, env=stage_env, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=timeout)
            record.update(returncode=result.returncode, elapsed_seconds=time.monotonic() - started)
            if result.returncode:
                raise RuntimeError(f'{name} failed with exit code {result.returncode}; no automatic retry')
        result_path = ROOT / seal['result_path']
        result = json.loads(result_path.read_text())
        state.update(status='COMPLETE', phase='STOP_AFTER_DEVELOPMENT',
                     result_sha256=sha(result_path), gate_passed=result['comparison']['passed'],
                     decision=('ELIGIBLE_FOR_SEPARATE_DEVELOPMENT_CONFIRMATION'
                               if result['comparison']['passed'] else 'STOP_THIS_REPLAY_RECIPE_WITHOUT_TEST'))
        for spec in seal['protected_artifacts']:
            if sha(ROOT / spec['path']) != spec['sha256']:
                raise ValueError(f"Protected artifact changed: {spec['path']}")
        state['protected_artifacts_unchanged'] = True
    except Exception as error:
        state.update(status='FAILED_NO_RETRY', error=str(error))
        raise
    finally:
        histories = {}
        for arm in config['arms'] if 'arms' in config else []:
            folder = ROOT / config['outputs']['run_dir'] / arm
            history_path = folder / 'rank_0_updates.json'
            if history_path.exists():
                history = json.loads(history_path.read_text())
                histories[arm] = {
                    'logged_updates': len(history),
                    'logged_exposures': history[-1]['global_exposures'] if history else 0,
                    'checkpoint_written': (folder / 'checkpoint_pilot.pt').exists(),
                }
        state['training_budget_audit'] = histories
        state['failed_step_caveat'] = (
            'On failure, logged updates do not count an interrupted microbatch or an optimizer '
            'step before audit serialization. No automatic retry; inspect stage logs before amendment.'
        )
        state['updated_at'] = datetime.now().astimezone().isoformat()
        write(state_dir / 'status.json', state)


if __name__ == '__main__':
    main()
