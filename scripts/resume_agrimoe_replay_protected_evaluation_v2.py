"""Resume only the registered Development evaluation; never invoke training."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_agrimoe_balanced_expansion_pilot import sha256_file, atomic_write_json


def main():
    resume_path = ROOT / 'configs/development/agrimoe_replay_protected_evaluation_resume_20261012_v2.json'
    resume = json.loads(resume_path.read_text())
    assert resume['additional_training_updates'] == resume['additional_training_exposures'] == 0
    assert not any(resume[k] for k in ('gates_changed', 'cohort_changed', 'evaluator_changed'))
    for spec in [resume['original_pipeline_status'], resume['original_seal'], resume['prior_resume_status'], resume['prior_resume_registration'], resume['wrapper'], resume['preserved_control_progress'], *resume['checkpoints'].values()]:
        assert sha256_file(ROOT / spec['path']) == spec['sha256']
    seal = json.loads((ROOT / resume['original_seal']['path']).read_text())
    for spec in seal['artifacts'] + seal['protected_artifacts']:
        assert sha256_file(ROOT / spec['path']) == spec['sha256']
    directory = ROOT / 'outputs/agrimoe_replay_protected_contract_20261012_v1'
    status_path = directory / 'evaluation_resume_status_v2.json'
    if status_path.exists():
        raise FileExistsError('Evaluation-only execution already exists; no automatic retry')
    registration = ROOT / seal['evaluation_config']
    prepare = ROOT / resume['output_dir'] / 'prepare.json'
    assert prepare.is_file()
    assert json.loads(prepare.read_text())['registration_sha256'] == sha256_file(registration)
    command = [sys.executable, str(ROOT / 'scripts/evaluate_agrimoe_replay_protected_dev_recovery_v2.py'),
               '--mode', 'run', '--evaluation-config', str(registration), '--device', 'cuda:0']
    state = {'status': 'RUNNING', 'pid': os.getpid(), 'command': command,
             'resume_registration_sha256': sha256_file(resume_path),
             'registration_sha256': sha256_file(registration), 'source_control_progress_sha256': resume['source_control_progress_sha256'], 'additional_training_updates': 0,
             'additional_training_exposures': 0, 'formal_test_forwards': 0,
             'plantdoc_confirmation_forwards': 0}
    atomic_write_json(status_path, state)
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='GPU-6277c062-34f6-99c8-c94b-728ea2a63b82',
                   OMP_NUM_THREADS='1', PYTHONPATH=str(ROOT), TOKENIZERS_PARALLELISM='false')
        result = subprocess.run(command, cwd=ROOT, env=env, check=True, timeout=10800)
        result_path = ROOT / seal['result_path']
        outcome = json.loads(result_path.read_text())
        for spec in seal['protected_artifacts']:
            assert sha256_file(ROOT / spec['path']) == spec['sha256']
        state.update(status='COMPLETE', returncode=result.returncode,
                     result_sha256=sha256_file(result_path),
                     gate_passed=outcome['comparison']['passed'], protected_artifacts_unchanged=True)
    except Exception as error:
        state.update(status='FAILED_NO_RETRY', error=str(error))
        raise
    finally:
        atomic_write_json(status_path, state)


if __name__ == '__main__':
    main()
