import json
import sys
from types import SimpleNamespace
import pytest
from scripts import orchestrate_agrimoe_replay_protected_pilot as pipeline


def setup_pipeline(monkeypatch, tmp_path, passed=True):
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    (tmp_path / 'contract.json').write_text(json.dumps({'passed': passed}))
    (tmp_path / 'science.json').write_text(json.dumps({'resources': {'gpu_uuids': ['gpu1', 'gpu5']}}))
    (tmp_path / 'code.py').write_text('# sealed\n')
    spec = {'path': 'code.py', 'sha256': pipeline.sha(tmp_path / 'code.py')}
    seal = {'artifacts': [spec], 'protected_artifacts': [spec],
            'contract_audit': 'contract.json', 'science_config': 'science.json',
            'pipeline_dir': 'pipeline', 'evaluation_config': 'evaluation.json',
            'result_path': 'result.json'}
    path = tmp_path / 'seal.json'
    path.write_text(json.dumps(seal))
    monkeypatch.setattr(sys, 'argv', ['pipeline', '--seal', str(path),
                                    '--seal-sha256', pipeline.sha(path)])


def test_contract_failure_never_launches(monkeypatch, tmp_path):
    setup_pipeline(monkeypatch, tmp_path, passed=False)
    monkeypatch.setattr(pipeline.subprocess, 'run', lambda *a, **k: pytest.fail('GPU command ran'))
    with pytest.raises(ValueError, match='contract has not passed'):
        pipeline.main()
    assert not (tmp_path / 'pipeline').exists()


def test_changed_code_never_launches(monkeypatch, tmp_path):
    setup_pipeline(monkeypatch, tmp_path)
    (tmp_path / 'code.py').write_text('changed')
    with pytest.raises(ValueError, match='Artifact changed'):
        pipeline.main()


def test_failure_records_state_no_retry(monkeypatch, tmp_path):
    setup_pipeline(monkeypatch, tmp_path)
    calls = []
    def fail(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(pipeline.subprocess, 'run', fail)
    with pytest.raises(RuntimeError, match='no automatic retry'):
        pipeline.main()
    state = json.loads((tmp_path / 'pipeline/status.json').read_text())
    assert len(calls) == 1
    assert state['status'] == 'FAILED_NO_RETRY'


def test_complete_stops_after_development(monkeypatch, tmp_path):
    setup_pipeline(monkeypatch, tmp_path)
    calls = []
    def success(command, **kwargs):
        calls.append((command, kwargs['env']['CUDA_VISIBLE_DEVICES']))
        (tmp_path / 'result.json').write_text(json.dumps({'comparison': {'passed': False}}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(pipeline.subprocess, 'run', success)
    pipeline.main()
    state = json.loads((tmp_path / 'pipeline/status.json').read_text())
    assert len(calls) == 6
    assert calls[-1][1] == 'gpu5'
    assert state['status'] == 'COMPLETE'
    assert state['decision'] == 'STOP_THIS_REPLAY_RECIPE_WITHOUT_TEST'
    assert state['protected_artifacts_unchanged'] is True
