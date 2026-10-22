from pathlib import Path
import pytest
from scripts import run_agrimoe_residual_campaign_v4 as q
from scripts.agrimoe_direct_residual_protocol_v4 import TRIALS


@pytest.mark.parametrize('fail_at', [0, 3, None])
def test_queue_serial_audit_barrier_and_closure(tmp_path, monkeypatch, fail_at):
    root = tmp_path / 'project'
    controller = tmp_path / 'autoresearch'
    (root / 'experiment_results').mkdir(parents=True)
    (controller / 'plans').mkdir(parents=True)
    (controller / 'reports').mkdir()
    cp = controller / 'plans/campaign.json'
    monkeypatch.setattr(q, 'ROOT', root)
    monkeypatch.setattr(q.campaign, 'CAMPAIGN', cp)
    q.campaign.write(cp, {'campaign_id': 'synthetic', 'execution_enabled': True,
                          'approved_trial_ids': list(TRIALS), 'recipe_retention_gate': 'all4', 'prior_charged_failure': {'charged_opportunities': 1}})
    q.campaign.write(controller / 'workflow.json', {})
    calls = []
    def execute(trial, log_dir):
        calls.append(trial)
        if fail_at is not None and len(calls) - 1 == fail_at:
            raise RuntimeError('synthetic audit failure')
        return {'experiment_id': trial, 'elapsed_seconds': 1}
    monkeypatch.setattr(q, 'execute', execute)
    log_dir = root / 'outputs/queue'
    if fail_at is None:
        q.run_queue(log_dir)
        assert len(calls) == 7
    else:
        with pytest.raises(RuntimeError, match='audit failure'):
            q.run_queue(log_dir)
        assert len(calls) == fail_at + 1
    assert q.read(cp)['execution_enabled'] is False
    assert q.read(controller / 'workflow.json')['execution_enabled'] is False
    count = 7 if fail_at is None else fail_at
    assert q.read(log_dir / 'queue_completion.json')['completed_trials'] == count
    with pytest.raises(ValueError, match='Campaign closed'):
        q.run_queue(log_dir)
