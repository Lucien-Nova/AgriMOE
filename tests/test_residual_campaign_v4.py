"""Fresh envelope rejects old IDs, retries, excess trials and cross-campaign workers."""
from pathlib import Path
import pytest
from scripts import agrimoe_campaign_20261022_v4 as c
from scripts import agrimoe_direct_residual_protocol_v4 as p


def test_seven_remaining_slots_failure_charged_and_six_leases(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    for i in range(7):
        conf = {'experiment_id': f'agrimoe_synthetic_{i}'}
        if i == 1:
            with pytest.raises(RuntimeError, match='synthetic'):
                with c.reserve(conf, 'a' * 64):
                    raise RuntimeError('synthetic')
        else:
            with c.reserve(conf, 'a' * 64) as lease:
                assert len(lease['fds']) == 6
        receipt = c.read(c.folder() / (conf['experiment_id'] + '.completion.json'))
        assert receipt['reserved_seconds'] == 7200
        assert receipt['launcher_succeeded'] is (i != 1)
    with pytest.raises(ValueError, match='exhausted'):
        with c.reserve({'experiment_id': 'agrimoe_ninth'}, 'b' * 64):
            pass
    assert len(list(c.folder().glob('*.reservation.json'))) == 7


def test_no_retry_and_old_campaign_lock(tmp_path, monkeypatch):
    import fcntl
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    conf = {'experiment_id': 'agrimoe_duplicate'}
    with c.reserve(conf, 'a' * 64):
        pass
    with pytest.raises(FileExistsError):
        with c.reserve(conf, 'a' * 64):
            pass
    lock = tmp_path / 'outputs/agrimoe_campaign_budget_research_campaign_20261022_v2/run.lock'
    with lock.open('a+') as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='lease'):
            with c.reserve({'experiment_id': 'agrimoe_new'}, 'a' * 64):
                pass


def test_closed_and_unregistered_rejected(tmp_path, monkeypatch):
    path = tmp_path / 'campaign.json'
    monkeypatch.setattr(c, 'CAMPAIGN', path)
    c.write(path, {'execution_enabled': False})
    with pytest.raises(ValueError, match='Campaign closed'):
        c.authorize({}, path)
    path.unlink()
    c.write(path, {'execution_enabled': True, 'resource_envelope': c.ENVELOPE,
                   'test_native_access': False, 'approved_trial_ids': []})
    with pytest.raises(ValueError, match='Unregistered trial'):
        c.authorize({'experiment_id': 'agrimoe_direct_visual_residual_20261022_seed20261031_v2'}, path)


def test_three_paired_seeds_and_one_extra_low_lr_single_factor():
    assert len(p.TRIALS) == 7
    for seed in range(20261033, 20261036):
        a, b = [p.shared.read(p.shared.ROOT / f'configs/development/agrimoe_direct_residual_{f}_20261022_seed{seed}_v4.json') for f in ('replicate', 'low_lr')]
        assert a['bindings'] == b['bindings']
        assert a['generation'] == b['generation'] and a['budget'] == b['budget']
        assert {k for k in a['training'] if a['training'][k] != b['training'][k]} == {'residual_learning_rate'}
        assert a['training']['residual_learning_rate'] == 1e-3
        assert b['training']['residual_learning_rate'] == 3e-4
        for conf in (a, b):
            p.validate(conf, True)
            conf['training']['residual_learning_rate'] = 1e-2
            with pytest.raises(ValueError, match='Fixed protocol'):
                p.validate(conf, True)


def test_real_directory_plan_binding_and_wrong_prefix_rejected(tmp_path, monkeypatch):
    root = tmp_path / 'AgriMoE'
    controller = tmp_path / 'autoresearch'
    (root / 'configs/development').mkdir(parents=True)
    (controller / 'plans').mkdir(parents=True)
    cp = controller / 'plans/campaign.json'
    monkeypatch.setattr(c, 'ROOT', root)
    monkeypatch.setattr(c, 'CAMPAIGN', cp)
    trial = 'agrimoe_synthetic_authorized'
    config = {'experiment_id': trial, 'resource': {'gpu_uuid': 'synthetic'},
              'controller_plan': '../autoresearch/plans/trial.json'}
    path = root / 'configs/development/trial.json'
    c.write(path, config)
    plan = controller / 'plans/trial.json'
    c.write(plan, {'execution_enabled': True, 'runtime_registration_sha256': c.digest(path),
                   'experiment_id': trial})
    c.write(cp, {'execution_enabled': True, 'resource_envelope': c.ENVELOPE,
                 'test_native_access': False, 'approved_trial_ids': [trial],
                 'approved_gpu_uuids': ['synthetic']})
    assert c.authorize(config, path) == plan
    config['controller_plan'] = 'plans/trial.json'
    with pytest.raises(ValueError, match='Plan escaped'):
        c.authorize(config, path)
    config['controller_plan'] = '../autoresearch/plans/trial.json'
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ValueError, match='Trial binding differs'):
        c.authorize(config, path)


def test_registered_paths_resolve_to_real_controller():
    for trial in p.TRIALS:
        config = p.shared.read(p.shared.ROOT / f'configs/development/{trial}.json')
        plan = (p.shared.ROOT / config['controller_plan']).resolve()
        assert plan.parent == c.CAMPAIGN.parent
        assert plan.is_file()
        assert p.shared.read(plan)['experiment_id'] == trial
