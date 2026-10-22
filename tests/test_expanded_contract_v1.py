from types import SimpleNamespace
from copy import deepcopy
from pathlib import Path
import pytest
import torch
from scripts import agrimoe_expanded_contract_v1 as p
from scripts import train_agrimoe_expanded_contract_v1 as runner
from scripts import audit_agrimoe_expanded_contract_v1 as audit


def test_fixed_metadata_and_counts():
    config = p.shared.read(p.shared.ROOT / f'configs/development/{p.TRIAL}.json')
    p.validate(config)
    assert len(p.TRAIN_INDICES) == 32 and len(p.DEV_INDICES) == 12
    trace = [{**r, 'stage2': 1, 'lm': 1} for r in audit.expected_trace()]
    audit.audit_trace(trace)
    assert sum(r['kind'] == 'train' for r in trace) == 64
    assert sum(r['kind'] == 'gen' for r in trace) == 84
    trace[12]['lm'] = 2
    with pytest.raises(ValueError, match='trace'):
        audit.audit_trace(trace)
    config['training'] = {**config['training'], 'updates_per_arm': 9}
    with pytest.raises(ValueError, match='Fixed contract'):
        p.validate(config)


def test_new_budget_eight_slots_seven_leases_and_failure_charge(tmp_path, monkeypatch):
    from scripts import agrimoe_campaign_20261022_v5 as c
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    for i in range(8):
        conf = {'experiment_id': f'agrimoe_test_{i}'}
        if i == 0:
            with pytest.raises(RuntimeError):
                with c.reserve(conf, 'a' * 64): raise RuntimeError('charged')
        else:
            with c.reserve(conf, 'a' * 64) as lease: assert len(lease['fds']) == 7
    with pytest.raises(ValueError, match='exhausted'):
        with c.reserve({'experiment_id': 'agrimoe_ninth'}, 'a' * 64): pass
    assert len(list(c.folder().glob('*.completion.json'))) == 8


@pytest.mark.parametrize('arm', ['control', 'candidate'])
def test_real_cpu_steps_original_targets_semantics_visuals_and_optimizer(monkeypatch, arm):
    from test_direct_visual_residual_v4 import Model
    from scripts.train_agrimoe_direct_visual_residual_v4 import active_names
    from scripts.train_agrimoe_mean_residual_v1 import Requests
    from scripts.audit_agrimoe_direct_visual_residual_v4 import check_reports
    from scripts import agrimoe_training_targets_v1 as targets

    class Batch(SimpleNamespace):
        def to(self, device): return self
    def training_batch(samples, collator):
        sample = samples[0]; visual = sample.stage2.visual_tokens.unsqueeze(0)
        return Batch(stage2=SimpleNamespace(visual_tokens=visual, value=visual,
            task_ids=torch.ones(1, dtype=torch.long), sample_ids=(sample.stage2.sample_id,)),
            questions=('q',), answers=(sample.answer,))
    monkeypatch.setattr(targets, 'training_batch', training_batch)
    model = Model(); model.max_answer_tokens = 256
    model.tokenizer = SimpleNamespace(eos_token_id=3, encode=lambda text, **kw: [2])
    parent = {n: v.detach().clone() for n, v in model.state_dict().items()}
    roles = {'bridge': ['bridge.weight', 'bridge.bias'], 'lora': ['language_model.lora_adapter.weight']}
    names = active_names(model, roles, arm, parent)
    samples = [SimpleNamespace(answer='a', stage2=SimpleNamespace(sample_id=str(i),
        visual_tokens=torch.arange(12).float().reshape(3, 4) + 1)) for i in range(512)]
    meta = [{'sample_id': str(i), 'source': 'cddm' if i < 256 else 'plantexpertvqa',
             'entity': str(i % 8)} for i in range(512)]
    pack = {'train': samples, 'metadata': {'train': meta}}
    spec = {'classes': {s: [str(i) for i in range(8)] for s in ('cddm', 'plantexpertvqa')}}
    table = torch.nn.functional.normalize(torch.arange(32).float().reshape(8, 4) + 1, dim=-1)
    tables = {s: table for s in spec['classes']}
    with Requests(model) as observed:
        reports, states, receipts, semantic, visuals = runner.train_arm(
            model, names, pack, None, tables, spec, observed, arm, device='cpu')
    check_reports(reports, names, states, updates=8)
    assert len(visuals) == len(observed.records) == 32
    audit.audit_training_receipts(pack, model.tokenizer, {'control': receipts, 'candidate': receipts},
                                  {'control': semantic, 'candidate': semantic}, spec, tables)
    assert torch.equal(model.language_model.base.weight, parent['language_model.base.weight'])
    assert not torch.equal(model.language_model.lora_adapter.weight, parent['language_model.lora_adapter.weight'])
    extra = p.shared.prior.EXTRA_NAME
    assert bool(torch.count_nonzero(model.state_dict()[extra])) is (arm == 'candidate')
    receipts[0]['answer_token_ids'] = [7, 3]
    with pytest.raises(ValueError, match='original target'):
        audit.audit_training_receipts(pack, model.tokenizer, {'control': receipts, 'candidate': receipts},
                                      {'control': semantic, 'candidate': semantic}, spec, tables)


def test_full_real_registration_directory_and_runtime_sha_binding(tmp_path, monkeypatch):
    from scripts import agrimoe_campaign_20261022_v5 as c
    root = tmp_path / 'AgriMoE'; plans = tmp_path / 'autoresearch/plans'
    root.mkdir(); plans.mkdir(parents=True)
    monkeypatch.setattr(c, 'ROOT', root); monkeypatch.setattr(c, 'CAMPAIGN', plans / 'campaign.json')
    config = {'experiment_id': 'agrimoe_contract', 'controller_plan': '../autoresearch/plans/trial.json',
              'resource': {'gpu_uuid': 'synthetic'}}
    path = root / 'config.json'; c.write(path, config)
    c.write(plans / 'trial.json', {'experiment_id': config['experiment_id'], 'execution_enabled': True,
                                 'runtime_registration_sha256': c.digest(path)})
    c.write(c.CAMPAIGN, {'execution_enabled': True, 'resource_envelope': c.ENVELOPE,
        'test_native_access': False, 'approved_trial_ids': [config['experiment_id']],
        'approved_gpu_uuids': ['synthetic']})
    assert c.authorize(config, path) == plans / 'trial.json'
    config['controller_plan'] = 'plans/trial.json'
    with pytest.raises(ValueError, match='Plan escaped'): c.authorize(config, path)
