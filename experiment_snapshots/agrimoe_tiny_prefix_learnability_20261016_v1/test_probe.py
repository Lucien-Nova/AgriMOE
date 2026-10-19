"""CPU checks for the new intervention; no production-model or data loading."""
import importlib.util
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('tiny_probe', HERE / 'run_probe.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
prior_path = HERE.parent / 'agrimoe_connector_crop_alignment_20261016_v1/run_alignment.py'
prior = probe.load_prior({'path': str(prior_path), 'sha256': probe.sha(prior_path)})


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    def forbidden(*args, **kwargs):
        raise AssertionError('CPU tests must not access GPU')
    monkeypatch.setattr(torch.cuda, 'get_device_properties', forbidden)
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', forbidden)


def test_selection_is_deterministic_order_independent():
    rows = [{'source': source, 'entity': entity, 'sample_id': f'{source}/{entity}/{i}'}
            for source in ('b', 'a') for entity in ('z', 'm', 'a') for i in range(4)]
    a = probe.select_rows(rows)
    assert a == probe.select_rows(list(reversed(rows)))
    assert [(r['source'], r['entity']) for r in a] == [('a', 'a'), ('a', 'm'), ('b', 'a'), ('b', 'm')]
    assert len({r['sample_id'] for r in a}) == 4


def test_selection_rejects_insufficient_entities():
    with pytest.raises(ValueError):
        probe.select_rows([{'source': 'a', 'entity': 'one', 'sample_id': 'x'}])


def test_prefix_conditions_use_same_source_donor_and_receiver_mask():
    prefix = torch.arange(24.).reshape(4, 3, 2)
    mask = torch.ones(4, 3, dtype=torch.bool)
    donor = [1, 0, 3, 2]
    visual, valid = probe.prefix_condition(prefix, mask, [0, 2], donor, 'wrong_visual')
    assert torch.equal(visual, prefix[[1, 3]]) and torch.equal(valid, mask[[0, 2]])
    visual, valid = probe.prefix_condition(prefix, mask, [0, 2], donor, 'zero_visual')
    assert torch.count_nonzero(visual) == 0 and torch.equal(valid, mask[[0, 2]])


def test_prefix_context_restores_instance_topology_even_on_exception():
    class Model:
        def _prepare_visual_prefix(self, predictions):
            return 'original'
    model = Model()
    with pytest.raises(RuntimeError):
        with probe.temporary_prefix(model, 'replacement', 'mask'):
            assert model._prepare_visual_prefix(None) == ('replacement', 'mask')
            raise RuntimeError('test')
    assert '_prepare_visual_prefix' not in model.__dict__
    assert model._prepare_visual_prefix(None) == 'original'
    old = lambda predictions: 'instance'
    model._prepare_visual_prefix = old
    with probe.temporary_prefix(model, 'replacement', 'mask'):
        pass
    assert model._prepare_visual_prefix is old


class Route:
    @contextmanager
    def route(self, *args, **kwargs):
        yield


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage2_model = nn.Linear(1, 1, bias=False)
        self.language_model = nn.Linear(1, 3, bias=False)
        with torch.no_grad():
            self.language_model.weight.copy_(torch.tensor([[-1.], [1.], [0.]]))
        self.tokenizer = SimpleNamespace(eos_token_id=2)
        self.moe_controller = Route()

    def _prepare_visual_prefix(self, predictions):
        return torch.zeros(1, 1, 1), torch.ones(1, 1)

    def _language_inputs(self, visual, mask, questions, answers):
        return visual.expand(1, 3, 1), torch.ones(1, 3), torch.tensor([[-100, 1, 2]])

    def _decoder_visual_summary(self, *args):
        return None

    def _decoder_expert_features(self, *args):
        return None


def test_external_prefix_gradients_through_frozen_decoder_and_update_only_prefix():
    model = Toy().eval().requires_grad_(False)
    stage = model.stage2_model
    decoder = model.language_model
    class Stage(nn.Module):
        def __init__(self):
            super().__init__(); self.frozen = stage
        def forward(self, image):
            return {'predictions': {'pooled_query': self.frozen(image)}}
    class Decoder(nn.Module):
        def __init__(self):
            super().__init__(); self.frozen = decoder
        def forward(self, inputs_embeds, **kwargs):
            return SimpleNamespace(logits=self.frozen(inputs_embeds))
    model.stage2_model, model.language_model = Stage(), Decoder()
    model.eval()
    prefix = nn.Parameter(torch.ones(1, 1, 1))
    mask = torch.ones(1, 1)
    batch = SimpleNamespace(stage2=torch.ones(1, 1), questions=('which?',), answers=('crop',))
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    audit = {}
    with probe.temporary_prefix(model, prefix[:], mask):
        loss = prior.crop_forward(model, batch, [{'input_ids': [1], 'crop_indices': [0]}], audit)
    loss.backward()
    prior.first_backward_audit(model, {'moe': []}, audit)
    assert audit['prefix_gradient_finite'] and audit['prefix_gradient_norm'] > 0
    assert prefix.grad is not None and torch.isfinite(prefix.grad).all()
    assert all(p.grad is None for p in model.parameters())
    optimizer = torch.optim.AdamW([prefix], lr=.01, weight_decay=0)
    before = prefix.detach().clone()
    optimizer.step()
    assert not torch.equal(before, prefix)
    assert all(torch.equal(initial[n], p) for n, p in model.named_parameters())


def gate_data():
    after = {c: {'crop_accuracy': a} for c, a in zip(probe.CONDITIONS, (.75, .5, .5))}
    audit = dict.fromkeys(('finite', 'active_changed', 'frozen_invariant', 'exact_budget'), True)
    return after, audit


def test_gate_is_inclusive_diagnostic_not_promotion():
    value = probe.gate(*gate_data())
    assert value['passed'] and value['diagnostic_only'] and value['promote'] is False


@pytest.mark.parametrize('key', ['finite', 'active_changed', 'frozen_invariant', 'exact_budget'])
def test_gate_requires_integrity(key):
    after, audit = gate_data(); audit[key] = False
    assert not probe.gate(after, audit)['passed']


@pytest.mark.parametrize('condition,value', [('correct', .749), ('zero_visual', .501), ('wrong_visual', .501)])
def test_gate_rejects_metric_failure(condition, value):
    after, audit = gate_data(); after[condition]['crop_accuracy'] = value
    assert not probe.gate(after, audit)['passed']


def test_budget_and_no_data_expansion():
    b = probe.BUDGET
    assert b['optimizer_updates'] == 2 * 32
    assert b['backward_calls'] == 2 * 32 * 2
    assert b['training_teacher_forced_sample_forwards'] == 2 * 32 * 4
    assert b['candidate_teacher_forced_sample_forwards'] == 2 * 2 * 3 * 4 * 8
    assert b['fresh_generations'] == b['candidate_prefix_sample_forwards'] == 2 * 2 * 3 * 4
    assert b['stage2_sample_forwards_upper_bound'] == 4 + 256 + 48 + 48
    assert not probe.SCOPE['data_expansion_started'] and not probe.SCOPE['sft_started']


def test_artifacts_refuse_overwrite_and_run_refuses_reentry(tmp_path, monkeypatch):
    path = tmp_path / 'fixed.json'
    probe.write(path, {'a': 1})
    with pytest.raises(ValueError):
        probe.write(path, {'a': 2})
    monkeypatch.setattr(probe, 'HERE', tmp_path)
    (tmp_path / 'run_started.lock').write_text('{}')
    with pytest.raises(ValueError, match='already attempted'):
        probe.run({}, tmp_path / 'config.json')
