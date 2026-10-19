from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("visual_diagnostic", Path(__file__).parents[1] / "scripts/diagnose_agrimoe_visual_dependence.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

make_wrong_assignment = _module.make_wrong_assignment
prepare_conditions = _module.prepare_conditions
transform_sample = _module.transform_sample
transform_visual_tokens = _module.transform_visual_tokens


@dataclass(frozen=True)
class Row:
    sample_id: str
    dataset: str
    modality: str
    task: str
    pair_id: str
    question: str
    answer: str
    image: object


def rows():
    return [Row(f"{i}", "d", "rgb", "t", f"pair-{i}", "same question", "same answer", f"image-{i}") for i in range(4)]


def test_transformations_preserve_text_and_label():
    source = rows()[0]
    for arm in ("correct", "zero_visual"):
        actual = transform_sample(source, arm)
        assert (actual.question, actual.answer) == (source.question, source.answer)
    actual = transform_sample(source, "wrong_visual", wrong_source=rows()[1])
    assert (actual.question, actual.answer) == (source.question, source.answer)
    assert actual.image == "image-1"


def test_wrong_assignment_is_deterministic_and_not_self_pair():
    first = make_wrong_assignment(rows())
    assert first == make_wrong_assignment(rows())
    assert all(rows()[index].pair_id != rows()[first[row.sample_id]].pair_id for index, row in enumerate(rows()))


def test_zero_visual_preserves_safe_mask():
    tokens = torch.ones(2, 3)
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    zero, actual_mask = transform_visual_tokens(tokens, mask, zero=True)
    assert torch.equal(zero, torch.zeros_like(tokens))
    assert torch.equal(actual_mask, mask)


def test_prepare_has_three_arms_and_identity():
    artifact = prepare_conditions(rows(), config_sha256="config-sha")
    assert set(artifact["conditions"]) == {"correct", "zero_visual", "wrong_visual"}
    assert artifact["identity"]["count"] == 4
    assert [item["semantic_sha256"] for item in artifact["conditions"]["correct"]] == [item["semantic_sha256"] for item in artifact["identity"]["records"]]


def test_singleton_stratum_is_rejected():
    with pytest.raises(ValueError, match="two distinct pair_id"):
        make_wrong_assignment(rows()[:1])


def test_real_stage2_transformation_preserves_semantics():
    from agrimoe.data import AgriculturalSemantics, VisionLanguageSample
    from agrimoe.data.stage2 import Stage2Sample
    stage = Stage2Sample('target', torch.ones(3, 4), torch.zeros(3, dtype=torch.long),
                         AgriculturalSemantics(task_id=1), text_embedding=torch.ones(5), pair_id='p')
    source = Stage2Sample('source', torch.full((2, 4), 7.), torch.zeros(2, dtype=torch.long),
                          AgriculturalSemantics(task_id=2), pair_id='q')
    sample = VisionLanguageSample(stage, 'question', 'answer')
    other = VisionLanguageSample(source, 'other question', 'other answer')
    for arm in ('zero_visual', 'wrong_visual'):
        actual = _module.transform_stage2_sample(sample, arm, source=other)
        assert actual.question == sample.question and actual.answer == sample.answer
        assert actual.stage2.semantics is stage.semantics
        assert actual.stage2.text_embedding is stage.text_embedding
        assert actual.stage2.pair_id == stage.pair_id
        assert actual.stage2.sample_id == stage.sample_id
    assert torch.count_nonzero(_module.transform_stage2_sample(sample, 'zero_visual').stage2.visual_tokens) == 0


def test_scoring_adapter_and_bootstrap_real_schema():
    raw = [{'sample_id': str(i), 'prediction': 'yes'} for i in range(2)]
    scored = [{'sample_id': str(i), 'dataset': 'd', 'task_category': 't', 'token_f1': 1.} for i in range(2)]
    good = _module.bootstrap_rows(raw, scored)
    bad = [dict(row, token_f1=0., prediction='no') for row in good]
    result = _module.bootstrap_deltas(good, bad, bad, repeats=100)
    assert result['comparisons']['correct_minus_no_visual']['estimate'] == 1.
    assert result['comparisons']['correct_minus_no_visual']['ci95'] == [1., 1.]
    assert result['comparisons']['correct_minus_no_visual']['change_ratio'] == 1.
    assert _module._prediction_change_ratio([good[0], good[0], good[1]], [bad[0], bad[0], good[1]]) == 2 / 3
    with pytest.raises(ValueError, match='duplicate'):
        _module.bootstrap_deltas(good + good, bad + bad, bad + bad, repeats=100)


def test_prediction_view_never_calls_reference_conditioned_forward():
    from types import SimpleNamespace
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.moe_controller = SimpleNamespace(diagnostics=lambda: {'layers': ['generated']})
        def forward(self, batch):
            raise AssertionError('must not score references before seal')
        def generate(self, batch, **kwargs):
            return ['generated']
    view = _module.PredictionOnlyView(Model())
    output = view(SimpleNamespace(answers=['secret reference']))
    assert view.generate(None) == ['generated']
    assert output['moe_diagnostics']['layers'] == ['generated']
    assert output['per_sample_language_loss'].tolist() == [0.]


def test_wrong_assignment_is_bijective_with_duplicate_pairs():
    values = [dict(sample_id=str(i), dataset='d', modality='rgb', pair_id=str(i // 2)) for i in range(4)]
    assignment = make_wrong_assignment(values)
    assert len(set(assignment.values())) == len(values)
    assert all(values[source]['pair_id'] != values[int(target)]['pair_id'] for target, source in assignment.items())
