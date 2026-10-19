import torch

from agrimoe.models.language.prototype_entity_probe import (
    add_confidence_gated_prototype_residual,
)
from scripts.train_select_uft_r2s_prototype_w13 import replay_weights


def test_w13_replay_excludes_validation_and_uses_two_to_one_domain_weight() -> None:
    old_fit = torch.tensor([0, 2])
    new_fit = torch.tensor([5, 6, 7])
    observed = replay_weights(9, old_fit, new_fit)
    assert torch.isclose(observed.sum(), torch.tensor(1.0, dtype=torch.float64))
    assert torch.isclose(observed[old_fit].sum(), torch.tensor(4 / 7, dtype=torch.float64))
    assert torch.isclose(observed[new_fit].sum(), torch.tensor(3 / 7, dtype=torch.float64))
    assert observed[[1, 3, 4, 8]].sum() == 0


def test_confidence_gate_is_bounded_and_smaller_for_certain_base() -> None:
    disease = torch.tensor([[8.0, 0.0], [0.1, 0.0]])
    prototype = torch.tensor([[0.0, 8.0], [0.0, 3.0]])

    mixed, gate = add_confidence_gated_prototype_residual(disease, prototype, 0.25)

    assert mixed.shape == disease.shape
    assert torch.all((gate >= 0) & (gate <= 0.25))
    assert gate[0] < gate[1]
