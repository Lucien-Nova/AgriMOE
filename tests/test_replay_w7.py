import torch

from scripts.train_select_uft_r2s_replay_w7 import CANDIDATES, weights


def test_replay_weights_exclude_validation_and_preserve_domains() -> None:
    data = {"count": 8, "disease_targets": torch.tensor([0, 0, 1, 1, 0, 1, 1, 2])}
    old_fit = torch.tensor([0, 2])
    new_fit = torch.tensor([4, 5, 7])
    uniform = weights(CANDIDATES[0], data, old_fit, new_fit)
    replay = weights(CANDIDATES[1], data, old_fit, new_fit)
    balanced = weights(CANDIDATES[2], data, old_fit, new_fit)
    for observed in (uniform, replay, balanced):
        assert torch.isclose(observed.sum(), torch.tensor(1.0, dtype=torch.float64))
        assert observed[[1, 3, 6]].sum() == 0
    assert torch.isclose(replay[old_fit].sum(), torch.tensor(4 / 7, dtype=torch.float64))
    assert torch.isclose(balanced[old_fit].sum(), torch.tensor(0.5, dtype=torch.float64))
    assert torch.isclose(balanced[new_fit].sum(), torch.tensor(0.5, dtype=torch.float64))
