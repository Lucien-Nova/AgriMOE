import torch
from torch.nn import functional as F
from scripts.train_select_uft_r2s_focal_w10 import CANDIDATES, focal_gamma, focal_loss

def test_focal_zero_is_cross_entropy_and_gammas_are_frozen() -> None:
    logits=torch.tensor([[2.,0.],[0.,2.]])
    targets=torch.tensor([0,1])
    assert torch.allclose(focal_loss(logits,targets,0.),F.cross_entropy(logits,targets))
    assert [focal_gamma(name) for name in CANDIDATES]==[0.,.5,1.]
