import torch
from scripts.train_select_uft_r2s_weak_balance_w8 import CANDIDATES, auxiliary_strength, weights

def test_w8_fixes_replay_and_orders_auxiliary_strengths() -> None:
    data={"count":6,"disease_targets":torch.tensor([0,1,2,0,1,2])}
    old=torch.tensor([0,1]); new=torch.tensor([3,4,5])
    observed=[weights(name,data,old,new) for name in CANDIDATES]
    assert all(torch.equal(observed[0], item) for item in observed[1:])
    assert torch.isclose(observed[0][old].sum(),torch.tensor(4/7,dtype=torch.float64))
    assert [auxiliary_strength(name) for name in CANDIDATES]==[0.0,0.05,0.10]
