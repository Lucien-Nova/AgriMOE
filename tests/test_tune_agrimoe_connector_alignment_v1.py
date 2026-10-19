from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts.tune_agrimoe_connector_alignment_v1 import activate_roles, acceptance, select_train, tensor_fingerprint


def test_only_registered_roles_are_trainable():
    model=nn.ModuleDict({k:nn.Linear(2,2) for k in ("bridge","lora","moe","base")})
    names={k:[f"{k}.weight",f"{k}.bias"] for k in ("bridge","lora","moe")}
    active=activate_roles(model,names,"connector_only")
    assert set(active)=={"bridge"}
    assert all(p.requires_grad==(n.startswith("bridge.")) for n,p in model.named_parameters())
    activate_roles(model,names,"joint")
    assert all(p.requires_grad==(not n.startswith("base.")) for n,p in model.named_parameters())
    with pytest.raises(ValueError,match="unknown"):activate_roles(model,names,"other")


def test_gate_requires_all_conditions():
    c={"paired_macro_token_f1":{"gain":.03,"ci_lower":.01,"max_task_drop":-.01},
       "before":{"micro_token_f1":.4},"after":{"micro_token_f1":.41}}
    assert acceptance(c)
    for key,value in (("gain",.019),("ci_lower",0.),("max_task_drop",-.021)):
        changed={**c,"paired_macro_token_f1":{**c["paired_macro_token_f1"],key:value}}
        assert not acceptance(changed)
    assert not acceptance({**c,"after":{"micro_token_f1":.399}})


def test_train_selection_ignores_answers_and_deduplicates_visual_groups():
    pool=[]
    for i in range(270):
        for dataset in ("a","b"):
            for q in (0,1):
                pool.append(SimpleNamespace(stage2=SimpleNamespace(sample_id=f"{dataset}::{i}::{q}",pair_id=str(i))))
    chosen=select_train(pool)
    assert len(chosen)==512
    assert len({(s.stage2.sample_id.split("::")[0],s.stage2.pair_id) for s in chosen})==512
    with pytest.raises(ValueError,match="512 unique"):select_train(pool[:20])


def test_fingerprint_is_order_independent_and_detects_changes():
    state={"a":torch.ones(2,dtype=torch.bfloat16),"b":torch.zeros(2),"scalar":torch.tensor(1.)}
    a=tensor_fingerprint(state,["a","b","scalar"])
    assert a==tensor_fingerprint(state,["scalar","b","a"])
    state["b"][0]=1
    assert a!=tensor_fingerprint(state,["a","b","scalar"])
