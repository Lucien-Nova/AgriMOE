import copy

import pytest
import torch
from torch import nn

from scripts import agrimoe_deterministic_update_v1 as d
from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import diagnose_agrimoe_update_replay_v1 as r
from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint


def test_policy_restores_every_backend_on_exception(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    before = evidence.execution_snapshot()
    with pytest.raises(RuntimeError, match="fixture"):
        with d.strict_determinism():
            q = evidence.execution_snapshot()
            assert q["deterministic_algorithms"] and not q["deterministic_warn_only"]
            assert (
                not q["cuda_flash_sdp"] and not q["cuda_mem_efficient_sdp"] and q["cuda_math_sdp"]
            )
            assert q["cudnn_deterministic"] and not q["cuda_matmul_allow_tf32"]
            raise RuntimeError("fixture")
    assert before == evidence.execution_snapshot()


def test_policy_requires_prelaunch_cublas(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(ValueError):
        with d.strict_determinism():
            pass


def exercise():
    model = nn.Linear(2, 1)
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    records = []
    step = d.observing_stepper(records)(model, optimizer, list(dict(model.named_parameters())))

    def losses():
        for _ in range(32):
            yield (model(torch.ones(1, 2)) - 3).square().mean()

    for _ in range(2):
        step.step(losses, 32)
    return records, fingerprint(model.state_dict()), model, optimizer


def test_observation_captures_actual_backward_clip_and_optimizer_and_removes_hooks():
    torch.manual_seed(1)
    records, bank, model, optimizer = exercise()
    assert len(records) == 68
    assert records[0]["kind"] == "post_micro_backward" and records[31]["micro"] == 31
    assert records[32]["kind"] == "post_clip" and records[33]["kind"] == "post_update"
    assert (
        len(optimizer._optimizer_step_pre_hooks) == len(optimizer._optimizer_step_post_hooks) == 0
    )
    torch.manual_seed(1)
    second, secondbank, _, _ = exercise()
    assert records == second and bank == secondbank


@pytest.mark.parametrize("mutation", ["exposures", "mode", "updates", "seed", "scope", "approval"])
def test_diagnostic_cannot_expand_budget(mutation):
    c = {
        "experiment_id": r.TRIAL,
        "budget": copy.deepcopy(r.BUDGET),
        "seed": 20261052,
        "updates_per_repeat": 2,
        "repeats": 2,
        "modes": list(r.MODES),
        "output_dir": "outputs/" + r.TRIAL,
        "test_native_access": False,
        "resource": copy.deepcopy(r.RESOURCE),
        "execution_enabled": True,
        "approved_by_user": True,
    }
    r.validate(c, True)
    if mutation == "exposures":
        c["budget"]["training_exposures"] += 1
    elif mutation == "mode":
        c["modes"].append("other")
    elif mutation == "updates":
        c["updates_per_repeat"] = 3
    elif mutation == "seed":
        c["seed"] = 1
    elif mutation == "scope":
        c["test_native_access"] = True
    else:
        c["approved_by_user"] = False
    with pytest.raises(ValueError):
        r.validate(c, True)
