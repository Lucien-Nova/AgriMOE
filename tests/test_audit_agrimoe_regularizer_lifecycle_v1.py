from copy import deepcopy

import pytest

from scripts.audit_agrimoe_regularizer_lifecycle_v1 import validate_trace


def trace(arm):
    ids = [str(i) for i in range(32)]
    loss = 0 if arm == "original" else .02
    steps = [{"update": u, "exposures": u * 8, "sample_ids": [ids[i % 32] for i in range((u - 1) * 8, u * 8)],
              "moe_loss": loss, "language_loss": .5, "mean_loss": .5 + loss, "preclip_global_norm": 2.,
              "roles": {role: {"update_norm": .1} for role in ("bridge", "lora", "moe")}} for u in range(1, 65)]
    return steps, ids


@pytest.mark.parametrize("arm", ["original", "fixed"])
def test_valid_actual_trace(arm):
    steps, ids = trace(arm)
    validate_trace(steps, ids, arm)


@pytest.mark.parametrize("mutation", ["budget", "order", "regularizer", "nonfinite", "objective", "no_update"])
def test_rejects_invalid_trace(mutation):
    steps, ids = trace("fixed")
    steps = deepcopy(steps)
    if mutation == "budget": steps.pop()
    elif mutation == "order": steps[0]["sample_ids"].reverse()
    elif mutation == "regularizer": steps[0]["moe_loss"] = 0
    elif mutation == "nonfinite": steps[0]["preclip_global_norm"] = float("nan")
    elif mutation == "objective": steps[0]["mean_loss"] += .1
    else: steps[0]["roles"]["bridge"]["update_norm"] = 0
    with pytest.raises(ValueError):
        validate_trace(steps, ids, "fixed")
