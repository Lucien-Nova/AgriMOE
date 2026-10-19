"""Exact role-state counterfactuals; no optimizer or label-based selection."""

from __future__ import annotations

import hashlib
import json

from scripts.w35_delta_tensor_audit import validate_delta_tensors


def state_digest(state: dict) -> str:
    digest = hashlib.sha256()
    for name, value in state.items():
        header = json.dumps([name, str(value.dtype), list(value.shape)])
        digest.update(header.encode() + b"\0")
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def compose_role_rollback(step0: dict, step10: dict, phase: dict, role_for_name,
                          *, role: str = "lora") -> tuple[dict, dict]:
    import torch

    if role != "lora" or role not in phase["roles"]:
        raise ValueError("Only the registered LoRA rollback is permitted")
    audits = [validate_delta_tensors(state, phase, role_for_name) for state in (step0, step10)]
    if list(step0) != list(step10) or audits[0] != audits[1]:
        raise ValueError("Snapshot names/order or role coverage differ")
    for name in step0:
        if step0[name].shape != step10[name].shape:
            raise ValueError("Snapshot tensor shape changed")
    selected = [name for name in step0 if role_for_name(name) == role]
    composed = {name: (step0 if name in selected else step10)[name].clone()
                for name in step10}
    changed = [name for name in composed if not torch.equal(composed[name], step10[name])]
    if not changed or set(changed) - set(selected):
        raise ValueError("Rollback must change LoRA values, and no other role")
    return composed, {
        "role": role, "source_tensor_audit": audits[0], "rollback_tensor_count": len(selected),
        "rollback_parameter_count": sum(step0[name].numel() for name in selected),
        "changed_from_step10_tensor_count": len(changed),
        "non_lora_step10_exact": all(torch.equal(composed[n], step10[n])
                                     for n in composed if n not in selected),
        "lora_step0_exact": all(torch.equal(composed[n], step0[n]) for n in selected),
        "step0_state_sha256": state_digest(step0), "step10_state_sha256": state_digest(step10),
        "composite_state_sha256": state_digest(composed),
    }


def assert_state_exact(model, state: dict) -> None:
    import torch

    actual = dict(model.named_parameters())
    for name, value in state.items():
        if (name not in actual or actual[name].dtype != value.dtype
                or actual[name].shape != value.shape
                or not torch.equal(actual[name].detach().cpu(), value)):
            raise ValueError(f"Exact parameter identity failed: {name}")


def frozen_guard(model) -> dict:
    if any(p.requires_grad for p in model.parameters()) or any(m.training for m in model.modules()):
        raise ValueError("Evaluation model is not fully frozen/eval")
    return {"versions": {n: p._version for n, p in model.named_parameters()},
            "buffers": {n: b.detach().cpu().clone() for n, b in model.named_buffers()}}


def assert_frozen_guard(model, before: dict, *, allowed: set[str] | None = None) -> None:
    import torch

    current = frozen_guard(model)
    allowed = set() if allowed is None else allowed
    if (set(current["versions"]) != set(before["versions"])
            or set(current["buffers"]) != set(before["buffers"])
            or any(version != before["versions"][n] for n, version in current["versions"].items()
                   if n not in allowed)
            or any(not torch.equal(b, before["buffers"][n])
                   for n, b in current["buffers"].items())):
        raise ValueError("Unexpected parameter/buffer mutation during frozen evaluation")


def copy_state_exact(model, state: dict) -> None:
    import torch

    actual = dict(model.named_parameters())
    if not state or any(n not in actual or actual[n].shape != v.shape
                        or actual[n].dtype != v.dtype for n, v in state.items()):
        raise ValueError("Cannot copy missing, reshaped or precision-mismatched parameters")
    before = frozen_guard(model)
    with torch.no_grad():
        for name, value in state.items():
            actual[name].copy_(value.to(device=actual[name].device))
    assert_state_exact(model, state)
    assert_frozen_guard(model, before, allowed=set(state))
