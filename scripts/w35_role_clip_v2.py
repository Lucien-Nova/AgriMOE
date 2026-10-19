"""Single-variable clipping control with a shared unit L2 budget across five roles."""

from __future__ import annotations

import math

from scripts import w35_equal_exposure as source
from scripts import w35_lr_control as lr

ARMS = ("global_clip", "role_clip")
ACCUMULATION = {arm: 4 for arm in ARMS}
CHECK_EXPOSURES = source.CHECK_EXPOSURES
EXPOSURE_CAP = source.EXPOSURE_CAP
ROLES = ("bridge", "expert_adapter", "lora", "residual", "w25_summary_adapter")
CLIPPING = {
    "control": "global_l2_1",
    "treatment": "equal_role_l2_budget",
    "global_max_norm": 1.0,
    "role_count": 5,
    "role_max_norm": 1.0 / math.sqrt(5),
    "roles": list(ROLES),
    "threshold_source": "algebraic_equal_budget_no_monitor_or_test_fit",
}
resource_readiness = source.resource_readiness


def phase_for_profile(phase, arm):
    if arm not in ARMS:
        raise ValueError("Unregistered arm")
    return lr.phase_for_arm(phase, "original_adapter_lr")


def paired_pack(pack, source_sha, config_sha):
    if pack["config_sha256"] != source_sha:
        raise ValueError("Source Train-pack registration changed")
    return {
        "config_sha256": config_sha,
        "context": pack["context"],
        "arms": {arm: pack["arms"]["format_aligned"] for arm in ARMS},
    }


def exposure_schedule(ids, arm):
    if arm not in ARMS:
        raise ValueError("Unregistered arm")
    return source.exposure_schedule(ids, "accumulation_4")


def is_monitor_step(step, arm):
    if arm not in ARMS:
        raise ValueError("Unregistered arm")
    return source.is_monitor_step(step, "accumulation_4")


def common_exposure_snapshots(summaries):
    if set(summaries) != set(ARMS):
        raise ValueError("Both fresh control and treatment required")
    common = set(CHECK_EXPOSURES)
    for arm in ARMS:
        entries = summaries[arm]["snapshots"]
        seen = set()
        for entry in entries:
            step, exposure = entry["step"], entry["exposures"]
            if (
                type(step) is not int
                or type(exposure) is not int
                or step * 4 != exposure
                or exposure not in (0, *CHECK_EXPOSURES)
                or exposure in seen
            ):
                raise ValueError("Registered equal-exposure snapshots required")
            seen.add(exposure)
        if not {0, 64} <= seen:
            raise ValueError("Both arms require parent and first boundary")
        common.intersection_update(seen)
    return sorted(common)


def grouped_parameters(model, role_for_name):
    groups = {r: [] for r in ROLES}
    seen = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        role = role_for_name(name)
        if role not in groups or id(parameter) in seen:
            raise ValueError("Unexpected trainable role or duplicate parameter")
        seen.add(id(parameter))
        groups[role].append(parameter)
    if any(not ps for ps in groups.values()):
        raise ValueError("Every registered role must have trainable parameters")
    return groups


def norms(groups, torch):
    result = {}
    for role, parameters in groups.items():
        grads = [p.grad for p in parameters if p.grad is not None]
        if any(g.is_sparse or not torch.isfinite(g).all() for g in grads):
            raise FloatingPointError("Nonfinite or sparse gradient; no mutation permitted")
        result[role] = math.sqrt(sum(float(g.detach().double().square().sum()) for g in grads))
    return result


def clip(model, role_for_name, arm, torch):
    if arm not in ARMS:
        raise ValueError("Unknown clipping arm")
    groups = grouped_parameters(model, role_for_name)
    before = norms(groups, torch)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if arm == "global_clip":
        total = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        caps = {role: None for role in ROLES}
        coefficients = {role: min(1.0, 1.0 / (float(total) + 1e-6)) for role in ROLES}
    else:
        total = torch.tensor(
            math.sqrt(sum(v * v for v in before.values())), device=parameters[0].device
        )
        caps = {role: CLIPPING["role_max_norm"] for role in ROLES}
        coefficients = {}
        for role, ps in groups.items():
            value = torch.nn.utils.clip_grad_norm_(ps, caps[role], error_if_nonfinite=True)
            coefficients[role] = min(1.0, caps[role] / (float(value) + 1e-6))
    after = norms(groups, torch)
    total_after = math.sqrt(sum(v * v for v in after.values()))
    if total_after > 1.0 + 1e-5:
        raise RuntimeError("Shared global L2 budget exceeded")
    return total, {
        "arm": arm,
        "before": before,
        "after": after,
        "caps": caps,
        "coefficients": coefficients,
        "total_after": total_after,
        "any_clipped": any(v < 1 for v in coefficients.values()),
        "global_budget": 1.0,
        "missing_grad_tensors": {r: sum(p.grad is None for p in ps) for r, ps in groups.items()},
        "zero_grad_tensors": {
            r: sum(p.grad is not None and not bool(p.grad.count_nonzero()) for p in ps)
            for r, ps in groups.items()
        },
    }


def parameter_snapshot(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def update_geometry(model, before, role_for_name, torch):
    squares = {r: [0.0, 0.0] for r in ROLES}
    if set(before) != {n for n, p in model.named_parameters() if p.requires_grad}:
        raise ValueError("Trainable roster changed across update")
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        role = role_for_name(name)
        old = before[name].double()
        delta = parameter.detach().cpu().double() - old
        if not torch.isfinite(delta).all():
            raise FloatingPointError("Nonfinite actual parameter update")
        squares[role][0] += float(delta.square().sum())
        squares[role][1] += float(old.square().sum())
    return {
        r: {
            "delta_l2": math.sqrt(v[0]),
            "parameter_l2_before": math.sqrt(v[1]),
            "relative_delta": math.sqrt(v[0] / v[1]) if v[1] else None,
        }
        for r, v in squares.items()
    }


def verify_optimizer_coverage(model, optimizer, role_for_name):
    groups = grouped_parameters(model, role_for_name)
    expected = {r: {id(p) for p in ps} for r, ps in groups.items()}
    observed = {}
    all_ids = []
    for group in optimizer.param_groups:
        role = group["name"]
        if role in observed or role not in expected:
            raise ValueError("Duplicate/unknown optimizer role")
        observed[role] = {id(p) for p in group["params"]}
        all_ids.extend(id(p) for p in group["params"])
    if observed != expected or len(set(all_ids)) != len(all_ids):
        raise ValueError("Optimizer must cover each trainable exactly once")


def tensor_digest(tensor, torch):
    import hashlib

    value = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def value_guard(model, torch):
    parameters = {
        n: {
            "object_id": id(p),
            "shape": list(p.shape),
            "dtype": str(p.dtype),
            "requires_grad": p.requires_grad,
        }
        for n, p in model.named_parameters()
    }
    frozen = {
        n: tensor_digest(p, torch) for n, p in model.named_parameters() if not p.requires_grad
    }
    persistent, nonpersistent, flags = {}, {}, {}
    for name, module in model.named_modules():
        for key, value in module._buffers.items():
            if value is not None:
                target = nonpersistent if key in module._non_persistent_buffers_set else persistent
                target[f"{name}.{key}"] = tensor_digest(value, torch)
        for key in ("router_locked", "active_noise"):
            if hasattr(module, key):
                value = getattr(module, key)
                if not isinstance(value, (bool, float, int)):
                    raise ValueError("Unexpected router flag type")
                flags[f"{name}.{key}"] = value
    controller = getattr(model, "moe_controller", None)
    if controller is not None:
        if type(controller.router_locked) is not bool:
            raise ValueError("Explicit controller lock flag must be boolean")
        flags["__moe_controller.router_locked"] = controller.router_locked
        for index, layer in enumerate(controller.layers):
            noise = layer.router.active_noise
            if type(noise) not in (float, int) or not math.isfinite(noise):
                raise ValueError("Explicit controller noise must be a finite number")
            flags[f"__moe_controller.layers.{index}.active_noise"] = noise
    return {
        "parameters": parameters,
        "frozen_value_sha256": frozen,
        "persistent_buffer_sha256": persistent,
        "nonpersistent_buffer_sha256": nonpersistent,
        "router_flags": flags,
    }


def assert_value_guard(model, before, torch):
    after = value_guard(model, torch)
    for key in ("parameters", "frozen_value_sha256", "persistent_buffer_sha256", "router_flags"):
        if before[key] != after[key]:
            raise RuntimeError(f"Frozen value/identity guard failed: {key}")
    # Nonpersistent caches may grow; record them rather than silently calling them immutable.
    after["changed_nonpersistent_buffers"] = sorted(
        k
        for k in set(before["nonpersistent_buffer_sha256"])
        | set(after["nonpersistent_buffer_sha256"])
        if before["nonpersistent_buffer_sha256"].get(k)
        != after["nonpersistent_buffer_sha256"].get(k)
    )
    return after


def adam_summary(optimizer, torch):
    result = {}
    for group in optimizer.param_groups:
        m2, v2, ratio, count = 0.0, 0.0, 0.0, 0
        steps = set()
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            if not state:
                continue
            m, v = state["exp_avg"].detach(), state["exp_avg_sq"].detach()
            step = int(state["step"])
            steps.add(step)
            denominator = (v.double() / (1.0 - group["betas"][1] ** step)).sqrt()
            m2 += float(m.double().square().sum())
            v2 += float(v.double().square().sum())
            ratio += float((group["eps"] / (denominator + group["eps"])).sum())
            count += parameter.numel()
        result[group["name"]] = {
            "steps": sorted(steps),
            "first_moment_l2": math.sqrt(m2),
            "second_moment_l2": math.sqrt(v2),
            "mean_epsilon_fraction_of_denominator": ratio / count if count else None,
            "state_parameter_count": count,
        }
    return result


def update_vectors(model, before):
    return {n: p.detach().cpu() - before[n] for n, p in model.named_parameters() if p.requires_grad}


def paired_update_cosines(control, treatment, role_for_name, torch):
    if set(control) != set(treatment):
        raise ValueError("Paired update tensor roster differs")
    accum = {r: [0.0, 0.0, 0.0] for r in ROLES}
    for n, a in control.items():
        b = treatment[n]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("Paired update tensor shape/dtype differs")
        a, b = a.double().reshape(-1), b.double().reshape(-1)
        role = role_for_name(n)
        accum[role][0] += float(a.dot(b))
        accum[role][1] += float(a.dot(a))
        accum[role][2] += float(b.dot(b))
    return {
        r: max(-1.0, min(1.0, v[0] / math.sqrt(v[1] * v[2]))) if v[1] * v[2] else None
        for r, v in accum.items()
    }
