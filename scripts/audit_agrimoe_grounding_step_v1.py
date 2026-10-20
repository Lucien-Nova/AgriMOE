"""CPU-only independent small-checkpoint, scalar, budget and trace audit."""

from __future__ import annotations

import math
import os

from scripts import agrimoe_grounding_step_protocol_v1 as p
from scripts import audit_agrimoe_prefix_ablation_v1 as numeric
from scripts import diagnose_agrimoe_update_stability_v1 as legacy


def describe(values, names):
    p.require(set(values) == set(names), "Audit condition set differs")
    matrices, pairs, means = {}, {}, {}
    for name in names:
        rows = values[name]
        p.require(isinstance(rows, list) and len(rows) == 2, "Audit pair count differs")
        checked = []
        for row in rows:
            p.require(set(row) == {"matrix"} and len(row["matrix"]) == 2, "Audit row differs")
            p.require(all(len(cells) == 2 for cells in row["matrix"]), "Audit matrix differs")
            checked.append(
                [[numeric._number(v, nonnegative=True) for v in cells] for cells in row["matrix"]]
            )
        matrices[name] = checked
        pairs[name] = [math.fsum((r[0][0] / 2, r[1][1] / 2)) for r in checked]
        means[name] = math.fsum(r[i][i] / 4 for r in checked for i in (0, 1))
    if "correct_replay" in names:
        for a, b in zip(matrices["correct"], matrices["correct_replay"]):
            for i in (0, 1):
                for j in (0, 1):
                    p.require(
                        abs(a[i][j] - b[i][j]) <= 1e-5 + 1e-5 * abs(a[i][j]),
                        "Audit cell replay differs",
                    )
    return {
        "ce": means,
        "per_pair_ce": pairs,
        "interaction": [r[0][1] - r[0][0] - r[1][1] + r[1][0] for r in matrices["correct"]],
    }


def recompute(data):
    p.require(set(data) == set(p.ARMS), "Audit arms differ")
    result = {
        a: {
            phase: describe(data[a][phase], names)
            for phase, names in (("before", p.BEFORE), ("after", p.AFTER))
        }
        for a in p.ARMS
    }
    for arm in p.ARMS:
        for name, expected in p.PARENT_REPLAY_CE.items():
            p.require(
                abs(result[arm]["before"]["ce"][name] - expected) <= 1e-5 + 1e-5 * abs(expected),
                "Audit parent reference differs",
            )
    for name in p.BEFORE:
        for a, b in zip(data["control"]["before"][name], data["candidate"]["before"][name]):
            for i in (0, 1):
                for j in (0, 1):
                    x, y = a["matrix"][i][j], b["matrix"][i][j]
                    p.require(abs(x - y) <= 1e-5 + 1e-5 * abs(x), "Audit arm reset differs")
    c, k, b = (
        result["control"]["after"],
        result["candidate"]["after"],
        result["candidate"]["before"],
    )
    t = 1e-5 + 1e-5 * b["ce"]["correct"]
    gains = {
        n: k["ce"][n] - k["ce"]["correct"] - c["ce"][n] + c["ce"]["correct"]
        for n in ("zero_visual", "wrong_visual")
    }
    checks = {
        "candidate_own_ce_decreases": k["ce"]["correct"] < b["ce"]["correct"] - t,
        "candidate_ce_not_worse_than_control": k["ce"]["correct"] <= c["ce"]["correct"] + t,
        "both_visual_advantages_improve": min(gains.values()) > t,
        "neither_source_regresses": all(
            x <= y + 1e-5 + 1e-5 * abs(y)
            for x, y in zip(k["per_pair_ce"]["correct"], b["per_pair_ce"]["correct"])
        ),
        "both_interaction_margins_improve": all(
            x > y + t for x, y in zip(k["interaction"], c["interaction"])
        ),
    }
    return {
        "arms": result,
        "visual_advantage_gain_vs_control": gains,
        "diagnostic_effect_gate": {"passed": all(checks.values()), "checks": checks},
        "interpretation": (
            "One-step, four consumed Train examples only; no-prefix is prefix "
            "ablation, not verified model-wide text-only"
        ),
        "promote": False,
        "claim_sota": False,
        "independent_confirmation": False,
    }


def verify_training_objective(update, arm, config):
    matrices = update.get("training_matrices")
    p.require(
        isinstance(matrices, list) and len(matrices) == 2 and len(update["micro_losses"]) == 2,
        "Training objective evidence missing",
    )

    def softplus(x):
        return max(x, 0.0) + math.log1p(math.exp(-abs(x)))

    for matrix, observed in zip(matrices, update["micro_losses"]):
        p.require(
            isinstance(matrix, list)
            and len(matrix) == 2
            and all(isinstance(row, list) and len(row) == 2 for row in matrix),
            "Training matrix shape differs",
        )
        m = [[numeric._number(value, nonnegative=True) for value in row] for row in matrix]
        ce = (m[0][0] + m[1][1]) / 2
        left, right = m[0][1] - m[0][0], m[1][1] - m[1][0]
        paired = (
            ce
            + 0.25 * (softplus(1 - left) + softplus(1 + right))
            + 0.5 * softplus(1 - left + right)
        )
        expected = ce if arm == "control" else ce + config["pair_scale"] * (paired - ce)
        p.require(
            abs(numeric._number(observed) - expected) <= 1e-5 + 1e-5 * abs(expected),
            "Recorded training objective differs",
        )


def audit(config, config_sha256):
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU audit visibility required")
    out = p.validate(config, ready=True)
    p.require(not (out / "failure.json").exists(), "Failed run cannot pass audit")
    p.require(p.read(out / "registration.json") == config, "Registration changed")
    seal = p.read(out / "measurement_seal.json")
    p.require(
        seal["sealed_before_summary"] is True and set(seal["artifacts"]) == p.SEALED,
        "Seal manifest differs",
    )
    for name, sha in seal["artifacts"].items():
        p.require(p.sha(sha) and p.digest(out / name) == sha, "Sealed artifact changed")
    provenance = p.read(out / "provenance.json")
    p.require(
        provenance["config_sha256"] == config_sha256
        and provenance["source_tree_sha256"] == config["source_tree_sha256"],
        "Provenance differs",
    )
    folder = p.ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261020_v1"
    reservation = folder / (config["experiment_id"] + ".reservation.json")
    p.require(p.digest(reservation) == provenance["reservation_sha256"], "Reservation differs")
    receipt = p.read(folder / (config["experiment_id"] + ".completion.json"))
    p.require(
        receipt["launcher_succeeded"] is True
        and receipt["config_sha256"] == config_sha256
        and 0 <= numeric._number(receipt["elapsed_seconds"]) <= 1800,
        "Launcher/budget failed",
    )
    reservations = list(folder.glob("*.reservation.json"))
    p.require(
        len(reservations) <= 8
        and sum(p.read(x)["reserved_seconds"] for x in reservations) <= 14400,
        "Campaign budget exceeded",
    )
    p.require(not (folder / "budget_overrun.json").exists(), "Campaign overrun")
    p.exact(p.read(out / "actual_budget.json"), p.BUDGET, "Audit budget")
    phases = (
        tuple("before/" + n for n in p.BEFORE) + ("train",) + tuple("after/" + n for n in p.AFTER)
    )
    expected = [(arm, phase) for arm in p.ARMS for phase in phases]
    events = p.read(out / "forward_trace.json")
    p.require(len(events) == 240, "Audit trace size differs")
    for i, event in enumerate(events):
        arm, phase = expected[i // 12]
        p.exact(
            event,
            {
                "index": i,
                "arm": arm,
                "phase": phase,
                "kind": ("stage2", "lm", "lm")[i % 3],
                "batch_size": 1,
                "grad_enabled": phase == "train",
                "prefix_suppressed": phase.endswith("no_prefix"),
            },
            "Audit event",
        )
    runtime = p.read(out / "runtime_audit.json")
    updates = p.read(out / "updates.json")
    p.require(
        type(runtime["cuda_max_memory_reserved"]) is int
        and runtime["cuda_max_memory_reserved"] <= config["resource"]["cuda_allocator_cap_bytes"],
        "Allocator exceeded",
    )
    import torch

    parent = torch.load(
        legacy.checked(config["bindings"]["parent"]), map_location="cpu", weights_only=False
    )["trainable_model"]
    all_bridge = p.read(legacy.checked(config["bindings"]["optimizer_audit"]))["trainable_names"][
        "bridge"
    ]
    for arm in p.ARMS:
        active = p.select_trainable_names(all_bridge, p.trainable_policy(config, arm))
        state = runtime[arm]
        u = updates[arm]
        if config["schema"] == p.WEIGHTED_SCHEMA:
            verify_training_objective(u, arm, config)
        p.require(
            state["device_uuid"] == config["resource"]["gpu_uuid"]
            and state["prefix_restored"] is True,
            "Runtime GPU/prefix differs",
        )
        p.require(
            state["initial_frozen_sha256"] == state["after_frozen_sha256"], "Frozen runtime differs"
        )
        if config["schema"] == p.PROJECTION_SCHEMA:
            p.require(
                p.sha(state["initial_full_state_sha256"])
                and state["initial_full_state_sha256"]
                == runtime["control"]["initial_full_state_sha256"]
                and state["trainable_policy"] == p.trainable_policy(config, arm),
                "Full reset/policy differs",
            )
        else:
            p.require(
                state["initial_frozen_sha256"] == runtime["control"]["initial_frozen_sha256"],
                "Frozen reset differs",
            )
        if config["schema"] == p.PROJECTION_SCHEMA:
            p.require(
                type(state["trainable_parameter_elements"]) is int
                and state["trainable_parameter_elements"] == sum(parent[n].numel() for n in active),
                "Trainable element count differs",
            )
        controls = state["controls"]
        p.require(
            controls["any_training"] is False
            and controls["any_requires_grad"] is True
            and controls["auxiliary_weight"] == 0.0
            and bool(controls["layers"]),
            "Audit execution mode differs",
        )
        for layer in controls["layers"]:
            p.require(
                layer["active_noise"] == 0.0 and layer["config"]["capacity_factor"] == 2.0,
                "Audit router configuration differs",
            )
        p.require(
            len(state["active_names"]) == len(set(state["active_names"])) and bool(active),
            "Invalid active roster",
        )
        p.require(
            set(state["active_names"]) == set(active)
            and state["initial_active_sha256"]
            == legacy.fingerprint({n: parent[n] for n in active}),
            "Active/reset fingerprint differs",
        )
        p.require(
            u["optimizer_updates"] == 1
            and u["backward_calls"] == 2
            and u["frozen_invariant"] is True,
            "Update count/invariance differs",
        )
        p.require(
            math.isfinite(u["grad_norm_before_clip"])
            and 0 <= u["grad_norm_after_clip"] <= 1.000001,
            "Gradient clipping differs",
        )
        saved = torch.load(out / (arm + ".pt"), map_location="cpu", weights_only=False)[
            "trainable_model"
        ]
        p.require(saved.keys() == parent.keys(), "Checkpoint keys differ")
        delta = base = 0.0
        changed = elements = 0
        for name, before in parent.items():
            after = saved[name]
            p.require(
                before.dtype == after.dtype
                and before.shape == after.shape
                and bool(torch.isfinite(after).all()),
                "Checkpoint invalid",
            )
            if name not in active or name in u["parameters_without_gradient"]:
                p.require(torch.equal(before, after), "Frozen/unused small tensor changed")
            if name in active:
                delta += float((after.double() - before.double()).square().sum())
                base += float(before.double().square().sum())
                changed += int((after != before).sum())
                elements += before.numel()
        p.require(
            math.isclose(math.sqrt(delta), u["parameter_update_l2"], rel_tol=1e-8, abs_tol=1e-10),
            "Delta norm differs",
        )
        p.require(changed / elements == u["changed_element_fraction"], "Changed fraction differs")
        if base:
            p.require(
                math.isclose(
                    math.sqrt(delta / base), u["relative_update_l2"], rel_tol=1e-8, abs_tol=1e-10
                ),
                "Relative norm differs",
            )
    data = p.read(out / "measurements.json")
    for arm in p.ARMS:
        baseline = out / (arm + "_baseline.json")
        baseline_seal = p.read(out / (arm + "_baseline_seal.json"))
        p.require(
            baseline_seal["sealed_before_optimizer"] is True
            and baseline_seal["baseline_sha256"] == p.digest(baseline)
            and p.read(baseline) == data[arm]["before"],
            "Baseline seal differs",
        )
    result = recompute(data)
    numeric._compare(p.read(out / "result.json"), result)
    p.write(
        out / "completion_audit.json",
        {
            "status": "CPU_AUDIT_PASS",
            "gpu_replayed": False,
            "small_checkpoints_independently_checked": True,
            "full_frozen_base_audit": "runtime_only",
            "independent_scalar_trace_recomputation": True,
            "effect_gate_passed": result["diagnostic_effect_gate"]["passed"],
            "measurement_seal_sha256": p.digest(out / "measurement_seal.json"),
            "auditor_code_sha256": p.digest(__file__),
            "promote": False,
            "claim_sota": False,
        },
    )
