"""CPU audit of persistent training, checkpoint deltas, requests and fixed generation pilot."""

from __future__ import annotations

import math
import os
import re
from collections import Counter

from scripts import agrimoe_mean_residual_protocol_v1 as p
from scripts import diagnose_agrimoe_update_stability_v1 as legacy
from scripts.audit_agrimoe_prefix_ablation_v1 import _compare, _number, recompute


def score(raw, references):
    # Separate implementation of frozen token F1/EM and pilot arithmetic.
    def tokens(x):
        return re.findall(r"[a-z0-9]+", x.lower())

    def f1(a, b):
        a, b = Counter(tokens(a)), Counter(tokens(b))
        if not a or not b:
            return float(a == b)
        overlap = sum((a & b).values())
        precision = overlap / sum(a.values())
        recall = overlap / sum(b.values())
        return 2 * precision * recall / max(precision + recall, 1e-12)

    groups = {
        "parent_correct",
        "control_correct",
        "control_zero_visual",
        "control_wrong_visual",
        "candidate_correct",
        "candidate_zero_visual",
        "candidate_wrong_visual",
    }
    p.require(set(raw) == groups and len(references) == 16, "Audit generation groups differ")
    results = {}
    for name, rows in raw.items():
        p.require(len(rows) == 16, "Audit prediction count differs")
        values = {"cddm": [], "plantexpertvqa": []}
        em = []
        for row, ref in zip(rows, references):
            p.require(
                set(row) == {"sample_id", "prediction"} and row["sample_id"] == ref["sample_id"],
                "Raw prediction contract differs",
            )
            values[ref["source"]].append(f1(row["prediction"], ref["reference"]))
            em.append(float(tokens(row["prediction"]) == tokens(ref["reference"])))
        p.require(all(len(x) == 8 for x in values.values()), "Audit source count differs")
        means = {source: sum(x) / 8 for source, x in values.items()}
        results[name] = {
            "micro_f1": sum(sum(x) for x in values.values()) / 16,
            "macro_source_f1": sum(means.values()) / 2,
            "em": sum(em) / 16,
            "source_f1": means,
        }
    k, c, b = results["candidate_correct"], results["control_correct"], results["parent_correct"]
    checks = {
        "f1_gain_both_ge_02": k["macro_source_f1"]
        >= max(c["macro_source_f1"], b["macro_source_f1"]) + 0.02,
        "em_not_lower": k["em"] >= max(c["em"], b["em"]),
        "no_source_drop_over_02": all(
            k["source_f1"][s] >= base["source_f1"][s] - 0.02
            for s in k["source_f1"]
            for base in (c, b)
        ),
        "correct_beats_zero_and_wrong_ge_02": all(
            k["micro_f1"] >= results["candidate_" + x]["micro_f1"] + 0.02
            for x in ("zero_visual", "wrong_visual")
        ),
    }
    return {
        "metrics": results,
        "pilot_gate": {"passed": all(checks.values()), "checks": checks},
        "interpretation": "16 parent-seen Train-derived probe; fixed final checkpoint, exploratory pilot only",
        "independent_confirmation": False,
        "promote": False,
        "claim_sota": False,
    }


def expected_requests():
    expected = []
    for condition in ("correct", "correct_replay", "zero_visual", "wrong_visual", "no_prefix"):
        for i in range(2):
            expected.append(("sentinel", "parent", condition, i))
    expected += [("gen", "parent", "correct", i) for i in range(16)]
    for arm in p.ARMS:
        expected += [("train", arm, "correct", i) for i in range(64)]
        for condition in ("correct", "zero_visual", "wrong_visual", "no_prefix"):
            expected += [("teacher", arm, condition, i) for i in range(16)]
        for condition in ("correct", "zero_visual", "wrong_visual"):
            expected += [("gen", arm, condition, i) for i in range(16)]
    return expected


def audit(config, config_sha256):
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU audit visibility required")
    out = p.validate(config, True)
    p.require(not (out / "failure.json").exists(), "Failed run")
    p.require(p.read(out / "registration.json") == config, "Registration changed")
    seal = p.read(out / "measurement_seal.json")
    p.require(
        seal["sealed_before_scoring"] is True and set(seal["artifacts"]) == p.SEALED,
        "Joint seal differs",
    )
    for name, sha in seal["artifacts"].items():
        p.require(p.shared.sha(sha) and p.digest(out / name) == sha, "Sealed artifact changed")
    pro = p.read(out / "provenance.json")
    p.require(
        pro["config_sha256"] == config_sha256
        and pro["source_tree_sha256"] == config["source_tree_sha256"],
        "Provenance differs",
    )
    folder = p.ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261020_v1"
    reservation = folder / (config["experiment_id"] + ".reservation.json")
    receipt_path = folder / (config["experiment_id"] + ".completion.json")
    receipt = p.read(receipt_path)
    p.require(
        p.digest(reservation) == pro["reservation_sha256"]
        and receipt["launcher_succeeded"] is True
        and receipt["config_sha256"] == config_sha256
        and 0 <= _number(receipt["elapsed_seconds"]) <= 1800,
        "Campaign receipt differs",
    )
    reservations = list(folder.glob("*.reservation.json"))
    p.require(
        len(reservations) <= 8
        and sum(p.read(x)["reserved_seconds"] for x in reservations) <= 14400
        and not (folder / "budget_overrun.json").exists(),
        "Campaign budget overrun",
    )
    records = p.read(out / "request_trace.json")
    expected = expected_requests()
    p.require(len(records) == len(expected), "Request count differs")
    for row, (kind, arm, condition, index) in zip(records, expected):
        p.require(
            set(row) == {"kind", "arm", "condition", "position", "stage2", "lm"}
            and (row["kind"], row["arm"], row["condition"], row["position"])
            == (kind, arm, condition, index),
            "Request identity/order differs",
        )
        p.require(
            type(row["position"]) is int and type(row["stage2"]) is int and type(row["lm"]) is int,
            "Request type differs",
        )
        p.require(
            row["stage2"] == (2 if kind == "sentinel" else 1)
            and (
                1 <= row["lm"] <= 96
                if kind == "gen"
                else row["lm"] == (4 if kind == "sentinel" else 1)
            ),
            "Request work exceeds contract",
        )
    reports = p.read(out / "private_step_reports.json")
    actual = p.read(out / "actual_budget.json")
    totals = {
        "optimizer_updates": 32,
        "backward_calls": 128,
        "stage2_sample_forwards": sum(x["stage2"] for x in records),
        "teacher_lm_sample_forwards": sum(x["lm"] for x in records if x["kind"] != "gen"),
        "generation_requests": sum(x["kind"] == "gen" for x in records),
        "generation_lm_sample_forwards": sum(x["lm"] for x in records if x["kind"] == "gen"),
    }
    p.shared.exact(actual, totals, "Actual operation budget")
    for key in (
        "optimizer_updates",
        "backward_calls",
        "stage2_sample_forwards",
        "teacher_lm_sample_forwards",
        "generation_requests",
    ):
        p.require(actual[key] == p.BUDGET[key], "Registered exact budget differs")
    p.require(actual["generation_lm_sample_forwards"] <= 10752, "Generation forward cap exceeded")
    sentinel_seal = p.read(out / "sentinel_seal.json")
    p.require(
        sentinel_seal["sealed_before_optimizer"] is True
        and sentinel_seal["sentinel_sha256"] == p.digest(out / "sentinel.json"),
        "Sentinel seal differs",
    )
    sentinel = recompute(p.read(out / "sentinel.json"))
    for name, ce in p.shared.PARENT_REPLAY_CE.items():
        p.require(
            abs(sentinel["mean_crop_ce"][name] - ce) <= 1e-5 + 1e-5 * abs(ce),
            "Sentinel reference differs",
        )
    import torch

    pack = torch.load(
        legacy.checked(config["bindings"]["train_pack"]), map_location="cpu", weights_only=False
    )
    from scripts.audit_agrimoe_visual_features_v1 import extract_pack

    extract_pack(pack)
    expected_references = [
        {"sample_id": row["sample_id"], "source": row["source"], "reference": sample.answer}
        for row, sample in zip(pack["metadata"]["probe"], pack["probe"])
    ]
    p.require(
        p.read(out / "private_references.json") == expected_references,
        "Probe reference identity/contract changed",
    )
    parent = torch.load(
        legacy.checked(config["bindings"]["parent"]), map_location="cpu", weights_only=False
    )["trainable_model"]
    role = p.read(legacy.checked(config["bindings"]["optimizer_audit"]))["trainable_names"][
        "bridge"
    ]
    teacher = p.read(out / "private_teacher_losses.json")
    p.require(set(teacher) == set(p.ARMS), "Teacher arm set differs")
    for values in teacher.values():
        p.require(
            set(values) == {"correct", "zero_visual", "wrong_visual", "no_prefix"}
            and all(
                len(rows) == 16 and all(math.isfinite(x) and x >= 0 for x in rows)
                for rows in values.values()
            ),
            "Teacher loss shape/finite differs",
        )
    runtime = p.read(out / "runtime_audit.json")
    p.require(
        type(runtime["cuda_max_memory_reserved"]) is int
        and runtime["cuda_max_memory_reserved"] <= config["resource"]["cuda_allocator_cap_bytes"],
        "Allocator exceeded",
    )
    for arm in p.ARMS:
        run = runtime[arm]
        controls = run["controls"]
        p.require(
            controls["any_training"] is False
            and controls["any_requires_grad"] is True
            and controls["auxiliary_weight"] == 0.0,
            "Execution mode differs",
        )
        for layer in controls["layers"]:
            p.require(
                layer["active_noise"] == 0.0 and layer["config"]["capacity_factor"] == 2.0,
                "Router controls differ",
            )
        p.require(
            all(
                p.shared.sha(run[key])
                for key in ("initial_full_sha256", "frozen_before_sha256", "frozen_after_sha256")
            ),
            "Invalid runtime fingerprint",
        )
        active = role + ([p.EXTRA_NAME] if arm == "candidate" else [])
        p.require(
            run["device_uuid"] == config["resource"]["gpu_uuid"]
            and run["prefix_restored"] is True
            and run["initial_full_sha256"] == runtime["control"]["initial_full_sha256"],
            "Device/reset/prefix differs",
        )
        p.require(
            run["frozen_before_sha256"] == run["frozen_after_sha256"]
            and set(run["active_names"]) == set(active),
            "Frozen/whitelist differs",
        )
        p.require(
            run["trainable_elements"]
            == sum((256 * 2048 if n == p.EXTRA_NAME else parent[n].numel()) for n in active),
            "Trainable count differs",
        )
        p.require(len(reports[arm]) == 16, "Update trace count differs")
        previous = {n: 0 for n in active}
        for i, update in enumerate(reports[arm]):
            p.require(
                update["step"] == i + 1
                and update["optimizer_updates"] == 1
                and update["backward_calls"] == 4
                and len(update["micro_losses"]) == 4
                and all(math.isfinite(x) for x in update["micro_losses"])
                and math.isfinite(update["grad_norm_before_clip"])
                and 0 <= update["grad_norm_after_clip"] <= 1.000001,
                "Persistent update invalid",
            )
            for name in active:
                wanted = previous[name] + int(name not in update["parameters_without_gradient"])
                p.require(
                    update["optimizer_parameter_steps"][name] == wanted,
                    "Optimizer continuity differs",
                )
                previous[name] = wanted
        saved = torch.load(out / (arm + ".pt"), map_location="cpu", weights_only=False)
        state = saved["trainable_model"]
        p.require(set(state) == set(parent) | {p.EXTRA_NAME}, "Small checkpoint keys differ")
        for name, before in parent.items():
            after = state[name]
            p.require(
                before.shape == after.shape
                and before.dtype == after.dtype
                and bool(torch.isfinite(after).all()),
                "Checkpoint type/finite mismatch",
            )
            if name not in active:
                p.require(torch.equal(before, after), "Frozen small tensor changed")
        p.require(
            state[p.EXTRA_NAME].shape == (2048, 256)
            and bool(torch.isfinite(state[p.EXTRA_NAME]).all()),
            "Residual shape/finite differs",
        )
        if arm == "control":
            p.require(bool((state[p.EXTRA_NAME] == 0).all()), "Control residual not zero")
        for name, expected_step in previous.items():
            opt = saved["optimizer_states"][name]
            p.require(float(opt.get("step", 0)) == expected_step, "Saved optimizer step differs")
            for value in opt.values():
                if isinstance(value, torch.Tensor):
                    p.require(bool(torch.isfinite(value).all()), "Nonfinite optimizer snapshot")
    computed = score(
        p.read(out / "private_raw_generations.json"), p.read(out / "private_references.json")
    )
    _compare(p.read(out / "result.json"), computed)
    p.write(
        out / "completion_audit.json",
        {
            "status": "CPU_AUDIT_PASS",
            "gpu_replayed": False,
            "full_frozen_base_audit": "runtime_only",
            "small_checkpoint_and_optimizer_steps_checked": True,
            "independent_generation_score_and_request_recomputation": True,
            "pilot_gate_passed": computed["pilot_gate"]["passed"],
            "measurement_seal_sha256": p.digest(out / "measurement_seal.json"),
            "completion_receipt_sha256": p.digest(receipt_path),
            "auditor_code_sha256": p.digest(__file__),
            "promote": False,
            "claim_sota": False,
        },
    )
