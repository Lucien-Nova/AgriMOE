"""Formal residual draft contract and immutable evidence; no model imports."""

from __future__ import annotations

import math
import random
from pathlib import Path

from scripts.agrimoe_prefix_probe_protocol_v1 import digest, read, require, sha, write

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("control", "candidate")
GROUPS = ("parent_correct",) + tuple(
    f"{arm}_{condition}" for arm in ARMS for condition in ("correct", "zero_visual", "wrong_visual")
)
SEALED = (
    "registration.json",
    "provenance.json",
    "initial_bank.pt",
    "control.pt",
    "candidate.pt",
    "private_training.json",
    "private_semantic_targets.pt",
    "private_predictions.json",
    "private_references.json",
    "private_donors.json",
    "private_visual_receipts.json",
    "request_trace.json",
    "runtime.json",
)
TRAINING = {
    "epochs": 4,
    "updates": 752,
    "sample_exposures": 95996,
    "micro_batch": 1,
    "gradient_accumulation": 128,
    "shared_learning_rate": 1e-5,
    "residual_learning_rate": 1e-3,
    "weight_decay": 0.01,
    "max_answer_tokens": 256,
    "semantic_weight": 0.1,
    "semantic_policy": "pinned_train8_entities_else_ce_only",
    "checkpoint": "fixed_final",
    "epoch_tail": "mean_actual_rows_no_padding",
}
GENERATION = {"max_new_tokens": 96, "min_new_tokens": 2, "do_sample": False}


def schedule(seed, train_rows=23999, epochs=4, accumulation=128):
    require(
        type(seed) is int
        and all(type(v) is int and v > 0 for v in (train_rows, epochs, accumulation)),
        "Invalid schedule dimensions",
    )
    rng = random.Random(seed)
    result = []
    for _ in range(epochs):
        order = list(range(train_rows))
        rng.shuffle(order)
        result.extend(order[i : i + accumulation] for i in range(0, train_rows, accumulation))
    return result


def validate(config, ready=False):
    require(config["schema"] == "agrimoe.formal_residual.v1", "Formal schema")
    require(
        config["training"] == TRAINING and config["generation"] == GENERATION, "Fixed formal recipe"
    )
    require(
        config["cache"]["train_count"] == 23999
        and config["cache"]["development_count"] == 2283
        and sha(config["cache"]["sha256"]),
        "Formal cache binding",
    )
    require(
        config["evaluation"]
        == {
            "partition": "calibration",
            "count": 2283,
            "development_historically_consumed": True,
            "donors": "same_source_task_different_pair",
        },
        "Consumed Development only",
    )
    require(
        config["forbidden_partitions"] == ["Test", "Native"]
        and config["independent_confirmation"] is False,
        "Test/Native boundary",
    )
    trials = config["trials"]
    require(
        len(trials) == 3
        and len({t["seed"] for t in trials}) == 3
        and len({t["trial_id"] for t in trials}) == 3
        and len({t["gpu_uuid"] for t in trials}) == 3,
        "Three distinct seed/device bindings",
    )
    import re

    require(
        all(
            re.fullmatch(r"agrimoe_[a-z0-9_]+", t["trial_id"])
            and re.fullmatch(r"GPU-[0-9a-f-]{36}", t["gpu_uuid"])
            and type(t["seed"]) is int
            for t in trials
        ),
        "Trial identity",
    )
    out = ROOT / config["output_root"]
    require(
        Path(config["output_root"]).parts[0] == "outputs" and out.resolve() == out, "Output escape"
    )
    seconds = config["resource"]["seconds_per_trial"]
    total = config["resource"]["total_reserved_seconds"]
    require(
        config["resource"]["allocator_cap_bytes"] == 20 * 1024**3
        and config["resource"]["minimum_free_bytes"] == 24000 * 1024**2
        and config["resource"]["automatic_retries"] == 0
        and (
            (seconds is None and total is None)
            or (type(seconds) is int and seconds > 0 and total == seconds * 3)
        ),
        "Resource limits",
    )
    if ready:
        require(
            config["execution_enabled"] is True
            and config["approved_by_user"] is True
            and bool(config["authorization_reference"]),
            "Execution not authorized",
        )
        require(sha(config["source_tree_sha256"]), "Source hash not frozen")
        require(
            seconds is not None or config["resource"].get("wall_time_unlimited") is True,
            "Unbounded wall time requires explicit authorization",
        )
    return out


def checked(spec):
    path = ROOT / spec["path"]
    require(path.resolve() == path and path.is_file(), "Missing or redirected asset")
    require(digest(path) == spec["sha256"], "Asset hash mismatch")
    return path


def seal(out):
    require(not (out / "failure.json").exists(), "Cannot seal failed worker")
    value = {
        "sealed_before_analysis": True,
        "artifacts": {name: digest(out / name) for name in SEALED},
    }
    write(out / "measurement_seal.json", value)
    return digest(out / "measurement_seal.json")


def verify(out, config, trial, config_sha):
    require(not (out / "failure.json").exists(), "Failed worker")
    require(
        read(out / "registration.json") == config
        and digest(out / "registration.json") == config_sha,
        "Registration mismatch",
    )
    receipt = read(out / "completion_receipt.json")
    pro = read(out / "provenance.json")
    require(
        receipt["launcher_succeeded"] is True
        and receipt["exit_code"] == 0
        and receipt["trial_id"] == trial["trial_id"]
        and receipt["config_sha256"] == config_sha
        and receipt["measurement_seal_sha256"] == digest(out / "measurement_seal.json")
        and elapsed_allowed(config, receipt["elapsed_seconds"]),
        "Launcher receipt mismatch",
    )
    require(
        pro["config_sha256"] == config_sha
        and pro["trial"] == trial
        and pro["source_tree_sha256"] == config["source_tree_sha256"]
        and receipt["provenance_sha256"] == digest(out / "provenance.json"),
        "Provenance mismatch",
    )
    value = read(out / "measurement_seal.json")
    require(
        value["sealed_before_analysis"] is True and set(value["artifacts"]) == set(SEALED),
        "Seal fields",
    )
    require(
        all(digest(out / name) == value["artifacts"][name] for name in SEALED),
        "Sealed artifact changed",
    )
    return receipt


def validate_trace(trace, batches, dev_count):
    expected = [("gen", "parent", "correct", i) for i in range(dev_count)]
    exposures = (
        sum(batches) if all(type(value) is int for value in batches) else sum(map(len, batches))
    )
    for arm in ARMS:
        expected += [("train", arm, "correct", i) for i in range(exposures)]
        expected += [
            ("gen", arm, c, i)
            for c in ("correct", "zero_visual", "wrong_visual")
            for i in range(dev_count)
        ]
    require(len(trace) == len(expected), "Request count")
    for row, identity in zip(trace, expected):
        require(
            tuple(row[k] for k in ("kind", "arm", "condition", "position")) == identity
            and type(row["stage2"]) is int
            and row["stage2"] == 1
            and type(row["lm"]) is int
            and (row["lm"] == 1 if row["kind"] == "train" else 1 <= row["lm"] <= 96),
            "Request identity/work",
        )
    return {
        "optimizer_updates": len(batches) * 2,
        "backward_calls": exposures * 2,
        "stage2_forwards": len(trace),
        "generation_requests": dev_count * 7,
        "generation_lm_forwards": sum(r["lm"] for r in trace if r["kind"] == "gen"),
    }


def validate_samples(train, development):
    for samples in (train, development):
        ids = [str(s.stage2.sample_id) for s in samples]
        require(len(ids) == len(set(ids)), "Duplicate sample identity")
        require(
            all(sid.split("::", 1)[0] in {"cddm", "plantexpertvqa"} for sid in ids),
            "Unknown formal source",
        )
        require(
            all(
                type(s.stage2.semantics.task_id) is int
                and s.stage2.semantics.task_id in range(6)
                and s.stage2.pair_id
                for s in samples
            ),
            "Formal task/pair identity",
        )
    require(
        not ({s.stage2.sample_id for s in train} & {s.stage2.sample_id for s in development}),
        "Train/Development identity overlap",
    )
    require(
        not ({str(s.stage2.pair_id) for s in train} & {str(s.stage2.pair_id) for s in development}),
        "Train/Development pair overlap",
    )


def reference_rows(samples):
    return [
        {
            "sample_id": s.stage2.sample_id,
            "reference": s.answer,
            "dataset": str(s.stage2.sample_id).split("::", 1)[0],
            "task_category": str(s.stage2.semantics.task_id),
            "answer_mode": s.answer_mode,
            "options": list(s.options),
            "valid_letters": list(s.valid_letters),
        }
        for s in samples
    ]


def donor_indices(samples):
    groups = {}
    for i, sample in enumerate(samples):
        key = (str(sample.stage2.sample_id).split("::", 1)[0], int(sample.stage2.semantics.task_id))
        groups.setdefault(key, []).append(i)
    result = {}
    for key, indices in groups.items():
        ordered = sorted(indices, key=lambda i: str(samples[i].stage2.sample_id))
        for i in indices:
            choices = (
                j
                for j in ordered
                if str(samples[j].stage2.pair_id) != str(samples[i].stage2.pair_id)
            )
            donor = next(choices, None)
            require(donor is not None, "No observable wrong-visual donor")
            result[str(samples[i].stage2.sample_id)] = donor
    return result


def elapsed_allowed(config, elapsed):
    limit = config["resource"]["seconds_per_trial"]
    return (
        type(elapsed) in (int, float)
        and math.isfinite(elapsed)
        and elapsed >= 0
        and (limit is None or elapsed <= limit)
    )


def controller_provenance(config, config_sha):
    """Bind the new user-approved plan, never an exhausted historical campaign."""
    import subprocess

    controller = ROOT.parent / "autoresearch"
    plan_path = (ROOT / config["controller_plan"]).resolve()
    require(plan_path.parent == controller / "plans", "Controller plan escape")
    plan = read(plan_path)
    require(
        plan["execution_enabled"] is True
        and plan["approved_by_user"] is True
        and plan["campaign_id"] == config["campaign_id"]
        and plan["runtime_registration_sha256"] == config_sha
        and plan["source_tree_sha256"] == config["source_tree_sha256"]
        and plan["trials"] == config["trials"]
        and plan["resource"] == config["resource"]
        and plan["test_native_access"] is False,
        "Controller authorization differs",
    )
    return {
        "controller_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=controller, text=True
        ).strip(),
        "controller_plan_sha256": digest(plan_path),
    }
