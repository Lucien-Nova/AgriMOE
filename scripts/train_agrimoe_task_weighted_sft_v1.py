"""Closed-by-default matched SFT continuation; sampling is the only arm difference."""

from __future__ import annotations

import argparse
import math
import os
import random
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts import compare_agrimoe_short_decode_v1 as d
from scripts import train_agrimoe_direct_residual_formal_v1 as training

ROOT = Path(__file__).resolve().parents[1]
TRIAL = "agrimoe_task_weighted_sft_20261030_v1"
ARMS = ("uniform", "weighted")
PLANT_QUOTAS = (2, 6, 2, 6, 2, 6)
TRAINING = {
    "updates_per_arm": 256,
    "accumulation": 32,
    "micro_batch": 1,
    "exposures_per_arm": 8192,
    "shared_lr": 1e-5,
    "residual_lr": 1e-3,
    "semantic_weight": 0.1,
    "weight_decay": 0.01,
    "max_answer_tokens": 256,
    "optimizer": "fresh_adamw_each_arm",
    "checkpoint": "fixed_final",
    "roles": ["bridge", "lora", "cached_visual_residual"],
    "mode": "eval_with_grad_bf16",
}
BUDGET = {
    "optimizer_updates": 512,
    "backward_calls": 16384,
    "training_lm_forwards": 16384,
    "generation_requests": 9132,
    "stage2_forwards": 25516,
    "generation_lm_forwards_max": 876672,
    "automatic_retries": 0,
}
SEALED = (
    "registration.json",
    "provenance.json",
    "initial_bank.pt",
    "uniform.pt",
    "weighted.pt",
    "private_training.json",
    "private_predictions.json",
    "private_references.json",
    "generation_inputs.json",
    "request_trace.json",
    "runtime.json",
)


def sample_key(sample):
    return (str(sample.stage2.sample_id).split("::", 1)[0], sample.stage2.semantics.task_id)


def schedule(samples, arm, seed=20261053, updates=256):
    """Only source/task metadata may determine the Train stream."""
    d.require(arm in ARMS and type(updates) is int and updates > 0, "Schedule arguments")
    keys = [sample_key(s) for s in samples]
    d.require(
        all(
            source in ("cddm", "plantexpertvqa") and type(task) is int and task in range(6)
            for source, task in keys
        ),
        "Train-only source/task",
    )
    rng = random.Random(seed)
    if arm == "uniform":
        order = list(range(len(samples)))
        rng.shuffle(order)
        d.require(len(order) >= updates * 32, "Insufficient unique Train rows")
        return [order[i * 32 : (i + 1) * 32] for i in range(updates)]
    pools = defaultdict(list)
    for i, (source, task) in enumerate(keys):
        pools[(source, task if source == "plantexpertvqa" else -1)].append(i)
    quota = {("cddm", -1): 8, **{("plantexpertvqa", i): q for i, q in enumerate(PLANT_QUOTAS)}}
    for key, count in quota.items():
        d.require(len(pools[key]) >= updates * count, "Insufficient unique task pool")
        rng.shuffle(pools[key])
    batches = []
    for step in range(updates):
        batch = [
            index
            for key, count in quota.items()
            for index in pools[key][step * count : (step + 1) * count]
        ]
        rng.shuffle(batch)
        batches.append(batch)
    return batches


def validate(c, ready=False):
    d.require(
        c["schema"] == "agrimoe.task_weighted_sft.v1"
        and c["experiment_id"] == TRIAL
        and c["seed"] == 20261053,
        "SFT identity",
    )
    d.require(c["training"] == TRAINING and c["budget"] == BUDGET, "Matched SFT budget")
    d.require(
        c["generation"]
        == {"max_new_tokens": 96, "min_new_tokens": 1, "do_sample": False, "batch_size": 1},
        "Fixed min1 generation",
    )
    d.require(
        c["scope"]
        == {
            "train": 23999,
            "development": 2283,
            "test_access": False,
            "native_access": False,
            "independent_confirmation": False,
            "automatic_next_stage": False,
        },
        "Train/Development boundary",
    )
    d.require(
        c["sampling"]
        == {
            "uniform": "seeded_shuffle_train_without_replacement",
            "weighted_cddm_per_batch": 8,
            "weighted_plant_task_quotas": list(PLANT_QUOTAS),
        },
        "Single sampling factor",
    )
    d.require(c["output_dir"] == "outputs/" + TRIAL, "Fresh SFT output")
    out = ROOT / c["output_dir"]
    d.require(out.resolve() == out, "Output escape")
    if ready:
        from scripts.agrimoe_prefix_probe_protocol_v1 import gpu_uuid

        r = c["resource"]
        d.require(
            c["execution_enabled"] is True
            and c["approved_by_user"] is True
            and c["authorization_reference"],
            "GPU execution not authorized",
        )
        d.require(
            d.sha(c["source_tree_sha256"])
            and set(r["gpu_uuids"]) == set(ARMS)
            and all(gpu_uuid(value) for value in r["gpu_uuids"].values())
            and len(set(r["gpu_uuids"].values())) == 2
            and r["allocator_cap_bytes"] == 20 * 1024**3
            and r["minimum_free_bytes"] == 24000 * 1024**2
            and r["seconds_per_arm"] == 43200
            and r["total_gpu_seconds"] == 86400
            and r["max_concurrent_jobs"] == 2,
            "Explicit resource budget",
        )
    return out


def inputs(c, assets):
    """CPU preflight opens only registered Train/Development and sealed prior assets."""
    source = d.read(d.checked(ROOT, c["parent_registration"]))
    record = next(r for r in source["runs"] if r["seed"] == c["seed"])
    d.require(record["checkpoint"] == c["checkpoint"], "Fixed starting checkpoint")
    dev, refs = d.preflight(source, assets)
    original, original_out = d.verify_run_assets(source, record, assets)
    with d.original_asset_paths(assets):
        cache = training._load_cache(original)
    train = list(cache["train"])
    d.require(
        [s.stage2.sample_id for s in dev] == [s.stage2.sample_id for s in cache["calibration"]],
        "Development identity",
    )
    decode = Path(c["baseline_decode_output"])
    audit = d.read(d.checked(ROOT, c["baseline_audit"]))
    d.verify_measurement(source, d.checked(ROOT, c["parent_registration"]), decode)
    d.require(
        audit["status"] == "CPU_AUDIT_PASS"
        and audit["measurement_seal_sha256"] == d.digest(decode / "measurement_seal.json"),
        "Audited min1 baseline",
    )
    d.require(d.read(decode / "private_references.json") == refs, "Baseline Dev references")
    d.checked(ROOT, c["scorer"])
    d.require(
        d.digest(original_out / "private_semantic_targets.pt") == c["semantic_targets"]["sha256"]
        and d.checked(assets, c["semantic_targets"])
        == original_out / "private_semantic_targets.pt",
        "Original Train-only semantic targets",
    )
    plans = {arm: schedule(train, arm, c["seed"]) for arm in ARMS}
    expected = d.read(decode / "private_predictions.json")[f"seed{c['seed']}_min1"]
    return source, record, original, train, dev, refs, plans, expected


def trace_budget(trace, plans, dev_count=2283, arms=ARMS):
    expected = [("gen", "baseline", i) for i in range(dev_count)]
    for arm in arms:
        expected += [("train", arm, i) for i in range(sum(map(len, plans[arm])))]
        expected += [("gen", arm, i) for i in range(dev_count)]
    d.require(len(trace) == len(expected), "Request count")
    for row, (kind, arm, pos) in zip(trace, expected):
        d.require(
            row["kind"] == kind
            and row["arm"] == arm
            and row["position"] == pos
            and row["condition"] == "correct"
            and row["stage2"] == 1
            and (row["lm"] == 1 if kind == "train" else 1 <= row["lm"] <= 96),
            "Unexpected request/budget",
        )
    train_count = sum(row["kind"] == "train" for row in trace)
    return {
        "stage2_forwards": len(trace),
        "training_lm_forwards": train_count,
        "backward_calls": train_count,
        "generation_requests": len(trace) - train_count,
        "generation_lm_forwards": sum(row["lm"] for row in trace if row["kind"] == "gen"),
    }


def worker(c, path, assets, assigned_arm):
    import torch

    from scripts.agrimoe_arm_integrity_v1 import assert_arm_integrity, capture_arm_integrity
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint, tree_digest
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.train_agrimoe_mean_residual_v1 import Requests

    d.require(assigned_arm in ARMS, "Explicit assigned arm required")
    out = validate(c, True) / assigned_arm
    d.require(os.environ.get("AGRIMOE_SFT_WORKER") == str(out), "Launcher required")
    fd = int(os.environ.get("AGRIMOE_SFT_LEASE", "-1"))
    held, wanted = os.fstat(fd), (out / "launcher.lock").stat()
    d.require((held.st_dev, held.st_ino) == (wanted.st_dev, wanted.st_ino), "Lease identity")
    d.require(
        d.digest(path) == d.digest(out / "registration.json")
        and tree_digest() == c["source_tree_sha256"],
        "Frozen config/source",
    )
    props = torch.cuda.get_device_properties(0)
    d.require(
        torch.cuda.device_count() == 1
        and normalized_uuid(props.uuid) == c["resource"]["gpu_uuids"][assigned_arm],
        "Actual GPU",
    )
    torch.cuda.set_per_process_memory_fraction(
        c["resource"]["allocator_cap_bytes"] / props.total_memory
    )
    torch.cuda.reset_peak_memory_stats()
    source, record, original, train, dev, refs, plans, expected = inputs(c, assets)
    model, collator, crop, blind = d.load_model(source, record, assets)
    parent = torch.load(d.checked(assets, c["checkpoint"]), map_location="cpu", weights_only=False)[
        "trainable_model"
    ]
    parent_config = d.read(d.checked(assets, original["parent_registration"]))
    from scripts import agrimoe_direct_residual_protocol_v4 as old

    with d.original_asset_paths(assets):
        roles = d.read(old.shared.legacy.checked(parent_config["bindings"]["optimizer_audit"]))[
            "trainable_names"
        ]
    targets = torch.load(
        d.checked(assets, c["semantic_targets"]), map_location="cpu", weights_only=False
    )
    torch.save({"trainable_model": parent}, out / "initial_bank.pt")
    initial_full = fingerprint(model.state_dict())
    raw, generation, reports, receipts, runtime = {}, {}, {}, {}, {}
    with Requests(model, out / "partial_request_trace.json") as observed:

        def generate(arm):
            model.requires_grad_(False).eval()
            settings = runtime_contract(model)
            before = fingerprint(model.state_dict())
            rows, evidence = [], []
            seed_everything(c["seed"])
            for i, sample in enumerate(dev):
                batch = collator(crop.base.blind([sample])).to("cuda:0")
                blind.assert_label_blind(batch)
                d.require(
                    batch.answers == ("__INFERENCE_ONLY__",)
                    and torch.equal(
                        batch.stage2.visual_tokens[0].cpu(), sample.stage2.visual_tokens
                    ),
                    "Generation inputs",
                )
                crop.mode_guard(model)
                evidence.append(
                    {
                        "visual_sha256": visual_sha(sample),
                        "prompt_sha256": d.prompt_hash(batch.questions[0]),
                    }
                )
                observed.begin("gen", arm, "correct", i)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    answer = model.generate(batch, max_new_tokens=96, min_new_tokens=1)
                observed.end()
                d.require(len(answer) == 1 and isinstance(answer[0], str), "Generation shape")
                rows.append({"sample_id": sample.stage2.sample_id, "prediction": answer[0]})
                if (i + 1) % 25 == 0 or i + 1 == len(dev):
                    training.progress(out, "generation", arm=arm, completed=i + 1, total=len(dev))
            d.require(
                before == fingerprint(model.state_dict())
                and settings == runtime_contract(model)
                and not any(p.requires_grad or p.grad is not None for p in model.parameters()),
                "Frozen generation",
            )
            raw[arm], generation[arm] = rows, evidence

        generate("baseline")
        d.require(raw["baseline"] == expected, "Historical min1 replay differs; no training")
        for arm in (assigned_arm,):
            for p in model.parameters():
                p.grad = None
            d.restore_bank(model, parent)
            d.require(fingerprint(model.state_dict()) == initial_full, "Common full initialization")
            # Both continuation arms train the existing residual, including uniform control.
            names = training._active_names(model, roles, "candidate", parent)
            integrity = capture_arm_integrity(model, names)
            seed_everything(c["seed"])
            reports[arm], receipts[arm], states = training.train_arm(
                model,
                names,
                train,
                collator,
                observed,
                arm,
                c["seed"],
                "cuda:0",
                targets["spec"],
                targets["tables"],
                batches=plans[arm],
                on_step=lambda step, count, label=arm: training.progress(
                    out,
                    "training",
                    arm=label,
                    step=step,
                    total_steps=256,
                    completed=count,
                    total=8192,
                ),
            )
            after = assert_arm_integrity(model, integrity)
            bank = {n: model.state_dict()[n].detach().cpu() for n in parent}
            runtime[arm] = {
                "initial_full": initial_full,
                "active_names": names,
                "frozen_before": integrity["frozen_sha256"],
                "frozen_after": after["frozen_sha256"],
                "controls_before": integrity["controls"],
                "controls_after": after["controls"],
                "active_before": fingerprint({n: parent[n] for n in names}),
                "active_after": fingerprint({n: bank[n] for n in names}),
            }
            torch.save({"trainable_model": bank, "optimizer_states": states}, out / f"{arm}.pt")
            for p in model.parameters():
                p.grad = None
            generate(arm)
        budget = trace_budget(observed.records, plans, arms=(assigned_arm,))
    d.require(tree_digest() == c["source_tree_sha256"], "Source changed")
    runtime = {
        **budget,
        "arms": runtime,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "optimizer_updates": sum(r["optimizer_updates"] for v in reports.values() for r in v),
    }
    for name, value in [
        ("private_training.json", {"plans": plans, "reports": reports, "receipts": receipts}),
        ("private_predictions.json", raw),
        ("private_references.json", refs),
        ("generation_inputs.json", generation),
        ("request_trace.json", observed.records),
        ("runtime.json", runtime),
    ]:
        d.write(out / name, value)
    d.write(
        out / "measurement_seal.json", {n: d.digest(out / n) for n in sealed_files((assigned_arm,))}
    )


def sealed_files(arms):
    excluded = {f"{arm}.pt" for arm in ARMS if arm not in arms}
    return tuple(name for name in SEALED if name not in excluded)


def launch(c, path, assets, uuids):
    import fcntl
    from contextlib import ExitStack

    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    out = validate(c, True)
    d.require(
        uuids is not None
        and len(uuids) == 2
        and set(uuids) == set(c["resource"]["gpu_uuids"].values()),
        "Both explicit GPU UUIDs",
    )
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    d.require(tree_digest() == c["source_tree_sha256"], "Unfrozen source")
    plan_path = assets / c["controller_plan"]
    plan = d.read(plan_path)
    d.require(
        plan["execution_enabled"] is True
        and plan["approved_by_user"] is True
        and plan["runtime_registration_sha256"] == d.digest(path)
        and plan["resource"] == c["resource"],
        "Controller authorization",
    )
    _clean_git(assets.parent / "autoresearch", ["plans/" + plan_path.name])
    for uuid in c["resource"]["gpu_uuids"].values():
        check_gpu_resource(
            {
                "gpu_uuid": uuid,
                "min_free_bytes": c["resource"]["minimum_free_bytes"],
                "require_no_compute_apps": False,
            }
        )
    d.require(not out.exists(), "No overwrite/retry")
    out.mkdir(parents=True)
    (out / "registration.json").write_bytes(path.read_bytes())
    provenance = {
        "config_sha256": d.digest(path),
        "source_tree_sha256": tree_digest(),
        "controller_plan_sha256": d.digest(plan_path),
        "project_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "controller_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=assets.parent / "autoresearch", text=True
        ).strip(),
    }
    d.write(out / "provenance.json", provenance)
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {"GITHUB_TOKEN", "GH_TOKEN", "OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
    }
    base_env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    processes, started, codes, elapsed = {}, {}, {}, {}
    good = False
    limit = c["resource"]["seconds_per_arm"]
    try:
        with ExitStack() as stack:
            for arm in ARMS:
                child = out / arm
                child.mkdir()
                (child / "registration.json").write_bytes(path.read_bytes())
                uuid = c["resource"]["gpu_uuids"][arm]
                d.write(child / "provenance.json", {**provenance, "arm": arm, "gpu_uuid": uuid})
                lease = stack.enter_context((child / "launcher.lock").open("x"))
                log = stack.enter_context((child / "run.log").open("x"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                env = {
                    **base_env,
                    "CUDA_VISIBLE_DEVICES": uuid,
                    "AGRIMOE_SFT_WORKER": str(child),
                    "AGRIMOE_SFT_LEASE": str(lease.fileno()),
                }
                cmd = [
                    sys.executable,
                    "-u",
                    "-m",
                    "scripts.train_agrimoe_task_weighted_sft_v1",
                    "--mode",
                    "worker",
                    "--arm",
                    arm,
                    "--config",
                    str(path),
                    "--config-sha256",
                    d.digest(path),
                    "--asset-root",
                    str(assets),
                ]
                started[arm] = time.monotonic()
                processes[arm] = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=(lease.fileno(),),
                )
            while len(codes) < 2:
                for arm, proc in processes.items():
                    if arm in codes:
                        continue
                    code = proc.poll()
                    duration = time.monotonic() - started[arm]
                    if code is not None:
                        codes[arm], elapsed[arm] = code, duration
                        d.require(
                            code == 0
                            and duration <= limit
                            and (out / arm / "measurement_seal.json").exists(),
                            f"Worker {arm} failed/incomplete; stopping both, no retry",
                        )
                    elif duration >= limit:
                        raise TimeoutError(f"Worker {arm} exceeded registered wall limit")
                if len(codes) < 2:
                    time.sleep(0.25)
            good = sum(elapsed.values()) <= c["resource"]["total_gpu_seconds"]
    finally:
        for arm in ARMS:
            child = out / arm
            child.mkdir(exist_ok=True)
            proc = processes.get(arm)
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            if arm not in codes:
                codes[arm] = proc.returncode if proc is not None else None
                elapsed[arm] = time.monotonic() - started[arm] if arm in started else 0
            successful = (
                codes[arm] == 0
                and elapsed[arm] <= limit
                and (child / "measurement_seal.json").exists()
            )
            receipt = {
                "arm": arm,
                "exit_code": codes[arm],
                "launcher_succeeded": successful,
                "elapsed_seconds": elapsed[arm],
                "config_sha256": d.digest(path),
            }
            if (child / "provenance.json").exists():
                receipt["provenance_sha256"] = d.digest(child / "provenance.json")
            if (child / "measurement_seal.json").exists():
                receipt["measurement_seal_sha256"] = d.digest(child / "measurement_seal.json")
            d.write(child / "completion_receipt.json", receipt)
            if not successful:
                d.write(child / "failure.json", {"automatic_retry": False, "exit_code": codes[arm]})
            good = good and successful
        receipt = {
            "launcher_succeeded": good,
            "config_sha256": d.digest(path),
            "gpu_elapsed_seconds_total": sum(elapsed.values()),
            "child_receipts": {
                arm: d.digest(out / arm / "completion_receipt.json") for arm in ARMS
            },
            "provenance_sha256": d.digest(out / "provenance.json"),
        }
        if good:
            files = ["registration.json", "provenance.json"] + [
                f"{arm}/{name}"
                for arm in ARMS
                for name in ("measurement_seal.json", "completion_receipt.json")
            ]
            d.write(out / "measurement_seal.json", {n: d.digest(out / n) for n in files})
            receipt["measurement_seal_sha256"] = d.digest(out / "measurement_seal.json")
        else:
            d.write(out / "failure.json", {"automatic_retry": False, "codes": codes})
        d.write(out / "completion_receipt.json", receipt)
    d.require(good, "Parallel SFT failed; no automatic retry")


def verify_campaign(c, path, out):
    d.require(not (out / "failure.json").exists(), "Failed SFT run")
    receipt = d.read(out / "completion_receipt.json")
    pro = d.read(out / "provenance.json")
    d.require(
        receipt["launcher_succeeded"] is True
        and receipt["config_sha256"] == d.digest(path)
        and receipt["provenance_sha256"] == d.digest(out / "provenance.json")
        and receipt["measurement_seal_sha256"] == d.digest(out / "measurement_seal.json")
        and pro["source_tree_sha256"] == c["source_tree_sha256"]
        and pro["config_sha256"] == d.digest(path)
        and 0 <= receipt["gpu_elapsed_seconds_total"] <= c["resource"]["total_gpu_seconds"]
        and set(receipt["child_receipts"]) == set(ARMS)
        and all(
            d.digest(out / arm / "completion_receipt.json") == h
            for arm, h in receipt["child_receipts"].items()
        ),
        "Campaign receipt/provenance",
    )
    expected = {"registration.json", "provenance.json"} | {
        f"{arm}/{name}"
        for arm in ARMS
        for name in ("measurement_seal.json", "completion_receipt.json")
    }
    seal = d.read(out / "measurement_seal.json")
    d.require(
        set(seal) == expected and all(d.digest(out / n) == h for n, h in seal.items()),
        "Campaign joint seal",
    )


def verify_measurement(c, path, out, arms=ARMS):
    d.require(not (out / "failure.json").exists(), "Failed SFT run")
    d.require(
        d.read(out / "registration.json") == c
        and d.digest(out / "registration.json") == d.digest(path),
        "Registration mismatch",
    )
    receipt, pro = d.read(out / "completion_receipt.json"), d.read(out / "provenance.json")
    d.require(
        receipt["launcher_succeeded"] is True
        and receipt["exit_code"] == 0
        and receipt["config_sha256"] == d.digest(path)
        and receipt["provenance_sha256"] == d.digest(out / "provenance.json")
        and receipt["measurement_seal_sha256"] == d.digest(out / "measurement_seal.json")
        and type(receipt["elapsed_seconds"]) in (int, float)
        and math.isfinite(receipt["elapsed_seconds"])
        and 0 <= receipt["elapsed_seconds"] <= c["resource"]["seconds_per_arm"]
        and pro["source_tree_sha256"] == c["source_tree_sha256"]
        and pro["config_sha256"] == d.digest(path)
        and pro["arm"] == arms[0]
        and pro["gpu_uuid"] == c["resource"]["gpu_uuids"][arms[0]],
        "Completion provenance",
    )
    seal = d.read(out / "measurement_seal.json")
    d.require(
        set(seal) == set(sealed_files(arms))
        and all(d.digest(out / n) == h for n, h in seal.items()),
        "Joint measurement seal",
    )


def optimizer_groups(names):
    from scripts.agrimoe_mean_residual_protocol_v1 import EXTRA_NAME

    group = {"lr": 1e-5, "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8}
    return [
        {**group, "names": [n for n in names if n != EXTRA_NAME]},
        {**group, "names": [EXTRA_NAME], "lr": 1e-3},
    ]


def audit_training(out, train, plans, parent, roles, tokenizer, targets, runtime, arms=ARMS):
    import torch

    from scripts.agrimoe_mean_residual_protocol_v1 import EXTRA_NAME
    from scripts.agrimoe_plant_answer_pack_v1 import entity_record, visual_sha
    from scripts.audit_agrimoe_direct_residual_formal_v1 import check_reports
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint

    saved_initial = torch.load(out / "initial_bank.pt", map_location="cpu", weights_only=False)
    d.require(
        set(saved_initial["trainable_model"]) == set(parent)
        and all(torch.equal(v, saved_initial["trainable_model"][n]) for n, v in parent.items()),
        "Initial bank",
    )
    training_data = d.read(out / "private_training.json")
    d.require(training_data["plans"] == plans, "Train sampling order")
    names = roles["bridge"] + roles["lora"] + [EXTRA_NAME]
    expected_targets = []
    for s in train:
        record = entity_record(s)
        target, table_sha = None, None
        if record and record["entity"] in targets["spec"]["classes"][record["source"]]:
            source = record["source"]
            target = targets["spec"]["classes"][source].index(record["entity"])
            table_sha = fingerprint({"table": targets["tables"][source]})
        expected_targets.append(
            {
                "sample_id": s.stage2.sample_id,
                "answer_token_ids": tokenizer.encode(
                    s.answer, add_special_tokens=False, truncation=True, max_length=256
                )
                + [tokenizer.eos_token_id],
                "visual_sha256": visual_sha(s),
                "semantic_target": target,
                "table_sha256": table_sha,
            }
        )
    for arm in arms:
        checkpoint = torch.load(out / f"{arm}.pt", map_location="cpu", weights_only=False)
        values = checkpoint["trainable_model"]
        d.require(
            set(values) == set(parent)
            and all(
                v.shape == parent[n].shape
                and v.dtype == parent[n].dtype
                and bool(torch.isfinite(v).all())
                for n, v in values.items()
            ),
            "Final topology/finite",
        )
        d.require(
            all(torch.equal(v, parent[n]) for n, v in values.items() if n not in names),
            "Frozen bank changed",
        )
        meta = runtime["arms"][arm]
        d.require(
            meta["active_names"] == names
            and meta["frozen_before"] == meta["frozen_after"]
            and meta["controls_before"] == meta["controls_after"]
            and meta["active_before"] == fingerprint({n: parent[n] for n in names})
            and meta["active_after"] == fingerprint({n: values[n] for n in names})
            and meta["active_before"] != meta["active_after"]
            and any(not torch.equal(values[n], parent[n]) for n in roles["lora"]),
            "Arm integrity",
        )
        reports = training_data["reports"][arm]
        check_reports(
            reports, names, checkpoint["optimizer_states"], [32] * 256, optimizer_groups(names)
        )
        receipts = training_data["receipts"][arm]
        order = [i for batch in plans[arm] for i in batch]
        losses = [v for report in reports for v in report["micro_losses"]]
        d.require(len(receipts) == len(losses) == len(order) == 8192, "Training count")
        for position, (row, index, loss) in enumerate(zip(receipts, order, losses)):
            d.require(
                row["position"] == position
                and all(row[k] == v for k, v in expected_targets[index].items()),
                "Train-only causal/semantic/visual target",
            )
            d.require(
                all(
                    type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] >= 0
                    for k in ("ce", "auxiliary", "total")
                )
                and math.isclose(
                    row["total"], row["ce"] + 0.1 * row["auxiliary"], abs_tol=3e-6, rel_tol=3e-6
                )
                and row["total"] == loss,
                "Loss components",
            )


def checks(metrics):
    """Fixed descriptive pilot checks; never automatically promotes a model."""
    candidate = metrics["weighted"]

    def against(other):
        base = metrics[other]
        return {
            "plant_primary_gain_ge_02": candidate["primary"]["dataset"]["plantexpertvqa"]
            - base["primary"]["dataset"]["plantexpertvqa"]
            >= 0.02,
            "overall_primary_not_lower": candidate["primary"]["macro_dataset_task"]
            >= base["primary"]["macro_dataset_task"],
            "plant_short_not_lower": candidate["primary"]["answer_mode"]["short"]
            >= base["primary"]["answer_mode"]["short"],
            "cddm_no_task_drop_over_02": all(
                candidate["primary"]["dataset_task"][key] - value >= -0.02
                for key, value in base["primary"]["dataset_task"].items()
                if key.startswith("cddm::")
            ),
        }

    return {other: against(other) for other in ("baseline", "uniform")}


def audit(c, path, assets):
    import torch
    from transformers import AutoTokenizer

    from scripts.aggregate_agrimoe_direct_residual_formal_v1 import compact_metrics
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
    from scripts.evaluate_uft_r2s_w24_development_answer_modes import grouped_metrics

    d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU audit required")
    out = validate(c, True)
    verify_campaign(c, path, out)
    for arm in ARMS:
        verify_measurement(c, path, out / arm, arms=(arm,))
    d.require(not (out / "audit_summary.json").exists(), "No audit overwrite")
    _, _, original, train, dev, refs, plans, expected = inputs(c, assets)
    parent = torch.load(d.checked(assets, c["checkpoint"]), map_location="cpu", weights_only=False)[
        "trainable_model"
    ]
    parent_config = d.read(d.checked(assets, original["parent_registration"]))
    paths = {name: d.checked(assets, value) for name, value in parent_config["bindings"].items()}
    roles = d.read(paths["optimizer_audit"])["trainable_names"]
    source = d.read(paths["source_config"])
    tokenizer = AutoTokenizer.from_pretrained(source["qwen"]["path"], local_files_only=True)
    targets = torch.load(
        d.checked(assets, c["semantic_targets"]), map_location="cpu", weights_only=False
    )
    expected_inputs = [
        {
            "visual_sha256": visual_sha(s),
            "prompt_sha256": d.prompt_hash(sanitize_sample(s).question),
        }
        for s in dev
    ]
    all_raw, initial, budgets = {}, [], []
    for arm in ARMS:
        child = out / arm
        budget = trace_budget(d.read(child / "request_trace.json"), plans, arms=(arm,))
        runtime = d.read(child / "runtime.json")
        d.require(
            all(runtime[k] == value for k, value in budget.items())
            and runtime["optimizer_updates"] == 256
            and set(runtime["arms"]) == {arm}
            and 0 <= runtime["peak_reserved_bytes"] <= c["resource"]["allocator_cap_bytes"],
            "Runtime budget",
        )
        initial.append(runtime["arms"][arm]["initial_full"])
        audit_training(child, train, plans, parent, roles, tokenizer, targets, runtime, arms=(arm,))
        d.require(d.read(child / "private_references.json") == refs, "Development references")
        raw = d.read(child / "private_predictions.json")
        d.require(
            set(raw) == {"baseline", arm} and raw["baseline"] == expected,
            "Historical min1 replay on each GPU",
        )
        evidence = d.read(child / "generation_inputs.json")
        d.require(
            set(evidence) == set(raw) and all(v == expected_inputs for v in evidence.values()),
            "Generation input identity",
        )
        if arm == "uniform":
            all_raw["baseline"] = raw["baseline"]
        all_raw[arm] = raw[arm]
        budgets.append(budget)
    d.require(initial[0] == initial[1], "Common cross-GPU full initialization")
    metrics = {}
    for arm, predictions in all_raw.items():
        d.require(
            len(predictions) == len(refs)
            and all(
                p["sample_id"] == ref["sample_id"] and isinstance(p["prediction"], str)
                for p, ref in zip(predictions, refs)
            ),
            "Generation row identity",
        )
        metrics[arm] = compact_metrics(
            grouped_metrics(
                [{**ref, "prediction": p["prediction"]} for ref, p in zip(refs, predictions)]
            )
        )
    total = {key: sum(b[key] for b in budgets) for key in budgets[0]}
    d.require(
        all(total[key] == c["budget"][key] for key in total if key != "generation_lm_forwards")
        and total["generation_lm_forwards"] <= c["budget"]["generation_lm_forwards_max"],
        "Whole parallel budget",
    )
    result = {
        "status": "CPU_AUDIT_PASS",
        "experiment_id": TRIAL,
        "metrics": metrics,
        "budget": {**total, "optimizer_updates": 512},
        "checks": checks(metrics),
        "measurement_seal_sha256": d.digest(out / "measurement_seal.json"),
        "config_sha256": d.digest(path),
        "claim_sota": False,
        "promote": False,
        "independent_confirmation": False,
        "automatic_next_stage": False,
        "limitation": (
            "Consumed Development, one seed; CPU receipts/banks audit, "
            "not independent full GPU replay"
        ),
    }
    d.write(out / "audit_summary.json", result)
    print("CPU_AUDIT_PASS; no automatic promotion/training")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode", choices=["validate", "preflight", "run", "worker", "audit"], required=True
    )
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--config-sha256")
    p.add_argument(
        "--asset-root", type=Path, default=Path("/home/remote/lichen/code/AgriMoE/AgriMoE")
    )
    p.add_argument("--authorize-gpu-uuid", action="append")
    p.add_argument("--arm", choices=ARMS)
    args = p.parse_args()
    path, assets = args.config.resolve(), args.asset_root.resolve()
    c = d.read(path)
    validate(c)
    if args.mode == "validate":
        print("METADATA_VALID; no model or assets opened")
        return
    d.require(args.config_sha256 == d.digest(path), "Explicit config SHA")
    if args.mode == "preflight":
        data = inputs(c, assets)
        counts = {
            arm: dict(
                Counter(
                    f"{sample_key(data[3][i])[0]}::{sample_key(data[3][i])[1]}"
                    for batch in plan
                    for i in batch
                )
            )
            for arm, plan in data[6].items()
        }
        print(
            {
                "CPU_PREFLIGHT_PASS": True,
                "train": len(data[3]),
                "development": len(data[4]),
                "exposures": counts,
            }
        )
    elif args.mode == "run":
        launch(c, path, assets, args.authorize_gpu_uuid)
    elif args.mode == "worker":
        worker(c, path, assets, args.arm)
    else:
        audit(c, path, assets)


if __name__ == "__main__":
    main()
