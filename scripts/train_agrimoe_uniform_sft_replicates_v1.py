"""Two fixed-seed uniform SFT continuations with sealed pre-update baselines."""

from __future__ import annotations

import argparse
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from scripts import compare_agrimoe_short_decode_v1 as d
from scripts import train_agrimoe_direct_residual_formal_v1 as training
from scripts import train_agrimoe_task_weighted_sft_v1 as prior

ROOT = Path(__file__).resolve().parents[1]
TRIAL = "agrimoe_uniform_sft_replication_20261102_v1"
SERIAL_TRIAL = "agrimoe_uniform_sft_replication_20261102_v2"
SEEDS = (20261052, 20261054)
BUDGET = dict(prior.BUDGET)
SCOPE = {
    "train": 23999,
    "development": 2283,
    "test_access": False,
    "native_access": False,
    "independent_confirmation": False,
    "automatic_next_stage": False,
}
SEALED = prior.sealed_files(("uniform",)) + ("baseline_predictions.json", "baseline_seal.json")


def validate(c, ready=False):
    d.require(
        c["schema"] == "agrimoe.uniform_sft_replication.v1"
        and c["experiment_id"] in (TRIAL, SERIAL_TRIAL),
        "Replication identity",
    )
    d.require(
        c["training"] == prior.TRAINING and c["budget"] == BUDGET, "Fixed uniform training/budget"
    )
    d.require(
        c["scope"] == SCOPE and c["sampling"] == "seeded_shuffle_train_without_replacement",
        "Train/Development uniform-only boundary",
    )
    d.require(
        c["generation"]
        == {"max_new_tokens": 96, "min_new_tokens": 1, "do_sample": False, "batch_size": 1},
        "Fixed min1 generation",
    )
    d.require(tuple(r["seed"] for r in c["runs"]) == SEEDS, "Exactly two fixed seeds")
    d.require(
        all((r["historical_min1"] is None) == (r["seed"] == 20261052) for r in c["runs"]),
        "Historical baseline policy",
    )
    d.require(c["output_dir"] == "outputs/" + c["experiment_id"], "Fresh replication output")
    out = ROOT / c["output_dir"]
    d.require(out.resolve() == out, "Output escape")
    if ready:
        from scripts.agrimoe_prefix_probe_protocol_v1 import gpu_uuid

        r = c["resource"]
        d.require(
            c["execution_enabled"] is True
            and c["approved_by_user"] is True
            and bool(c["authorization_reference"]),
            "GPU execution not authorized",
        )
        d.require(
            d.sha(c["source_tree_sha256"])
            and set(r["gpu_uuids"]) == {str(seed) for seed in SEEDS}
            and all(gpu_uuid(u) for u in r["gpu_uuids"].values())
            and len(set(r["gpu_uuids"].values()))
            == (1 if c["experiment_id"] == SERIAL_TRIAL else 2)
            and r["allocator_cap_bytes"] == 20 * 1024**3
            and r["minimum_free_bytes"] == 24000 * 1024**2
            and r["seconds_per_seed"] == 43200
            and r["total_gpu_seconds"] == 86400
            and r["max_concurrent_jobs"] == (1 if c["experiment_id"] == SERIAL_TRIAL else 2)
            and r["require_no_compute_apps"] is True,
            "Explicit resource budget",
        )
    return out


def inputs(c, assets, seed):
    d.require(seed in SEEDS, "Unregistered seed")
    record = next(r for r in c["runs"] if r["seed"] == seed)
    source = {
        "formal_registration": record["formal_registration"],
        "runs": [record],
        "scorer": c["scorer"],
    }
    dev, refs = d.preflight(source, assets)
    original, original_out = d.verify_run_assets(source, record, assets)
    with d.original_asset_paths(assets):
        cache = training._load_cache(original)
    train = list(cache["train"])
    d.require(
        [s.stage2.sample_id for s in dev] == [s.stage2.sample_id for s in cache["calibration"]],
        "Development identity",
    )
    d.require(
        d.checked(assets, record["semantic_targets"])
        == original_out / "private_semantic_targets.pt",
        "Original Train-only semantic targets",
    )
    expected = None
    if record["historical_min1"] is not None:
        entry = record["historical_min1"]
        path = d.checked(ROOT, entry["registration"])
        decode_source = d.read(path)
        decode = Path(entry["output_dir"])
        d.verify_measurement(decode_source, path, decode)
        audit = d.read(d.checked(ROOT, entry["audit"]))
        d.require(
            audit["status"] == "CPU_AUDIT_PASS"
            and audit["measurement_seal_sha256"] == d.digest(decode / "measurement_seal.json"),
            "Historical min1 audit",
        )
        d.require(d.read(decode / "private_references.json") == refs, "Historical Dev references")
        d.require(
            next(r for r in decode_source["runs"] if r["seed"] == seed)["checkpoint"]
            == record["checkpoint"],
            "Historical checkpoint identity",
        )
        expected = d.read(decode / "private_predictions.json")[f"seed{seed}_min1"]
    plans = {"uniform": prior.schedule(train, "uniform", seed)}
    return source, record, original, train, dev, refs, plans, expected


def freeze_baseline(out, rows, expected, initial_full, checkpoint):
    if expected is not None:
        d.require(rows == expected, "Historical min1 replay differs; no training")
    d.write(out / "baseline_predictions.json", rows)
    d.write(
        out / "baseline_seal.json",
        {
            "sealed_before_training": True,
            "predictions_sha256": d.digest(out / "baseline_predictions.json"),
            "initial_full": initial_full,
            "checkpoint_sha256": checkpoint["sha256"],
        },
    )


def worker(c, path, assets, seed, *, validated_output_root=None):
    import torch

    from scripts.agrimoe_arm_integrity_v1 import assert_arm_integrity, capture_arm_integrity
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint, tree_digest
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.train_agrimoe_mean_residual_v1 import Requests

    d.require(seed in SEEDS, "Explicit assigned seed required")
    assigned_arm = "uniform"
    out = (
        validate(c, True) if validated_output_root is None else validated_output_root
    ) / f"seed{seed}"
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
        and normalized_uuid(props.uuid) == c["resource"]["gpu_uuids"][str(seed)],
        "Actual GPU",
    )
    torch.cuda.set_per_process_memory_fraction(
        c["resource"]["allocator_cap_bytes"] / props.total_memory
    )
    torch.cuda.reset_peak_memory_stats()
    source, record, original, train, dev, refs, plans, expected = inputs(c, assets, seed)
    model, collator, crop, blind = d.load_model(source, record, assets)
    parent = torch.load(
        d.checked(assets, record["checkpoint"]), map_location="cpu", weights_only=False
    )["trainable_model"]
    parent_config = d.read(d.checked(assets, original["parent_registration"]))
    from scripts import agrimoe_direct_residual_protocol_v4 as old

    with d.original_asset_paths(assets):
        roles = d.read(old.shared.legacy.checked(parent_config["bindings"]["optimizer_audit"]))[
            "trainable_names"
        ]
    targets = torch.load(
        d.checked(assets, record["semantic_targets"]), map_location="cpu", weights_only=False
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
            seed_everything(seed)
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
        freeze_baseline(out, raw["baseline"], expected, initial_full, record["checkpoint"])
        for arm in (assigned_arm,):
            for p in model.parameters():
                p.grad = None
            d.restore_bank(model, parent)
            d.require(fingerprint(model.state_dict()) == initial_full, "Common full initialization")
            # Uniform continuation updates the existing residual as in PR #29.
            names = training._active_names(model, roles, "candidate", parent)
            integrity = capture_arm_integrity(model, names)
            seed_everything(seed)
            reports[arm], receipts[arm], states = training.train_arm(
                model,
                names,
                train,
                collator,
                observed,
                arm,
                seed,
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
        budget = prior.trace_budget(observed.records, plans, arms=(assigned_arm,))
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
    d.write(out / "measurement_seal.json", {n: d.digest(out / n) for n in SEALED})


def launch(c, path, assets, uuids):
    import fcntl
    from contextlib import ExitStack

    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    out = validate(c, True)
    d.require(
        uuids is not None
        and len(uuids) == len(set(c["resource"]["gpu_uuids"].values()))
        and set(uuids) == set(c["resource"]["gpu_uuids"].values()),
        "Explicit registered GPU UUIDs",
    )
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    d.require(tree_digest() == c["source_tree_sha256"], "Unfrozen source")
    controller = assets.parent / "autoresearch"
    plan_path = (assets / c["controller_plan"]).resolve()
    d.require(plan_path.parent == controller / "plans", "Controller plan escape")
    plan = d.read(plan_path)
    d.require(
        plan["execution_enabled"] is True
        and plan["approved_by_user"] is True
        and plan["runtime_registration_sha256"] == d.digest(path)
        and plan["source_tree_sha256"] == c["source_tree_sha256"]
        and plan["resource"] == c["resource"]
        and plan["budget"] == c["budget"]
        and plan["scope"] == c["scope"],
        "Controller authorization",
    )
    _clean_git(controller, ["plans/" + plan_path.name])
    for uuid in set(c["resource"]["gpu_uuids"].values()):
        check_gpu_resource(
            {
                "gpu_uuid": uuid,
                "min_free_bytes": c["resource"]["minimum_free_bytes"],
                "require_no_compute_apps": True,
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
            ["git", "rev-parse", "HEAD"], cwd=controller, text=True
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
    limit = c["resource"]["seconds_per_seed"]
    try:
        with ExitStack() as stack:
            pending = list(SEEDS)
            while len(codes) < len(SEEDS):
                while (
                    pending and len(processes) - len(codes) < c["resource"]["max_concurrent_jobs"]
                ):
                    seed = pending.pop(0)
                    check_gpu_resource(
                        {
                            "gpu_uuid": c["resource"]["gpu_uuids"][str(seed)],
                            "min_free_bytes": c["resource"]["minimum_free_bytes"],
                            "require_no_compute_apps": True,
                        }
                    )
                    child = out / f"seed{seed}"
                    child.mkdir()
                    (child / "registration.json").write_bytes(path.read_bytes())
                    uuid = c["resource"]["gpu_uuids"][str(seed)]
                    d.write(
                        child / "provenance.json", {**provenance, "seed": seed, "gpu_uuid": uuid}
                    )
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
                        "scripts.train_agrimoe_uniform_sft_replicates_v1",
                        "--mode",
                        "worker",
                        "--config",
                        str(path),
                        "--config-sha256",
                        d.digest(path),
                        "--asset-root",
                        str(assets),
                        "--seed",
                        str(seed),
                    ]
                    started[seed] = time.monotonic()
                    processes[seed] = subprocess.Popen(
                        cmd,
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        pass_fds=(lease.fileno(),),
                        start_new_session=True,
                    )
                for seed, proc in processes.items():
                    if seed in codes:
                        continue
                    code = proc.poll()
                    duration = time.monotonic() - started[seed]
                    if code is not None:
                        codes[seed], elapsed[seed] = code, duration
                        d.require(
                            code == 0
                            and duration <= limit
                            and (out / f"seed{seed}" / "measurement_seal.json").exists(),
                            f"Worker {seed} failed/incomplete; stopping peers, no retry",
                        )
                    elif duration >= limit:
                        raise TimeoutError(f"Worker {seed} exceeded registered wall limit")
                if len(codes) < len(SEEDS):
                    time.sleep(0.25)
            good = sum(elapsed.values()) <= c["resource"]["total_gpu_seconds"]
    finally:
        for seed in SEEDS:
            child = out / f"seed{seed}"
            child.mkdir(exist_ok=True)
            proc = processes.get(seed)
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            if seed not in codes:
                codes[seed] = proc.returncode if proc is not None else None
                elapsed[seed] = time.monotonic() - started[seed] if seed in started else 0
            success = (
                codes[seed] == 0
                and elapsed[seed] <= limit
                and (child / "measurement_seal.json").exists()
            )
            receipt = {
                "seed": seed,
                "exit_code": codes[seed],
                "launcher_succeeded": success,
                "elapsed_seconds": elapsed[seed],
                "config_sha256": d.digest(path),
            }
            for name in ("provenance", "measurement_seal"):
                if (child / f"{name}.json").exists():
                    receipt[f"{name}_sha256"] = d.digest(child / f"{name}.json")
            d.write(child / "completion_receipt.json", receipt)
            if not success:
                d.write(
                    child / "failure.json", {"automatic_retry": False, "exit_code": codes[seed]}
                )
            good = good and success
        receipt = {
            "launcher_succeeded": good,
            "config_sha256": d.digest(path),
            "gpu_elapsed_seconds_total": sum(elapsed.values()),
            "provenance_sha256": d.digest(out / "provenance.json"),
            "child_receipts": {
                str(seed): d.digest(out / f"seed{seed}" / "completion_receipt.json")
                for seed in SEEDS
            },
        }
        if good:
            names = ["registration.json", "provenance.json"] + [
                f"seed{seed}/{name}.json"
                for seed in SEEDS
                for name in ("measurement_seal", "completion_receipt")
            ]
            d.write(out / "measurement_seal.json", {n: d.digest(out / n) for n in names})
            receipt["measurement_seal_sha256"] = d.digest(out / "measurement_seal.json")
        else:
            d.write(out / "failure.json", {"automatic_retry": False, "codes": codes})
        d.write(out / "completion_receipt.json", receipt)
    d.require(good, "Replication failed; no automatic retry")


def verify_campaign(c, path, out):
    d.require(not (out / "failure.json").exists(), "Failed replication")
    d.require(d.read(out / "registration.json") == c, "Registration mismatch")
    receipt, pro = d.read(out / "completion_receipt.json"), d.read(out / "provenance.json")
    d.require(
        receipt["launcher_succeeded"] is True
        and receipt["config_sha256"] == d.digest(path)
        and receipt["provenance_sha256"] == d.digest(out / "provenance.json")
        and receipt["measurement_seal_sha256"] == d.digest(out / "measurement_seal.json")
        and pro["source_tree_sha256"] == c["source_tree_sha256"]
        and pro["config_sha256"] == d.digest(path)
        and math.isfinite(receipt["gpu_elapsed_seconds_total"])
        and 0 <= receipt["gpu_elapsed_seconds_total"] <= c["resource"]["total_gpu_seconds"]
        and set(receipt["child_receipts"]) == {str(seed) for seed in SEEDS}
        and all(
            d.digest(out / f"seed{seed}" / "completion_receipt.json") == h
            for seed, h in receipt["child_receipts"].items()
        ),
        "Campaign receipt/provenance",
    )
    expected = {"registration.json", "provenance.json"} | {
        f"seed{seed}/{name}.json"
        for seed in SEEDS
        for name in ("measurement_seal", "completion_receipt")
    }
    seal = d.read(out / "measurement_seal.json")
    d.require(
        set(seal) == expected and all(d.digest(out / n) == h for n, h in seal.items()),
        "Campaign joint seal",
    )
    for seed in SEEDS:
        child = out / f"seed{seed}"
        d.require(not (child / "failure.json").exists(), "Failed worker")
        r, p = d.read(child / "completion_receipt.json"), d.read(child / "provenance.json")
        d.require(
            d.read(child / "registration.json") == c
            and p == {**pro, "seed": seed, "gpu_uuid": c["resource"]["gpu_uuids"][str(seed)]}
            and r["seed"] == seed
            and r["exit_code"] == 0
            and r["launcher_succeeded"] is True
            and r["config_sha256"] == d.digest(path)
            and r["provenance_sha256"] == d.digest(child / "provenance.json")
            and r["measurement_seal_sha256"] == d.digest(child / "measurement_seal.json")
            and math.isfinite(r["elapsed_seconds"])
            and 0 <= r["elapsed_seconds"] <= c["resource"]["seconds_per_seed"],
            "Worker completion provenance",
        )
        seal = d.read(child / "measurement_seal.json")
        d.require(
            set(seal) == set(SEALED) and all(d.digest(child / n) == h for n, h in seal.items()),
            "Worker seal",
        )
    d.require(
        math.isclose(
            receipt["gpu_elapsed_seconds_total"],
            sum(
                d.read(out / f"seed{seed}" / "completion_receipt.json")["elapsed_seconds"]
                for seed in SEEDS
            ),
        ),
        "Elapsed accounting",
    )


def checks(metrics):
    base, new = (metrics[k]["primary"] for k in ("baseline", "uniform"))
    return {
        "overall_gain_positive": new["macro_dataset_task"] > base["macro_dataset_task"],
        "plant_gain_ge_02": new["dataset"]["plantexpertvqa"] - base["dataset"]["plantexpertvqa"]
        >= 0.02,
        "plant_short_not_lower": new["answer_mode"]["short"] >= base["answer_mode"]["short"],
        "cddm_no_task_drop_over_02": all(
            new["dataset_task"][k] - v >= -0.02
            for k, v in base["dataset_task"].items()
            if k.startswith("cddm::")
        ),
    }


def summarize(all_metrics):
    """Unweighted seed mean and sample standard deviation; retain every seed."""
    paths = (
        [("macro_dataset_task",), ("micro",)]
        + [("dataset", source) for source in ("cddm", "plantexpertvqa")]
        + [("answer_mode", "short")]
        + [
            ("dataset_task", f"{source}::{task}")
            for source in ("cddm", "plantexpertvqa")
            for task in range(6)
        ]
    )
    result = {}
    for keys in paths:
        values = {label: [] for label in ("baseline", "uniform", "delta")}
        for metrics in all_metrics.values():
            pair = {}
            for label in ("baseline", "uniform"):
                v = metrics[label]["primary"]
                for key in keys:
                    v = v[key]
                pair[label] = v
                values[label].append(v)
            values["delta"].append(pair["uniform"] - pair["baseline"])
        result["/".join(keys)] = {
            label: {"mean": statistics.mean(v), "sample_std": statistics.stdev(v)}
            for label, v in values.items()
        }
    return result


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
    d.require(not (out / "audit_summary.json").exists(), "No audit overwrite")
    metrics, budgets = {}, []
    for seed in SEEDS:
        _, record, original, train, dev, refs, plans, expected = inputs(c, assets, seed)
        child = out / f"seed{seed}"
        parent = torch.load(
            d.checked(assets, record["checkpoint"]), map_location="cpu", weights_only=False
        )["trainable_model"]
        parent_config = d.read(d.checked(assets, original["parent_registration"]))
        paths = {n: d.checked(assets, s) for n, s in parent_config["bindings"].items()}
        roles = d.read(paths["optimizer_audit"])["trainable_names"]
        source = d.read(paths["source_config"])
        tokenizer = AutoTokenizer.from_pretrained(source["qwen"]["path"], local_files_only=True)
        targets = torch.load(
            d.checked(assets, record["semantic_targets"]), map_location="cpu", weights_only=False
        )
        budget = prior.trace_budget(d.read(child / "request_trace.json"), plans, arms=("uniform",))
        runtime = d.read(child / "runtime.json")
        d.require(
            all(runtime[k] == v for k, v in budget.items())
            and runtime["optimizer_updates"] == 256
            and set(runtime["arms"]) == {"uniform"}
            and 0 <= runtime["peak_reserved_bytes"] <= c["resource"]["allocator_cap_bytes"],
            "Worker runtime budget",
        )
        prior.audit_training(
            child, train, plans, parent, roles, tokenizer, targets, runtime, arms=("uniform",)
        )
        d.require(d.read(child / "private_references.json") == refs, "Development references")
        raw = d.read(child / "private_predictions.json")
        d.require(set(raw) == {"baseline", "uniform"}, "Uniform-only predictions")
        if expected is not None:
            d.require(raw["baseline"] == expected, "Historical min1 replay")
        baseline_seal = d.read(child / "baseline_seal.json")
        d.require(
            baseline_seal
            == {
                "sealed_before_training": True,
                "predictions_sha256": d.digest(child / "baseline_predictions.json"),
                "initial_full": runtime["arms"]["uniform"]["initial_full"],
                "checkpoint_sha256": record["checkpoint"]["sha256"],
            }
            and d.read(child / "baseline_predictions.json") == raw["baseline"],
            "Pre-update frozen baseline",
        )
        evidence = d.read(child / "generation_inputs.json")
        expected_inputs = [
            {
                "visual_sha256": visual_sha(s),
                "prompt_sha256": d.prompt_hash(sanitize_sample(s).question),
            }
            for s in dev
        ]
        d.require(
            set(evidence) == set(raw) and all(v == expected_inputs for v in evidence.values()),
            "Generation input identity",
        )
        values = {}
        for label, predictions in raw.items():
            d.require(
                len(predictions) == len(refs)
                and all(
                    p["sample_id"] == r["sample_id"] and isinstance(p["prediction"], str)
                    for p, r in zip(predictions, refs)
                ),
                "Generation row identity",
            )
            values[label] = compact_metrics(
                grouped_metrics(
                    [{**r, "prediction": p["prediction"]} for r, p in zip(refs, predictions)]
                )
            )
        metrics[str(seed)] = values
        budgets.append(budget)
    total = {k: sum(b[k] for b in budgets) for k in budgets[0]}
    d.require(
        all(total[k] == c["budget"][k] for k in total if k != "generation_lm_forwards")
        and total["generation_lm_forwards"] <= c["budget"]["generation_lm_forwards_max"],
        "Whole replication budget",
    )
    previous = c["prior_seed20261053"]
    prev_path = d.checked(ROOT, previous["registration"])
    prev_config = d.read(prev_path)
    prev_out = Path(previous["output_dir"])
    prior.verify_campaign(prev_config, prev_path, prev_out)
    for arm in prior.ARMS:
        prior.verify_measurement(prev_config, prev_path, prev_out / arm, arms=(arm,))
    prev_audit = d.read(d.checked(ROOT, previous["audit"]))
    d.require(
        prev_audit["status"] == "CPU_AUDIT_PASS"
        and prev_audit["measurement_seal_sha256"] == d.digest(prev_out / "measurement_seal.json"),
        "Prior single-seed audit",
    )
    metrics["20261053"] = {k: prev_audit["metrics"][k] for k in ("baseline", "uniform")}
    result = {
        "status": "CPU_AUDIT_PASS",
        "experiment_id": c["experiment_id"],
        "metrics": metrics,
        "three_seed_summary": summarize(metrics),
        "checks": {seed: checks(v) for seed, v in metrics.items()},
        "budget": {**total, "optimizer_updates": 512},
        "config_sha256": d.digest(path),
        "measurement_seal_sha256": d.digest(out / "measurement_seal.json"),
        "promote": False,
        "claim_sota": False,
        "automatic_next_stage": False,
        "independent_confirmation": False,
        "limitation": (
            "Consumed Development; seed53 selected the recipe. Two prospective replicates; "
            "CPU receipt/bank audit, not independent full GPU replay."
        ),
    }
    result["replication_checks_pass"] = all(all(v.values()) for v in result["checks"].values())
    d.write(out / "audit_summary.json", result)
    print("CPU_AUDIT_PASS; three seeds reported, no automatic promotion or Test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("validate", "preflight", "run", "worker", "audit"), required=True
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256")
    parser.add_argument(
        "--asset-root", type=Path, default=Path("/home/remote/lichen/code/AgriMoE/AgriMoE")
    )
    parser.add_argument("--authorize-gpu-uuid", action="append")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    path, assets = args.config.resolve(), args.asset_root.resolve()
    c = d.read(path)
    validate(c)
    if args.mode == "validate":
        print("METADATA_VALID; no models or assets opened")
        return
    d.require(args.config_sha256 == d.digest(path), "Explicit config SHA")
    if args.mode == "preflight":
        for seed in SEEDS:
            data = inputs(c, assets, seed)
            counts = Counter(
                prior.sample_key(data[3][i]) for batch in data[6]["uniform"] for i in batch
            )
            print(
                {
                    "CPU_PREFLIGHT_PASS": True,
                    "seed": seed,
                    "train": len(data[3]),
                    "development": len(data[4]),
                    "exposures": dict(counts),
                    "historical_min1_replay": data[7] is not None,
                }
            )
    elif args.mode == "run":
        launch(c, path, assets, args.authorize_gpu_uuid)
    elif args.mode == "worker":
        worker(c, path, assets, args.seed)
    else:
        audit(c, path, assets)


if __name__ == "__main__":
    main()
