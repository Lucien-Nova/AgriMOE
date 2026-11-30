"""Two shared-GPU workers, a strict baseline barrier and post-exit CPU evidence audit."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from agrimoe.data.stage4_cache import atomic_write_json
from scripts import agrimoe_lora_scale_data_v1 as data
from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts import train_agrimoe_content_replay_sft_v3 as strict
from scripts import train_agrimoe_lora_scale_v1 as worker
from scripts import train_agrimoe_task_weighted_sft_v1 as prior
from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest

ROOT = worker.ROOT
BASELINE_FILES = (
    "setup.json",
    "baseline_predictions.json",
    "baseline_inputs.json",
    "baseline_runtime.json",
)


def baseline_barrier(root, c, config_sha, expected_inputs):
    values = {}
    for arm in data.ARMS:
        out = root / arm
        worker.verify_seal(out, "baseline_seal.json", BASELINE_FILES)
        values[arm] = {n: d.read(out / n) for n in BASELINE_FILES}
        runtime = values[arm]["baseline_runtime.json"]
        d.require(
            runtime["before_model"]
            == runtime["after_model"]
            == values[arm]["setup.json"]["initial_full"]
            and runtime["before_controls"] == runtime["after_controls"],
            "Baseline model/runtime changed",
        )
        for key in ("before_execution", "after_execution"):
            strict.require_strict_snapshot(runtime[key])
        d.require(
            values[arm]["baseline_inputs.json"] == expected_inputs,
            "Original Development inference inputs",
        )
    protocol = worker.continuation_protocol(c)
    if protocol is not None:
        for value in values.values():
            protocol.verify_parent_baseline(c, value)
    first, second = (values[a] for a in data.ARMS)
    d.require(
        first["setup.json"]["initial_full"] == second["setup.json"]["initial_full"]
        and first["baseline_predictions.json"] == second["baseline_predictions.json"]
        and first["baseline_inputs.json"] == second["baseline_inputs.json"],
        "Across-GPU same-policy baseline mismatch; no training",
    )
    result = {
        "config_sha256": config_sha,
        "baseline_seals": {a: d.digest(root / a / "baseline_seal.json") for a in data.ARMS},
    }
    return result


def preflight(c, path):
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    worker.validate(c, True)
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    d.require(tree_digest() == c["source_tree_sha256"], "Committed source hash")
    plan_path = Path(c["controller_plan"])
    plan = d.read(plan_path)
    d.require(
        plan["execution_enabled"] is True
        and plan["approved_by_user"] is True
        and plan["runtime_registration_sha256"] == d.digest(path)
        and plan["source_tree_sha256"] == c["source_tree_sha256"]
        and plan["resource"] == c["resource"]
        and plan["budget"] == c["budget"],
        "Frozen controller approval/registration",
    )
    _clean_git(plan_path.parents[1], ["plans/" + plan_path.name])
    ready, directory, records, plans = data.prepared(c)
    for name, digest in d.read(directory / "chunk_hashes.json").items():
        d.require(d.digest(name) == digest, "Prepared visual chunk changed")
    data.base_inputs(c)
    for arm, uuid in worker.registered_gpus(c).items():
        check_gpu_resource(
            {
                "gpu_uuid": uuid,
                "min_free_bytes": c["resource"]["minimum_free_bytes"],
                "require_no_compute_apps": c["resource"]["require_no_compute_apps"],
            }
        )
    return {
        "config_sha256": d.digest(path),
        "source_tree_sha256": tree_digest(),
        "controller_plan_sha256": d.digest(plan_path),
        "project_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "controller_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=plan_path.parents[1], text=True
        ).strip(),
    }, directory


def worker_command(path, config_sha, arm):
    return [
        sys.executable,
        "-u",
        "-m",
        "scripts.train_agrimoe_lora_scale_v1",
        "--config",
        str(path),
        "--config-sha256",
        config_sha,
        "--arm",
        arm,
    ]


def run(c, path):
    d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU controller required")
    root = worker.validate(c, True)
    gpus = worker.registered_gpus(c)
    d.require(not root.exists(), "Fresh output only; no automatic retries")
    provenance, directory = preflight(c, path)
    root.mkdir(parents=True)
    (root / "registration.json").write_bytes(path.read_bytes())
    evidence.durable_json(root / "provenance.json", provenance)
    procs, logs, started, finished = {}, {}, {}, {}
    error = None
    total_start = time.monotonic()
    serial = c.get("execution", {}).get("mode") == "serial_arms"
    pending = list(data.ARMS) if serial else []
    with strict.termination_guard(), (root / "launcher.lock").open("x") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:

            def start_arm(arm):
                if serial:
                    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

                    check_gpu_resource(
                        {
                            "gpu_uuid": gpus[arm],
                            "min_free_bytes": c["resource"]["minimum_free_bytes"],
                            "require_no_compute_apps": True,
                        }
                    )
                out = root / arm
                out.mkdir()
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if k
                    not in {
                        "GITHUB_TOKEN",
                        "GH_TOKEN",
                        "OPENAI_API_KEY",
                        "HF_TOKEN",
                        "HUGGING_FACE_HUB_TOKEN",
                    }
                }
                env.update(
                    CUDA_VISIBLE_DEVICES=gpus[arm],
                    CUBLAS_WORKSPACE_CONFIG=":4096:8",
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    HF_HUB_DISABLE_TELEMETRY="1",
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    AGRIMOE_SCALE_WORKER=str(out),
                    AGRIMOE_SCALE_LEASE=str(lease.fileno()),
                )
                logs[arm] = (out / "run.log").open("x")
                started[arm] = time.monotonic()
                procs[arm] = subprocess.Popen(
                    worker_command(path, d.digest(path), arm),
                    cwd=ROOT,
                    env=env,
                    pass_fds=(lease.fileno(),),
                    stdout=logs[arm],
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

            for arm in [pending.pop(0)] if serial else data.ARMS:
                start_arm(arm)
            evidence.durable_json(
                root / "live_processes.json",
                {
                    "controller_pid": os.getpid(),
                    "workers": {a: {"pid": p.pid, "gpu_uuid": gpus[a]} for a, p in procs.items()},
                    "started_unix": time.time(),
                },
            )
            atomic_write_json(root / "supervisor_state.json", {"status": "WORKERS_RUNNING"})
            while len(finished) != len(data.ARMS):
                now = time.monotonic()
                d.require(
                    now - total_start <= c["budget"]["controller_seconds"], "Controller timeout"
                )
                for arm, proc in procs.items():
                    if proc.poll() is not None and arm not in finished:
                        finished[arm] = now
                    d.require(proc.poll() in (None, 0), f"{arm} worker failed; stop its peer")
                    d.require(
                        arm in finished or now - started[arm] <= c["budget"]["seconds_per_worker"],
                        "Worker timeout",
                    )
                if serial:
                    from scripts import agrimoe_plant_name_sampling_v1 as names

                    for arm in procs:
                        release = root / arm / "baseline_release.json"
                        if (root / arm / "baseline_seal.json").is_file() and not release.exists():
                            value = names.serial_baseline_release(
                                root,
                                c,
                                d.digest(path),
                                arm,
                                d.read(directory / "generation_inputs.json"),
                            )
                            evidence.durable_json(release, value)
                    if pending and len(finished) == len(procs):
                        d.require(
                            all((root / a / "measurement_seal.json").is_file() for a in finished),
                            "Completed first arm seal required",
                        )
                        start_arm(pending.pop(0))
                        atomic_write_json(
                            root / "live_processes.json",
                            {
                                "controller_pid": os.getpid(),
                                "workers": {
                                    a: {"pid": p.pid, "gpu_uuid": gpus[a]} for a, p in procs.items()
                                },
                            },
                        )
                if not (root / "baseline_barrier.json").exists() and all(
                    (root / a / "baseline_seal.json").is_file() for a in data.ARMS
                ):
                    barrier = baseline_barrier(
                        root, c, d.digest(path), d.read(directory / "generation_inputs.json")
                    )
                    evidence.durable_json(root / "baseline_barrier.json", barrier)
                    atomic_write_json(
                        root / "supervisor_state.json", {"status": "BASELINES_MATCHED_TRAINING"}
                    )
                if len(finished) != len(data.ARMS):
                    time.sleep(2)
        except BaseException as exc:
            error = type(exc).__name__ + ": " + str(exc)
        finally:
            for arm, proc in procs.items():
                strict.stop_process(proc)
                finished.setdefault(arm, time.monotonic())
                logs[arm].close()
                seal = root / arm / "measurement_seal.json"
                success = error is None and proc.returncode == 0 and seal.is_file()
                evidence.durable_json(
                    root / arm / "completion_receipt.json",
                    {
                        "launcher_succeeded": success,
                        "exit_code": proc.returncode,
                        "elapsed_seconds": finished[arm] - started[arm],
                        "config_sha256": d.digest(path),
                        "provenance_sha256": d.digest(root / "provenance.json"),
                        "measurement_seal_sha256": d.digest(seal) if seal.exists() else None,
                        "error_type": error,
                        "gpu_uuid": gpus[arm],
                    },
                )
            if error is not None:
                evidence.durable_json(
                    root / "failure.json",
                    {"error": error, "automatic_retry": False, "valid_performance_metrics": False},
                )
            atomic_write_json(
                root / "supervisor_state.json",
                {"status": "FAILED" if error is not None else "WORKERS_EXITED_AUDIT_PENDING"},
            )
    d.require(
        error is None and set(procs) == set(data.ARMS), "Dual workers failed; no retry/scoring"
    )
    worker.seal_directory(
        root,
        "measurement_seal.json",
        [
            "registration.json",
            "provenance.json",
            "baseline_barrier.json",
            "control/measurement_seal.json",
            "candidate/measurement_seal.json",
            "control/completion_receipt.json",
            "candidate/completion_receipt.json",
            *([a + "/baseline_release.json" for a in data.ARMS] if serial else []),
        ],
    )
    try:
        return audit(c, path)
    except BaseException as exc:
        evidence.durable_json(
            root / "audit_failure.json",
            {
                "error_type": type(exc).__name__,
                "worker_receipts_retained": True,
                "valid_performance_metrics": False,
                "automatic_retry": False,
            },
        )
        atomic_write_json(root / "supervisor_state.json", {"status": "CPU_AUDIT_FAILED"})
        raise


def check_receipts(out, records, batches, *, loss_weighting=None, arm=None):
    losses, position = [], 0
    with (out / "reports.jsonl").open() as stream:
        reports = [json.loads(line) for line in stream]
    for report in reports:
        losses.extend(report["micro_losses"])
    order = [i for b in batches for i in b]
    d.require(len(order) == len(losses) and bool(order), "Full exposure budget")
    with (out / "target_receipts.jsonl").open() as stream:
        for position, line in enumerate(stream, 1):
            d.require(position <= len(order), "Extra Train receipt")
            row = json.loads(line)
            expected = records[order[position - 1]]["expected"]
            d.require(
                row["position"] == position - 1 and all(row[k] == v for k, v in expected.items()),
                "Actual original Train target/visual/semantic receipt",
            )
            weight = 1.0
            if loss_weighting is not None:
                from scripts.agrimoe_plant_species_loss_v1 import ce_weight

                record = records[order[position - 1]]
                weight = ce_weight(arm, record["source"], record["task"], loss_weighting)
                d.require(
                    type(row.get("ce_weight")) in (int, float) and row["ce_weight"] == weight,
                    "Actual CE task weight differs",
                )
            d.require(
                all(
                    type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] >= 0
                    for k in ("ce", "auxiliary", "total")
                )
                and math.isclose(
                    row["total"],
                    weight * row["ce"] + 0.1 * row["auxiliary"],
                    abs_tol=3e-6,
                    rel_tol=3e-6,
                )
                and row["total"] == losses[position - 1],
                "Original loss reconstruction",
            )
    d.require(position == len(order), "Missing Train receipts")
    return reports


def audit(c, path, *, migration=None):
    from scripts.aggregate_agrimoe_direct_residual_formal_v1 import compact_metrics
    from scripts.audit_agrimoe_direct_residual_formal_v1 import check_reports
    from scripts.evaluate_uft_r2s_w24_development_answer_modes import grouped_metrics

    d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU audit only")
    root = worker.validate(c, True)
    gpus = worker.registered_gpus(c)
    if migration is not None:
        from scripts.run_agrimoe_lora_migration_v1 import verify_migration

        gpus = verify_migration(root, c, path, migration)
    d.require(
        not (root / "failure.json").exists() and not (root / "audit_summary.json").exists(),
        "No failed scoring or audit overwrite",
    )
    worker.verify_seal(root, "measurement_seal.json")
    pro = d.read(root / "provenance.json")
    d.require(
        pro["config_sha256"] == d.digest(path)
        and pro["source_tree_sha256"] == c["source_tree_sha256"],
        "Committed runtime provenance differs",
    )
    ready, directory, records, plans = data.prepared(c)
    baseline_barrier(root, c, d.digest(path), d.read(directory / "generation_inputs.json"))
    if c.get("execution", {}).get("mode") == "serial_arms":
        from scripts import agrimoe_plant_name_sampling_v1 as names

        for arm in data.ARMS:
            d.require(
                d.read(root / arm / "baseline_release.json")
                == names.serial_baseline_release(
                    root, c, d.digest(path), arm, d.read(directory / "generation_inputs.json")
                ),
                "Sealed serial baseline release differs",
            )
    refs = d.read(directory / "references.json")
    parent = torch.load(
        d.checked(Path(c["asset_root"]), c["checkpoint"]), map_location="cpu", weights_only=False
    )["trainable_model"]
    protocol = worker.continuation_protocol(c)
    if protocol is not None:
        parent = protocol.parent_bank(c)
    _, _, original, _, _, original_refs = data.base_inputs(c)
    d.require(
        refs == original_refs and d.digest(path) == d.digest(root / "registration.json"),
        "Original Dev/frozen registration",
    )
    pc = d.read(d.checked(Path(c["asset_root"]), original["parent_registration"]))
    roles = d.read(d.checked(Path(c["asset_root"]), pc["bindings"]["optimizer_audit"]))[
        "trainable_names"
    ]
    raw, totals = {}, {}
    for arm in data.ARMS:
        out = root / arm
        receipt = d.read(out / "completion_receipt.json")
        d.require(
            receipt["launcher_succeeded"] is True
            and receipt["exit_code"] == 0
            and receipt["error_type"] is None
            and 0 <= receipt["elapsed_seconds"] <= c["budget"]["seconds_per_worker"]
            and receipt["gpu_uuid"] == gpus[arm]
            and receipt["config_sha256"] == d.digest(path)
            and receipt["provenance_sha256"] == d.digest(root / "provenance.json")
            and receipt["measurement_seal_sha256"] == d.digest(out / "measurement_seal.json"),
            "Actual bounded worker completion",
        )
        worker.verify_seal(out, "measurement_seal.json")
        worker.verify_seal(
            out,
            "training_seal.json",
            ["final.pt", "target_receipts.jsonl", "reports.jsonl", "training_runtime.json"],
        )
        for label in ("baseline", "final"):
            runtime = d.read(out / (label + "_runtime.json"))
            d.require(
                runtime["before_model"] == runtime["after_model"]
                and runtime["before_controls"] == runtime["after_controls"],
                "Frozen generation integrity",
            )
            for key in ("before_execution", "after_execution"):
                strict.require_strict_snapshot(runtime[key])
            d.require(
                d.read(out / (label + "_inputs.json"))
                == d.read(directory / "generation_inputs.json"),
                "Label-blind original input evidence",
            )
        meta = d.read(out / "training_runtime.json")
        d.require(
            meta["initial_full"] == d.read(out / "setup.json")["initial_full"],
            "Initial full-state evidence differs",
        )
        for key in ("before_execution", "after_execution"):
            strict.require_strict_snapshot(meta[key])
        saved = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
        names = strict.active_names(roles, arm)
        strict.check_checkpoint(saved, parent, names, roles, meta)
        receipt_args = (
            {"loss_weighting": c["loss_weighting"], "arm": arm}
            if c["schema"] == "agrimoe.plant_species_loss.v1"
            else {}
        )
        reports = check_receipts(out, records, plans[arm], **receipt_args)
        check_reports(
            reports,
            names,
            saved["optimizer_states"],
            list(map(len, plans[arm])),
            strict.optimizer_groups(names),
        )
        updates, exposures = len(plans[arm]), sum(map(len, plans[arm]))
        for step in [*range(256, updates, 256), updates]:
            name = f"checkpoints/update{step:06d}.pt"
            sidecar = d.read(out / (name + ".sha256.json"))
            d.require(
                sidecar["sha256"] == d.digest(out / name)
                and sidecar["completed_updates"] == step
                and sidecar["data_position"] == min(step * 32, exposures),
                "Periodic recovery checkpoint/seal differs",
            )
        last = torch.load(
            out / f"checkpoints/update{updates:06d}.pt", map_location="cpu", weights_only=False
        )
        d.require(
            evidence.exact_tree(last["trainable_model"], saved["trainable_model"])
            and evidence.exact_tree(last["optimizer_states"], saved["optimizer_states"])
            and last["bindings"]["config_sha256"] == d.digest(path)
            and last["target_receipts_sha256"] == d.digest(out / "target_receipts.jsonl")
            and last["reports_sha256"] == d.digest(out / "reports.jsonl")
            and last["automatic_resume"] is False,
            "Final recovery checkpoint differs",
        )
        initial = torch.load(out / "initial_bank.pt", map_location="cpu", weights_only=False)[
            "trainable_model"
        ]
        d.require(evidence.exact_tree(initial, parent), "Initial small bank changed")
        budget = prior.trace_budget(
            d.read(out / "request_trace.json"), {arm: plans[arm]}, arms=(arm,)
        )
        runtime = d.read(out / "runtime.json")
        strict.require_strict_snapshot(runtime["execution"])
        d.require(
            runtime["gpu_uuid"] == gpus[arm]
            and 0 <= runtime["peak_reserved_bytes"] <= c["resource"]["allocator_cap_bytes"],
            "Actual device/memory cap",
        )
        for key, value in budget.items():
            totals[key] = totals.get(key, 0) + value
        for label in ("baseline", "final"):
            rows = d.read(out / (label + "_predictions.json"))
            d.require(
                len(rows) == len(refs)
                and all(
                    p["sample_id"] == r["sample_id"] and isinstance(p["prediction"], str)
                    for p, r in zip(rows, refs)
                ),
                "Dev identities",
            )
            key = "baseline" if label == "baseline" else arm
            d.require(key not in raw or raw[key] == rows, "Equal across-GPU baseline predictions")
            raw[key] = rows
    totals["optimizer_updates"] = sum(len(p) for p in plans.values())
    for k, v in totals.items():
        bound = (
            c["budget"]["generation_lm_forwards_max"]
            if k == "generation_lm_forwards"
            else c["budget"][k]
        )
        d.require(
            v <= bound if k == "generation_lm_forwards" else v == bound, "Joint actual budget"
        )
    metrics = {
        key: compact_metrics(
            grouped_metrics([{**r, "prediction": p["prediction"]} for r, p in zip(refs, rows)])
        )
        for key, rows in raw.items()
    }
    diagnostic = None
    if c["schema"] == "agrimoe.cddm_sampling.v1":
        diagnostic = protocol.diagnostics(c, refs, raw)
        gates = protocol.checks(metrics, diagnostic)
    elif c["schema"] == "agrimoe.plant_species_loss.v1":
        from scripts import agrimoe_plant_species_loss_v1 as species

        gates = species.checks(metrics)
    elif c["schema"] == "agrimoe.plant_name_sampling.v1":
        from scripts import agrimoe_plant_name_sampling_v1 as names

        gates = names.checks(metrics)
    elif c["schema"] == "agrimoe.lora_balance_run.v2":
        from scripts import agrimoe_lora_balance_v2 as balance

        gates = balance.checks(metrics)
    elif c["schema"] == "agrimoe.lora_balance_run.v1":
        from scripts import agrimoe_lora_balance_v1 as balance

        gates = balance.checks(metrics)
    else:
        gates = strict.checks(metrics)
    summary = {
        "status": "CPU_AUDIT_PASS",
        "experiment_id": c["experiment_id"],
        "metrics": metrics,
        "checks": gates,
        "registered_checks_pass": all(all(x.values()) for x in gates.values()),
        "actual_budget": totals,
        "config_sha256": d.digest(path),
        "measurement_seal_sha256": d.digest(root / "measurement_seal.json"),
        "promote": False,
        "claim_sota": False,
        "independent_confirmation": False,
        "automatic_next_stage": False,
        "limitation": (
            "One seed, consumed Dev; CPU target/bank audit, not independent GPU replay. "
            "Token/FLOPs not matched."
        ),
    }
    if c["schema"] == "agrimoe.plant_species_loss.v1":
        summary["loss_weighting"] = c["loss_weighting"]
    if migration is not None:
        summary["migration"] = {
            "registration_sha256": d.digest(migration),
            "seal_sha256": d.digest(root / "migration_seal.json"),
            "arms": {a: d.read(root / a / "migration_handoff.json") for a in data.ARMS},
            "limitation": (
                "Explicit planned interruption and cross-GPU restoration; discarded in-flight "
                "work is retained and bounded separately from the effective training budget. "
                "CPU bitwise recovery tests do not establish independent GPU trajectory replay."
            ),
        }
    if c["schema"] in {"agrimoe.plant_name_sampling.v1", "agrimoe.plant_species_loss.v1"}:
        from scripts import agrimoe_plant_name_sampling_v1 as names

        summary["name_slices"] = names.name_slices(c, records, refs, raw)
        summary["continuation_parent"] = c["continuation_parent"]
        summary["training_order_seed"] = names.ORDER_SEED
    if diagnostic is not None:
        summary["cddm_diagnostic"] = diagnostic
        summary["continuation_parent"] = c["continuation_parent"]
    evidence.durable_json(root / "audit_summary.json", summary)
    atomic_write_json(
        root / "supervisor_state.json",
        {
            "status": "CPU_AUDIT_PASS",
            "registered_checks_pass": summary["registered_checks_pass"],
            "automatic_next_stage": False,
        },
    )
    print("CPU_AUDIT_PASS; no retries/additional seeds/Test/automatic next stage", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("run", "audit"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    args = parser.parse_args()
    d.require(d.digest(args.config) == args.config_sha256, "Frozen runtime config")
    c = d.read(args.config)
    if args.mode == "run":
        run(c, args.config)
    else:
        audit(c, args.config)


if __name__ == "__main__":
    main()
