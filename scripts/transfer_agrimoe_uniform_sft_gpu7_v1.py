"""Move the unstarted seed54 to GPU7 while adopting the original live seed52."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from scripts import compare_agrimoe_short_decode_v1 as d
from scripts import train_agrimoe_task_weighted_sft_v1 as prior
from scripts import train_agrimoe_uniform_sft_replicates_v1 as s

ROOT = Path(__file__).resolve().parents[1]
TRIAL = "agrimoe_uniform_sft_gpu7_transfer_20261102_v1"
inputs = s.inputs


def process_record(text):
    fields = text.rsplit(")", 1)[1].split()
    return {
        "state": fields[0],
        "ppid": int(fields[1]),
        "start_ticks": int(fields[19]),
        "wait_status": int(fields[49]),
    }


def observed(pid):
    return process_record(Path(f"/proc/{pid}/stat").read_text())


def validate(c):
    d.require(
        c["experiment_id"] == TRIAL and c["output_dir"] == "outputs/" + TRIAL, "Transfer identity"
    )
    d.require(
        c["execution_enabled"] is True
        and c["approved_by_user"] is True
        and c["authorization_reference"],
        "Transfer authorization",
    )
    d.require(
        c["training"] == prior.TRAINING
        and c["budget"] == s.BUDGET
        and c["scope"] == s.SCOPE
        and tuple(r["seed"] for r in c["runs"]) == s.SEEDS,
        "Unchanged scientific scope and total budget",
    )
    d.require(
        c["generation"]
        == {"max_new_tokens": 96, "min_new_tokens": 1, "do_sample": False, "batch_size": 1}
        and c["sampling"] == "seeded_shuffle_train_without_replacement",
        "Fixed generation/sampling",
    )
    r = c["resource"]
    d.require(
        r["gpu_uuids"]
        == {
            "20261052": "GPU-cda6fe81-63da-c256-362d-226bd355b6e1",
            "20261054": "GPU-1de8deba-8f38-86a3-1300-f9fbf0d5527b",
        }
        and r["allocator_cap_bytes"] == 20 * 1024**3
        and r["minimum_free_bytes"] == 24000 * 1024**2
        and r["seconds_per_seed"] == 43200
        and r["total_gpu_seconds"] == 86400
        and r["max_concurrent_jobs"] == 2
        and r["require_no_compute_apps"] is False,
        "Exact GPU0/GPU7 resource limits",
    )
    out = ROOT / c["output_dir"]
    d.require(out.resolve() == out, "Output escape")
    return out


def verify_child(child, receipt, config):
    d.require(
        receipt["exit_code"] == 0
        and receipt["launcher_succeeded"] is True
        and receipt["config_sha256"] == d.digest(child / "registration.json")
        and d.read(child / "registration.json") == config
        and receipt["provenance_sha256"] == d.digest(child / "provenance.json")
        and receipt["measurement_seal_sha256"] == d.digest(child / "measurement_seal.json")
        and math.isfinite(receipt["elapsed_seconds"])
        and 0 <= receipt["elapsed_seconds"] <= 43200,
        "Actual child completion",
    )
    d.require(not (child / "failure.json").exists(), "Failed child")
    seal = d.read(child / "measurement_seal.json")
    d.require(
        set(seal) == set(s.SEALED) and all(d.digest(child / n) == h for n, h in seal.items()),
        "Child sealed artifacts",
    )
    pro = d.read(child / "provenance.json")
    d.require(
        pro["config_sha256"] == receipt["config_sha256"]
        and pro["source_tree_sha256"] == config["source_tree_sha256"]
        and pro["gpu_uuid"] == config["resource"]["gpu_uuids"][str(receipt["seed"])]
        and pro["seed"] == receipt["seed"],
        "Child original provenance",
    )


def audit_one(c, assets, seed, child):
    import torch
    from transformers import AutoTokenizer

    from scripts.aggregate_agrimoe_direct_residual_formal_v1 import compact_metrics
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
    from scripts.evaluate_uft_r2s_w24_development_answer_modes import grouped_metrics

    _, record, original, train, dev, refs, plans, expected = inputs(c, assets, seed)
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
    return values, budget


def run(c, path, assets):
    import fcntl

    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    out = validate(c)
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    d.require(tree_digest() == c["source_tree_sha256"], "Frozen transfer source")
    plan_path = (assets / c["controller_plan"]).resolve()
    plan = d.read(plan_path)
    d.require(
        plan["runtime_registration_sha256"] == d.digest(path)
        and plan["source_tree_sha256"] == c["source_tree_sha256"]
        and plan["resource"] == c["resource"]
        and plan["approved_by_user"] is True,
        "Frozen controller plan",
    )
    _clean_git(plan_path.parent.parent, ["plans/" + plan_path.name])
    inherited = c["inherited"]
    old = d.read(d.checked(ROOT, inherited["registration"]))
    for key in (
        "training",
        "generation",
        "scope",
        "budget",
        "sampling",
        "scorer",
        "runs",
        "prior_seed20261053",
    ):
        d.require(c[key] == old[key], "Scientific drift: " + key)
    info = observed(inherited["worker_pid"])
    d.require(
        info["start_ticks"] == inherited["worker_start_ticks"]
        and info["ppid"] == inherited["launcher_pid"],
        "Inherited worker identity",
    )
    for role in ("launcher", "supervisor"):
        r = observed(inherited[role + "_pid"])
        d.require(
            r["state"] == "T" and r["start_ticks"] == inherited[role + "_start_ticks"],
            "Old queued scheduler must remain paused",
        )
    d.require(
        not (Path(inherited["output_dir"]) / "seed20261054").exists(), "Seed54 already started"
    )
    check_gpu_resource(
        {
            "gpu_uuid": c["resource"]["gpu_uuids"]["20261054"],
            "min_free_bytes": c["resource"]["minimum_free_bytes"],
            "require_no_compute_apps": False,
        }
    )
    d.require(not out.exists(), "No transfer retry/overwrite")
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
            ["git", "rev-parse", "HEAD"], cwd=plan_path.parent.parent, text=True
        ).strip(),
    }
    d.write(out / "provenance.json", provenance)
    child = out / "seed20261054"
    child.mkdir()
    (child / "registration.json").write_bytes(path.read_bytes())
    d.write(
        child / "provenance.json",
        {**provenance, "seed": 20261054, "gpu_uuid": c["resource"]["gpu_uuids"]["20261054"]},
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {"GH_TOKEN", "GITHUB_TOKEN", "OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
    }
    env.update(
        CUDA_VISIBLE_DEVICES=c["resource"]["gpu_uuids"]["20261054"],
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        AGRIMOE_SFT_WORKER=str(child),
    )
    receipts = {}
    tick_hz = os.sysconf("SC_CLK_TCK")
    with (child / "launcher.lock").open("x") as lease, (child / "run.log").open("x") as log:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env["AGRIMOE_SFT_LEASE"] = str(lease.fileno())
        started = time.monotonic()
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.transfer_agrimoe_uniform_sft_gpu7_v1",
                "--mode",
                "worker",
                "--config",
                str(path),
                "--config-sha256",
                d.digest(path),
                "--asset-root",
                str(assets),
            ],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(lease.fileno(),),
            start_new_session=True,
        )
        d.write(out / "live_processes.json", {"gpu7_worker_pid": proc.pid, "inherited": inherited})
        status_path = (
            Path(inherited["output_dir"]).parent.parent
            / "logs"
            / (old["experiment_id"] + "_supervisor_state.json")
        )
        if status_path.exists():
            state = d.read(status_path)
            state.update(
                status="TRANSFERRED_TO_GPU7_CONTROLLER",
                transfer_output_dir=str(out),
                queued_seed54_cancelled=True,
                seed52_worker_untouched=True,
            )
            status_path.write_text(json.dumps(state, indent=2) + "\n")
        try:
            while len(receipts) < 2:
                if "20261052" not in receipts:
                    r = observed(inherited["worker_pid"])
                    d.require(
                        r["start_ticks"] == inherited["worker_start_ticks"]
                        and r["ppid"] == inherited["launcher_pid"],
                        "Inherited PID reuse/reparent",
                    )
                    elapsed52 = time.clock_gettime(time.CLOCK_BOOTTIME) - r["start_ticks"] / tick_hz
                    if r["state"] == "Z":
                        code = os.waitstatus_to_exitcode(r["wait_status"])
                        original = Path(inherited["output_dir"]) / "seed20261052"
                        receipt = completion(original, old, 20261052, code, elapsed52)
                        receipt.update(
                            observation="Linux /proc zombie wait status; original parent paused",
                            process_start_ticks=r["start_ticks"],
                            raw_wait_status=r["wait_status"],
                            transfer_provenance_sha256=d.digest(out / "provenance.json"),
                        )
                        d.write(out / "seed20261052_adopted_receipt.json", receipt)
                        receipts["20261052"] = receipt
                        # Retire obsolete CPU schedulers only after capturing the worker exit.
                        for role in ("supervisor", "launcher"):
                            rr = observed(inherited[role + "_pid"])
                            d.require(
                                rr["state"] == "T"
                                and rr["start_ticks"] == inherited[role + "_start_ticks"],
                                "Obsolete scheduler identity",
                            )
                            os.kill(inherited[role + "_pid"], signal.SIGKILL)
                    elif elapsed52 >= c["resource"]["seconds_per_seed"]:
                        os.kill(inherited["worker_pid"], signal.SIGKILL)
                if "20261054" not in receipts:
                    code = proc.poll()
                    elapsed54 = time.monotonic() - started
                    if code is None and elapsed54 >= c["resource"]["seconds_per_seed"]:
                        os.killpg(proc.pid, signal.SIGKILL)
                        code = proc.wait()
                    if code is not None:
                        receipt = completion(child, c, 20261054, code, elapsed54)
                        d.write(child / "completion_receipt.json", receipt)
                        receipts["20261054"] = receipt
                if len(receipts) < 2:
                    time.sleep(0.5)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    total = sum(r["elapsed_seconds"] for r in receipts.values())
    good = all(r["launcher_succeeded"] for r in receipts.values()) and total <= 86400
    d.write(
        out / "completion_receipt.json",
        {
            "launcher_succeeded": good,
            "child_receipts": receipts,
            "gpu_elapsed_seconds_total": total,
            "config_sha256": d.digest(path),
        },
    )
    names = [
        "registration.json",
        "provenance.json",
        "completion_receipt.json",
        "seed20261052_adopted_receipt.json",
        "seed20261054/registration.json",
        "seed20261054/provenance.json",
        "seed20261054/completion_receipt.json",
    ]
    if good:
        names += ["seed20261054/measurement_seal.json"]
        d.write(out / "measurement_seal.json", {n: d.digest(out / n) for n in names})
    else:
        d.write(out / "failure.json", {"automatic_retry": False, "partial_results_preserved": True})
    d.require(good, "Transferred experiment incomplete/failed; no retry")


def completion(child, c, seed, code, elapsed):
    good = code == 0 and 0 <= elapsed <= 43200 and (child / "measurement_seal.json").is_file()
    receipt = {
        "seed": seed,
        "exit_code": code,
        "launcher_succeeded": good,
        "elapsed_seconds": elapsed,
        "config_sha256": d.digest(child / "registration.json"),
    }
    for name in ("provenance", "measurement_seal"):
        if (child / (name + ".json")).is_file():
            receipt[name + "_sha256"] = d.digest(child / (name + ".json"))
    return receipt


def audit(c, path, assets):
    d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU audit only")
    out = validate(c)
    d.require(not (out / "failure.json").exists(), "Failed transfer")
    seal = d.read(out / "measurement_seal.json")
    expected = {
        "registration.json",
        "provenance.json",
        "completion_receipt.json",
        "seed20261052_adopted_receipt.json",
        "seed20261054/registration.json",
        "seed20261054/provenance.json",
        "seed20261054/completion_receipt.json",
        "seed20261054/measurement_seal.json",
    }
    d.require(
        set(seal) == expected and all(d.digest(out / n) == h for n, h in seal.items()),
        "Transfer joint seal",
    )
    d.require(
        d.read(out / "registration.json") == c
        and d.digest(path) == d.digest(out / "registration.json"),
        "Transfer registration",
    )
    receipt = d.read(out / "completion_receipt.json")
    d.require(
        receipt["launcher_succeeded"] is True
        and receipt["gpu_elapsed_seconds_total"] <= 86400
        and receipt["config_sha256"] == d.digest(path),
        "Transfer completion",
    )
    adopted = d.read(out / "seed20261052_adopted_receipt.json")
    d.require(
        adopted == receipt["child_receipts"]["20261052"]
        and adopted["process_start_ticks"] == c["inherited"]["worker_start_ticks"]
        and os.waitstatus_to_exitcode(adopted["raw_wait_status"]) == adopted["exit_code"]
        and adopted["transfer_provenance_sha256"] == d.digest(out / "provenance.json"),
        "Adopted actual exit evidence",
    )
    old = d.read(d.checked(ROOT, c["inherited"]["registration"]))
    metrics, budgets = {}, []
    for seed, cfg, child in [
        (20261052, old, Path(c["inherited"]["output_dir"]) / "seed20261052"),
        (20261054, c, out / "seed20261054"),
    ]:
        verify_child(child, receipt["child_receipts"][str(seed)], cfg)
        values, budget = audit_one(cfg, assets, seed, child)
        metrics[str(seed)] = values
        budgets.append(budget)
    previous = c["prior_seed20261053"]
    pp = d.checked(ROOT, previous["registration"])
    pc = d.read(pp)
    po = Path(previous["output_dir"])
    prior.verify_campaign(pc, pp, po)
    for arm in prior.ARMS:
        prior.verify_measurement(pc, pp, po / arm, arms=(arm,))
    pa = d.read(d.checked(ROOT, previous["audit"]))
    d.require(
        pa["status"] == "CPU_AUDIT_PASS"
        and pa["measurement_seal_sha256"] == d.digest(po / "measurement_seal.json"),
        "Prior seed53 audit",
    )
    metrics["20261053"] = {k: pa["metrics"][k] for k in ("baseline", "uniform")}
    total = {k: sum(b[k] for b in budgets) for k in budgets[0]}
    d.require(
        all(total[k] == c["budget"][k] for k in total if k != "generation_lm_forwards")
        and total["generation_lm_forwards"] <= c["budget"]["generation_lm_forwards_max"],
        "Total budget",
    )
    result = {
        "status": "CPU_AUDIT_PASS",
        "experiment_id": TRIAL,
        "metrics": metrics,
        "three_seed_summary": s.summarize(metrics),
        "checks": {k: s.checks(v) for k, v in metrics.items()},
        "budget": {**total, "optimizer_updates": 512},
        "promote": False,
        "claim_sota": False,
        "independent_confirmation": False,
        "automatic_next_stage": False,
        "config_sha256": d.digest(path),
        "measurement_seal_sha256": d.digest(out / "measurement_seal.json"),
        "limitation": (
            "Consumed Development; CPU receipts/banks audit, not independent full GPU replay."
        ),
    }
    d.write(out / "audit_summary.json", result)
    print("CPU_AUDIT_PASS; seed52 retained on GPU0, seed54 on GPU7; no automatic next stage")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--config-sha256", required=True)
    p.add_argument(
        "--asset-root", type=Path, default=Path("/home/remote/lichen/code/AgriMoE/AgriMoE")
    )
    p.add_argument(
        "--mode", choices=("validate", "preflight", "run", "worker", "audit"), required=True
    )
    args = p.parse_args()
    path = args.config.resolve()
    c = d.read(path)
    out = validate(c)
    d.require(d.digest(path) == args.config_sha256, "Explicit config hash")
    if args.mode == "preflight":
        data = inputs(c, args.asset_root, 20261054)
        print("CPU_PREFLIGHT_PASS seed54", len(data[3]), len(data[4]))
    elif args.mode == "run":
        run(c, path, args.asset_root)
        audit(c, path, args.asset_root)
    elif args.mode == "worker":
        s.worker(c, path, args.asset_root, 20261054, validated_output_root=out)
    elif args.mode == "audit":
        audit(c, path, args.asset_root)
    else:
        print("METADATA_VALID")


if __name__ == "__main__":
    main()
