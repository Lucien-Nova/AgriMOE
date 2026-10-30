"""One frozen candidate on CDDM Test + a fixed equal-size Plant Test sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from scripts import compare_agrimoe_short_decode_v1 as d

ROOT = Path(__file__).resolve().parents[1]
TRIAL = "agrimoe_test_pilot_20261030_v1"
TOTALS = {"CDDM": 1168, "PlantExpertVQA": 1168}
SEAL_FILES = ("private_predictions.json", "request_trace.json", "runtime.json")
PREPARED = ("registration.json", "selection.json", "private_samples.pt", "external_full.json")


def identity(row):
    return tuple(str(row[k]) for k in ("dataset", "split", "question_id"))


def select_indices(records, totals=None, seed=20261030):
    totals = TOTALS if totals is None else totals
    selected, counts = [], {}
    for dataset, wanted in totals.items():
        groups = defaultdict(list)
        seen = set()
        for i, row in enumerate(records):
            if row["dataset"] != dataset:
                continue
            key = identity(row)
            d.require(key not in seen, "Duplicate compound identity")
            seen.add(key)
            groups[str(row["task_category"])].append(i)
        n = sum(map(len, groups.values()))
        d.require(0 < wanted <= n, "Insufficient population")
        quotas = {k: wanted * len(v) // n for k, v in groups.items()}
        remainder = sorted(groups, key=lambda k: (-(wanted * len(groups[k]) % n), k))
        for k in remainder[: wanted - sum(quotas.values())]:
            quotas[k] += 1
        for k, rows in sorted(groups.items()):
            ranked = sorted(
                rows,
                key=lambda i: hashlib.sha256(
                    json.dumps([seed, *identity(records[i])], ensure_ascii=False).encode()
                ).hexdigest(),
            )
            selected.extend(ranked[: quotas[k]])
        counts[dataset] = quotas
    return sorted(selected), counts


def validate(c, ready=False):
    d.require(
        c["schema"] == "agrimoe.test_pilot.v1"
        and c["experiment_id"] == TRIAL
        and c["seed"] == 20261053
        and c["sampling_seed"] == 20261030,
        "Pilot identity",
    )
    d.require(c["sample_counts"] == TOTALS, "Fixed 2336-row scope")
    d.require(
        c["generation"]
        == {"max_new_tokens": 96, "min_new_tokens": 1, "do_sample": False, "batch_size": 1},
        "Fixed generation",
    )
    d.require(
        c["budget"]
        == {
            "generation_requests": 2336,
            "lm_forwards_max": 224256,
            "optimizer_updates": 0,
            "backward_calls": 0,
            "automatic_retries": 0,
        },
        "Fixed budget",
    )
    d.require(c["output_dir"] == "outputs/" + TRIAL, "Fresh output identity")
    out = ROOT / c["output_dir"]
    d.require(out.resolve() == out, "Output escape")
    if ready:
        r = c["resource"]
        d.require(
            c["execution_enabled"] is True
            and c["approved_by_user"] is True
            and c["authorization_reference"],
            "Execution not authorized",
        )
        d.require(
            r["allocator_cap_bytes"] == 20 * 1024**3
            and r["minimum_free_bytes"] == 24000 * 1024**2
            and r["seconds"] == 86400
            and r["max_concurrent_jobs"] == 1,
            "Resource budget",
        )
    return out


def verify_prepared(c, path, out):
    d.require(d.read(out / "registration.json") == c, "Prepared registration changed")
    seal = d.read(out / "preparation_seal.json")
    d.require(
        set(seal) == set(PREPARED) and all(d.digest(out / n) == h for n, h in seal.items()),
        "Prepared evidence changed",
    )
    d.require(d.digest(path) == d.digest(out / "registration.json"), "Config bytes changed")


def prepare(c, path, assets):
    import torch

    from agrimoe.data.mmap_cache import load_private_mmap_cache

    out = validate(c)
    d.require(not out.exists(), "No overwrite")
    audit = d.read(d.checked(assets, c["cache_audit"]))
    d.require(
        audit["status"] == "PASS"
        and audit["cache_sha256"] == c["cache"]["sha256"]
        and audit["record_count"] == 188743,
        "Historical Test cache audit",
    )
    d.checked(ROOT, c["scorer"])
    formal = d.read(d.checked(assets, c["formal_test_registration"]))
    comparison = d.read(d.checked(assets, c["comparison_audit"]))
    d.require(comparison["baseline_suite_complete"] is True, "Incomplete external suite")
    d.require(
        audit["provenance"]["protocol"]["sha256"] == c["formal_test_registration"]["sha256"],
        "Cache protocol identity",
    )
    expected = {r["name"]: r for r in formal["manifests"]}
    for row in audit["provenance"]["manifests"][:2]:
        d.require(row["sha256"] == expected[row["name"]]["sha256"], "Test manifest identity")
    cached = load_private_mmap_cache(d.checked(assets, c["cache"]))
    d.require(len(cached["records"]) == len(cached["samples"]) == 188743, "Cache count")
    population = Counter(r["dataset"] for r in cached["records"])
    d.require(
        population["CDDM"] == 1168 and population["PlantExpertVQA"] == 108865,
        "Registered population",
    )
    indices, strata = select_indices(cached["records"])
    # Selection is complete before any selected answer or candidate output is consulted.
    records = [cached["records"][i] for i in indices]
    samples = [cached["samples"][i] for i in indices]
    d.require(len(records) == len(samples) == 2336, "Selection count")
    external = {}
    for model, spec in c["external_reports"].items():
        report = d.read(d.checked(assets, spec))
        external[model] = {
            name: {k: v for k, v in value.items() if k != "per_sample"}
            for name, value in report["metrics"]["by_dataset"].items()
            if name in TOTALS
        }
    source = d.read(d.checked(ROOT, c["candidate_registration"]))
    record = next(r for r in source["runs"] if r["seed"] == c["seed"])
    d.require(record["checkpoint"] == c["checkpoint"], "Fixed candidate")
    original, _ = d.verify_run_assets(source, record, assets)
    d.verify_parent_assets(original, assets)
    out.mkdir(parents=True)
    (out / "registration.json").write_bytes(path.read_bytes())
    d.write(
        out / "selection.json",
        {"indices": indices, "strata": strata, "identities": [identity(r) for r in records]},
    )
    torch.save({"records": records, "samples": samples}, out / "private_samples.pt")
    d.write(out / "external_full.json", external)
    d.write(out / "preparation_seal.json", {n: d.digest(out / n) for n in PREPARED})
    print(json.dumps({"CPU_PREPARE_PASS": True, "count": 2336, "strata": strata}), flush=True)


def inference_sample(sample):
    from scripts.agrimoe_development_repair import sanitize_sample

    return replace(sanitize_sample(sample, format_question=False), answer="__INFERENCE_ONLY__")


def worker(c, path, assets):
    import torch

    from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint, tree_digest
    from scripts.train_agrimoe_mean_residual_v1 import Requests

    out = validate(c, True)
    run = out / "run"
    d.require(os.environ.get("AGRIMOE_PILOT_WORKER") == str(run), "Launcher required")
    fd = int(os.environ.get("AGRIMOE_PILOT_LEASE", "-1"))
    held, wanted = os.fstat(fd), (run / "launcher.lock").stat()
    d.require((held.st_dev, held.st_ino) == (wanted.st_dev, wanted.st_ino), "Inherited lease")
    d.require(tree_digest() == c["source_tree_sha256"], "Frozen source")
    verify_prepared(c, path, out)
    props = torch.cuda.get_device_properties(0)
    d.require(
        torch.cuda.device_count() == 1 and normalized_uuid(props.uuid) == c["resource"]["gpu_uuid"],
        "Actual GPU UUID",
    )
    torch.cuda.set_per_process_memory_fraction(
        c["resource"]["allocator_cap_bytes"] / props.total_memory
    )
    torch.cuda.reset_peak_memory_stats()
    packed = torch.load(out / "private_samples.pt", map_location="cpu", weights_only=False)
    source = d.read(d.checked(ROOT, c["candidate_registration"]))
    record = next(r for r in source["runs"] if r["seed"] == c["seed"])
    model, collator, crop, blind = d.load_model(source, record, assets)
    model.requires_grad_(False).eval()
    before, controls = fingerprint(model.state_dict()), runtime_contract(model)
    predictions = []
    with Requests(model, run / "partial_trace.json") as observed:
        for i, sample in enumerate(packed["samples"]):
            # Cached Test questions already contain the frozen formal prompt: do not wrap twice.
            clean = inference_sample(sample)
            batch = collator([clean]).to("cuda:0")
            blind.assert_label_blind(batch)
            d.require(batch.answers == ("__INFERENCE_ONLY__",), "Answer conditioning")
            d.require(batch.questions == (sample.question,), "Cached prompt changed")
            crop.mode_guard(model)
            observed.begin("gen", "candidate_min1", "correct", i)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                answer = model.generate(batch, max_new_tokens=96, min_new_tokens=1)
            observed.end()
            d.require(len(answer) == 1 and isinstance(answer[0], str), "Generation shape")
            predictions.append(
                {
                    "sample_id": sample.stage2.sample_id,
                    "prediction": answer[0],
                    "prompt_sha256": d.prompt_hash(sample.question),
                }
            )
            if (i + 1) % 25 == 0 or i + 1 == 2336:
                from agrimoe.data.stage4_cache import atomic_write_json

                progress = {"completed": i + 1, "total": 2336}
                atomic_write_json(run / "progress.json", progress)
                print(json.dumps(progress), flush=True)
    after = fingerprint(model.state_dict())
    d.require(before == after and runtime_contract(model) == controls, "Frozen state/control")
    d.require(
        not any(p.requires_grad or p.grad is not None for p in model.parameters()),
        "Parameter/gradient change",
    )
    d.require(tree_digest() == c["source_tree_sha256"], "Source changed")
    d.write(run / "private_predictions.json", predictions)
    d.write(run / "request_trace.json", observed.records)
    d.write(
        run / "runtime.json",
        {
            "before": before,
            "after": after,
            "controls_before": controls,
            "controls_after": runtime_contract(model),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "optimizer_updates": 0,
            "backward_calls": 0,
        },
    )
    d.write(run / "measurement_seal.json", {n: d.digest(run / n) for n in SEAL_FILES})


def launch(c, path, assets, uuid):
    import fcntl

    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    out = validate(c, True)
    verify_prepared(c, path, out)
    d.require(uuid == c["resource"]["gpu_uuid"], "Explicit GPU UUID")
    _clean_git(ROOT, ["scripts", "tests", "agrimoe", "configs"])
    d.require(tree_digest() == c["source_tree_sha256"], "Source not committed/frozen")
    plan_path = assets / c["controller_plan"]
    plan = d.read(plan_path)
    d.require(
        plan["approved_by_user"] is True
        and plan["execution_enabled"] is True
        and plan["runtime_registration_sha256"] == d.digest(path)
        and plan["resource"] == c["resource"],
        "Controller binding",
    )
    check_gpu_resource(
        {
            "gpu_uuid": uuid,
            "min_free_bytes": c["resource"]["minimum_free_bytes"],
            "require_no_compute_apps": False,
        }
    )
    run = out / "run"
    d.require(not run.exists(), "No retry/overwrite")
    run.mkdir()
    d.write(
        run / "provenance.json",
        {
            "config_sha256": d.digest(path),
            "preparation_seal_sha256": d.digest(out / "preparation_seal.json"),
            "source_tree_sha256": tree_digest(),
            "controller_plan_sha256": d.digest(plan_path),
            "project_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "controller_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=assets.parent / "autoresearch", text=True
            ).strip(),
        },
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {"GITHUB_TOKEN", "GH_TOKEN", "OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
    }
    env.update(
        CUDA_VISIBLE_DEVICES=uuid,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        AGRIMOE_PILOT_WORKER=str(run),
    )
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scripts.evaluate_agrimoe_test_pilot_v1",
        "--mode",
        "worker",
        "--config",
        str(path),
        "--config-sha256",
        d.digest(path),
        "--asset-root",
        str(assets),
    ]
    start, code = time.monotonic(), None
    try:
        with (run / "launcher.lock").open("x") as lease, (run / "run.log").open("x") as log:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            env["AGRIMOE_PILOT_LEASE"] = str(lease.fileno())
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lease.fileno(),),
            )
            try:
                code = proc.wait(
                    timeout=max(0, c["resource"]["seconds"] - (time.monotonic() - start))
                )
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                code = proc.returncode
                raise
    finally:
        elapsed = time.monotonic() - start
        good = (
            code == 0
            and elapsed <= c["resource"]["seconds"]
            and (run / "measurement_seal.json").exists()
        )
        receipt = {
            "exit_code": code,
            "launcher_succeeded": good,
            "elapsed_seconds": elapsed,
            "config_sha256": d.digest(path),
            "provenance_sha256": d.digest(run / "provenance.json"),
        }
        if (run / "measurement_seal.json").exists():
            receipt["measurement_seal_sha256"] = d.digest(run / "measurement_seal.json")
        d.write(run / "completion_receipt.json", receipt)
        if not good:
            d.write(run / "failure.json", {"automatic_retry": False, "exit_code": code})
    d.require(good, "Pilot failed; no automatic retry")


def audit(c, path):
    import torch

    from agrimoe.evaluation.formal_vlm import score_prediction_rows
    from scripts.aggregate_agrimoe_direct_residual_formal_v1 import compact_metrics
    from scripts.external_compound_identity import for_scoring_rows

    d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU audit")
    out = validate(c, True)
    run = out / "run"
    verify_prepared(c, path, out)
    receipt = d.read(run / "completion_receipt.json")
    d.require(
        not (run / "failure.json").exists()
        and receipt["launcher_succeeded"] is True
        and receipt["exit_code"] == 0
        and receipt["config_sha256"] == d.digest(path)
        and receipt["provenance_sha256"] == d.digest(run / "provenance.json")
        and receipt["elapsed_seconds"] <= c["resource"]["seconds"]
        and receipt["measurement_seal_sha256"] == d.digest(run / "measurement_seal.json"),
        "Completion receipt",
    )
    provenance = d.read(run / "provenance.json")
    d.require(
        provenance["config_sha256"] == d.digest(path)
        and provenance["source_tree_sha256"] == c["source_tree_sha256"]
        and provenance["preparation_seal_sha256"] == d.digest(out / "preparation_seal.json"),
        "Provenance binding",
    )
    seal = d.read(run / "measurement_seal.json")
    d.require(
        set(seal) == set(SEAL_FILES) and all(d.digest(run / n) == h for n, h in seal.items()),
        "Measurement seal",
    )
    runtime = d.read(run / "runtime.json")
    d.require(
        runtime["before"] == runtime["after"]
        and runtime["controls_before"] == runtime["controls_after"]
        and runtime["optimizer_updates"] == runtime["backward_calls"] == 0
        and runtime["peak_reserved_bytes"] <= c["resource"]["allocator_cap_bytes"],
        "Frozen state/budget",
    )
    trace = d.read(run / "request_trace.json")
    d.require(
        len(trace) == 2336
        and all(
            row["kind"] == "gen"
            and row["stage2"] == 1
            and 1 <= row["lm"] <= 96
            and row["position"] == i
            and row["arm"] == "candidate_min1"
            and row["condition"] == "correct"
            for i, row in enumerate(trace)
        ),
        "Request identity/budget",
    )
    packed = torch.load(out / "private_samples.pt", map_location="cpu", weights_only=False)
    raw = d.read(run / "private_predictions.json")
    d.require(len(raw) == len(packed["samples"]) == 2336, "Output count")
    rows = []
    for prediction, sample, record in zip(raw, packed["samples"], packed["records"]):
        d.require(
            prediction["sample_id"] == sample.stage2.sample_id == record["sample_id"]
            and prediction["prompt_sha256"] == d.prompt_hash(sample.question),
            "Prediction/prompt identity",
        )
        rows.append({**record, "reference": sample.answer, "prediction": prediction["prediction"]})
    metrics = {
        name: compact_metrics(
            score_prediction_rows(for_scoring_rows([r for r in rows if r["dataset"] == name]))
        )
        for name in TOTALS
    }
    external = d.read(out / "external_full.json")
    result = {
        "status": "CPU_AUDIT_PASS",
        "experiment_id": TRIAL,
        "candidate_test_subset": metrics,
        "external_full_unchanged": external,
        "reference_difference_token_f1_pp": {
            model: {
                name: 100 * (metrics[name]["micro"]["token_f1"] - full[name]["micro"]["token_f1"])
                for name in TOTALS
            }
            for model, full in external.items()
        },
        "generation_requests": len(trace),
        "lm_forwards": sum(r["lm"] for r in trace),
        "optimizer_updates": 0,
        "backward_calls": 0,
        "measurement_seal_sha256": d.digest(run / "measurement_seal.json"),
        "config_sha256": d.digest(path),
        "claim_sota": False,
        "independent_confirmation": False,
        "automatic_next_stage": False,
        "comparison_scope": (
            "CDDM identical full Test cohort; Plant subset versus full Test is descriptive, "
            "not paired or a formal superiority test"
        ),
    }
    d.write(run / "audit_summary.json", result)
    print("CPU_AUDIT_PASS: own2336 Test rows versus unchanged full external summaries")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode", choices=["validate", "prepare", "run", "worker", "audit"], required=True
    )
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--config-sha256", required=True)
    p.add_argument("--asset-root", type=Path, required=True)
    p.add_argument("--authorize-gpu-uuid")
    args = p.parse_args()
    path, assets = args.config.resolve(), args.asset_root.resolve()
    d.require(d.digest(path) == args.config_sha256, "Explicit config SHA")
    c = d.read(path)
    validate(c)
    if args.mode == "prepare":
        prepare(c, path, assets)
    elif args.mode == "run":
        launch(c, path, assets, args.authorize_gpu_uuid)
    elif args.mode == "worker":
        worker(c, path, assets)
    elif args.mode == "audit":
        audit(c, path)
    else:
        print("METADATA_VALID")


if __name__ == "__main__":
    main()
