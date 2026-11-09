"""Five worker shards covering six Plant tasks; frozen visual sensitivity measurement.

The checked-in registration is closed. No next-stage training is implemented here.
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from scripts import compare_agrimoe_short_decode_v1 as d
from scripts.agrimoe_replay_evidence_v2 import durable_json

ROOT = Path(__file__).resolve().parents[1]
TRIAL = "agrimoe_plant_visual_multigpu_20261109_v2"
CONDITIONS = ("correct", "zero_visual", "wrong_visual")
GPU_UUIDS = dict(
    zip(
        map(str, range(5)),
        (
            "GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25",
            "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0",
            "GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75",
            "GPU-a680361b-b871-e0f3-0e03-2e317749d1b6",
            "GPU-fea86bbe-0cbb-b012-7030-805976d5eb9a",
        ),
    )
)
BUDGET = {
    "optimizer_updates": 0,
    "backward_calls": 0,
    "generation_requests": 3471,
    "teacher_lm_forwards": 3471,
    "generation_lm_forwards_max": 333216,
    "stage2_forwards": 6942,
    "seconds_per_worker": 7200,
    "controller_seconds": 7200,
    "total_gpu_seconds": 36000,
    "automatic_retries": 0,
    "automatic_next_stage": False,
}
SCOPE = {
    "development": "all 1157 original Plant rows; six tasks in five worker shards",
    "test_access": False,
    "native_access": False,
    "train_updates": False,
}
RESOURCE = {
    "gpu_uuids": GPU_UUIDS,
    "allocator_cap_bytes": 20 * 1024**3,
    "minimum_free_bytes": 24000 * 1024**2,
    "require_no_compute_apps": True,
}
TASK_GROUPS = {"0": [0, 1], "1": [2], "2": [3], "3": [4], "4": [5]}
GENERATION = {"min_new_tokens": 1, "max_new_tokens": 96, "do_sample": False, "batch_size": 1}
SHARD_MEMBERS = {x + ".json" for x in CONDITIONS} | {
    "request_trace.json",
    "runtime.json",
    "baseline_seal.json",
}
RUN_MEMBERS = {"registration.json", "provenance.json", "baseline_barrier.json"} | {
    str(t) + "/" + name
    for t in range(len(GPU_UUIDS))
    for name in ("measurement_seal.json", "receipt.json")
}


def exact(value, expected, label):
    # Dict equality alone accepts True as 1; keep integer and boolean budgets distinct.
    d.require(type(value) is type(expected), label)
    if isinstance(expected, dict):
        d.require(set(value) == set(expected), label)
        for key in expected:
            exact(value[key], expected[key], label + "." + key)
    else:
        d.require(value == expected, label)


def validate(c, ready=False):
    exact(c["schema"], "agrimoe.plant_visual_probe.v2", "Schema")
    exact(c["experiment_id"], TRIAL, "Identity")
    for key, expected in (
        ("budget", BUDGET),
        ("scope", SCOPE),
        ("resource", RESOURCE),
        ("generation", GENERATION),
    ):
        exact(c[key], expected, key)
    exact(c["task_groups"], TASK_GROUPS, "Fixed task partition")
    exact(c["output_dir"], "outputs/" + TRIAL, "Fresh output")
    exact(c["execution_enabled"], c["approved_by_user"], "Approval flags")
    d.require(type(c["execution_enabled"]) is bool, "Boolean authorization required")
    out = ROOT / c["output_dir"]
    d.require(
        out.resolve() == out and out.parent.resolve() == (ROOT / "outputs").resolve(),
        "Output must not escape through symlinks",
    )
    if ready:
        d.require(
            c["execution_enabled"] and c["authorization_reference"] and d.sha(c["source_sha256"]),
            "Explicit run authorization required",
        )
        d.require(source_sha() == c["source_sha256"], "Source drift")
    return out


def source_sha():
    h = hashlib.sha256()
    for directory in ("agrimoe", "scripts"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            h.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    return h.hexdigest()


def verify_seal(folder, name, expected=None):
    seal = d.read(folder / name)
    d.require(bool(seal), "Empty seal")
    d.require(expected is None or set(seal) == expected, "Seal members differ")
    for relative, sha in seal.items():
        path = Path(relative)
        d.require(not path.is_absolute() and ".." not in path.parts, "Seal path escape")
        d.require(d.digest(folder / relative) == sha, "Evidence drift")
    return seal


def selected_metadata(metadata, shard):
    return [m for m in metadata if m["task"] in TASK_GROUPS[str(shard)]]


def donor_plan(metadata):
    """Task-local bijective rotation; sample identity and visual hashes only."""
    donors = {}
    for task in range(6):
        rows = sorted((m for m in metadata if m["task"] == task), key=lambda m: m["sample_id"])
        d.require(len(rows) > 1, "Empty/degenerate task shard")
        shift = next(
            (
                s
                for s in range(1, len(rows))
                if all(
                    r["visual_sha256"] != rows[(i + s) % len(rows)]["visual_sha256"]
                    for i, r in enumerate(rows)
                )
            ),
            None,
        )
        d.require(shift is not None, "No label-blind visual derangement")
        donors.update(
            {r["position"]: rows[(i + shift) % len(rows)]["position"] for i, r in enumerate(rows)}
        )
    return donors


def condition_sample(sample, donor, condition):
    import torch

    d.require(condition in CONDITIONS, "Unknown condition")
    if condition == "correct":
        return sample
    stage = sample.stage2
    if condition == "zero_visual":
        return dataclasses.replace(
            sample,
            stage2=dataclasses.replace(stage, visual_tokens=torch.zeros_like(stage.visual_tokens)),
        )
    # Donor answers/semantics/text never enter receiver conditioning.
    source = donor.stage2
    stage = dataclasses.replace(
        stage,
        visual_tokens=source.visual_tokens,
        modality_ids=source.modality_ids,
        token_type_ids=source.token_type_ids,
        token_wavelengths=source.token_wavelengths,
    )
    return dataclasses.replace(sample, stage2=stage)


def inputs(c):
    from scripts import agrimoe_lora_scale_data_v1 as data
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha

    validate(c)
    balance = d.read(d.checked(ROOT, c["balance_registration"]))
    source, record, _, _, dev, refs = data.base_inputs(balance)
    run = Path(c["completed_run"])
    audit = d.read(d.checked(ROOT, c["completed_audit"]))
    d.require(
        audit["status"] == "CPU_AUDIT_PASS"
        and audit["measurement_seal_sha256"] == d.digest(run / "measurement_seal.json"),
        "Completed audited source required",
    )
    verify_seal(run, "measurement_seal.json")
    verify_seal(run / "control", "measurement_seal.json")
    d.checked(ROOT, c["tokenizer_registration"])
    d.require(
        d.digest(run / "control/final.pt") == c["parent_bank"]["sha256"]
        and Path(c["parent_bank"]["path"]) == run / "control/final.pt",
        "Fixed 13:87 parent",
    )
    expected = d.read(run / "control/final_predictions.json")
    d.require(
        [r["sample_id"] for r in expected] == [r["sample_id"] for r in refs],
        "Expected replay identities",
    )
    metadata = [
        {
            "position": i,
            "sample_id": r["sample_id"],
            "task": int(r["task_category"]),
            "visual_sha256": visual_sha(dev[i]),
        }
        for i, r in enumerate(refs)
        if r["dataset"] == "plantexpertvqa"
    ]
    d.require(
        len(metadata) == 1157 and len({m["sample_id"] for m in metadata}) == 1157,
        "Complete Plant cohort",
    )
    d.require(
        all(int(dev[m["position"]].stage2.semantics.task_id) == m["task"] for m in metadata),
        "Task mapping",
    )
    return source, record, balance, dev, refs, expected, metadata, donor_plan(metadata)


def authorize(c, path):
    validate(c, True)
    plan_path = Path(c["controller_plan"])
    control = Path(c["controller_root"])
    d.require(plan_path.parent == control / "plans", "Control plan path")
    plan = d.read(plan_path)
    d.require(
        plan["execution_enabled"] is True
        and plan["approved_by_user"] is True
        and plan["runtime_registration_sha256"] == d.digest(path),
        "Control authorization",
    )
    d.require(
        str(plan_path.relative_to(control))
        in d.read(control / "workflow.json")["approved_run_plans"],
        "Unapproved run plan",
    )
    exact(plan["budget"], BUDGET, "Control budget")
    exact(plan["resource"], RESOURCE, "Control resource")
    exact(plan["scope"], SCOPE, "Control scope")


def worker(c, path, task):
    import torch

    from scripts import agrimoe_replay_evidence_v2 as evidence
    from scripts.agrimoe_deterministic_update_v1 import strict_determinism
    from scripts.agrimoe_training_targets_v1 import training_batch
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.train_agrimoe_direct_residual_formal_v1 import _ce_loss
    from scripts.train_agrimoe_mean_residual_v1 import Requests
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    authorize(c, path)
    out = validate(c, True) / str(task)
    d.require(os.environ.get("AGRIMOE_PLANT_WORKER") == str(out), "Controller required")
    fd = int(os.environ.get("AGRIMOE_PLANT_LEASE", "-1"))
    a, b = os.fstat(fd), (out.parent / "launcher.lock").stat()
    d.require((a.st_dev, a.st_ino) == (b.st_dev, b.st_ino), "Inherited lease")
    d.require(d.read(out.parent / "registration.json") == c, "Worker registration drift")
    check_gpu_resource(
        {
            "gpu_uuid": GPU_UUIDS[str(task)],
            "min_free_bytes": RESOURCE["minimum_free_bytes"],
            "require_no_compute_apps": True,
        }
    )
    props = torch.cuda.get_device_properties(0)
    d.require(
        torch.cuda.device_count() == 1 and normalized_uuid(props.uuid) == GPU_UUIDS[str(task)],
        "Actual GPU binding",
    )
    torch.cuda.set_per_process_memory_fraction(RESOURCE["allocator_cap_bytes"] / props.total_memory)
    torch.set_num_threads(1)
    with strict_determinism():
        source, record, balance, dev, refs, expected, metadata, donors = inputs(c)
        selected = selected_metadata(metadata, task)
        model, collator, crop, blind = d.load_model(source, record, Path(balance["asset_root"]))
        bank = torch.load(d.checked(ROOT, c["parent_bank"]), map_location="cpu", weights_only=True)[
            "trainable_model"
        ]
        d.restore_bank(model, bank)
        del bank
        initial = fingerprint(model.state_dict())
        controls = runtime_contract(model)
        previous = d.read(Path(c["completed_run"]) / "control/final_runtime.json")
        d.require(
            initial == previous["after_model"] and controls == previous["after_controls"],
            "Exact trained parent and controls",
        )
        all_rows = {}
        with Requests(model, out / "partial_requests.json") as observed:
            for condition in CONDITIONS:
                rows = []
                for m in selected:
                    i = m["position"]
                    sample = condition_sample(dev[i], dev[donors[i]], condition)
                    batch = collator(crop.base.blind([sample])).to("cuda:0")
                    blind.assert_label_blind(batch)
                    d.require(
                        batch.answers == ("__INFERENCE_ONLY__",)
                        and torch.equal(
                            batch.stage2.visual_tokens[0].cpu(), sample.stage2.visual_tokens
                        ),
                        "Actual label-blind visual input",
                    )
                    seed_everything(20261052)
                    crop.mode_guard(model)
                    observed.begin("gen", str(task), condition, i)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = model.generate(batch, min_new_tokens=1, max_new_tokens=96)
                    observed.end()
                    d.require(len(pred) == 1 and isinstance(pred[0], str), "Prediction shape")
                    if condition == "correct":
                        d.require(
                            pred[0] == expected[i]["prediction"], "Correct-image replay mismatch"
                        )
                    target_batch = training_batch([sample], collator).to("cuda:0")
                    d.require(
                        batch.questions == target_batch.questions
                        and torch.equal(
                            batch.stage2.visual_tokens, target_batch.stage2.visual_tokens
                        ),
                        "NLL prompt/visual differs from generation",
                    )
                    observed.begin("probe", str(task), condition, i)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        loss, info = _ce_loss(model, target_batch, (sample.answer,))
                    observed.end()
                    d.require(math.isfinite(info["ce"]) and info["ce"] >= 0, "Nonfinite NLL")
                    rows.append(
                        {
                            "sample_id": m["sample_id"],
                            "position": i,
                            "prediction": pred[0],
                            "ce": info["ce"],
                            "target_tokens": len(info["answer_token_ids"][0]),
                            "target_ids_sha256": d.prompt_hash(
                                json.dumps(info["answer_token_ids"][0])
                            ),
                            "prompt_sha256": d.prompt_hash(batch.questions[0]),
                            "visual_sha256": hashlib.sha256(
                                batch.stage2.visual_tokens[0].cpu().numpy().tobytes()
                            ).hexdigest(),
                            "generation_inputs_sha256": fingerprint(
                                {
                                    "visual": batch.stage2.visual_tokens,
                                    "modalities": batch.stage2.modality_ids,
                                    "mask": batch.stage2.visual_mask,
                                }
                            ),
                            "donor_position": donors[i] if condition == "wrong_visual" else i,
                        }
                    )
                    if len(rows) % 25 == 0:
                        from agrimoe.data.stage4_cache import atomic_write_json

                        atomic_write_json(
                            out / "progress.json",
                            {
                                "condition": condition,
                                "completed": len(rows),
                                "total": len(selected),
                            },
                        )
                        atomic_write_json(out / "partial_request_trace.json", observed.records)
                durable_json(out / (condition + ".json"), rows)
                all_rows[condition] = rows
                d.require(
                    fingerprint(model.state_dict()) == initial
                    and runtime_contract(model) == controls,
                    "Frozen model or runtime mutated",
                )
                if condition == "correct":
                    durable_json(
                        out / "baseline_seal.json", {"correct.json": d.digest(out / "correct.json")}
                    )
                    while not (out.parent / "baseline_barrier.json").exists():
                        time.sleep(0.2)
            evidence.durable_json(out / "request_trace.json", observed.records)
        durable_json(
            out / "runtime.json",
            {
                "before_model": initial,
                "after_model": fingerprint(model.state_dict()),
                "before_controls": controls,
                "after_controls": runtime_contract(model),
                "execution": evidence.execution_snapshot(),
                "task": task,
                "count": len(selected),
            },
        )
        names = [x + ".json" for x in CONDITIONS] + [
            "request_trace.json",
            "runtime.json",
            "baseline_seal.json",
        ]
        durable_json(out / "measurement_seal.json", {n: d.digest(out / n) for n in names})


def trace_check(rows, positions, task):
    expected = [
        (condition, i, kind)
        for condition in CONDITIONS
        for i in positions
        for kind in ("gen", "probe")
    ]
    d.require(len(rows) == len(expected), "Trace request count")
    for row, (condition, position, kind) in zip(rows, expected):
        d.require(
            row["kind"] == kind
            and row["arm"] == str(task)
            and row["condition"] == condition
            and row["position"] == position
            and type(row["stage2"]) is int
            and row["stage2"] == 1,
            "Trace identity",
        )
        d.require(
            type(row["lm"]) is int and (1 <= row["lm"] <= 96 if kind == "gen" else row["lm"] == 1),
            "Trace LM budget",
        )


def summarize(refs, predictions):
    from agrimoe.evaluation.formal_vlm import score_prediction_rows

    result = {}
    for condition in CONDITIONS:
        rows = predictions[condition]
        d.require(
            [r["sample_id"] for r in rows] == [r["sample_id"] for r in refs], "Summary identities"
        )
        d.require(
            rows and all(math.isfinite(r["ce"]) and r["ce"] >= 0 for r in rows), "Summary NLL"
        )
        scores = score_prediction_rows(
            [{**ref, "prediction": row["prediction"]} for ref, row in zip(refs, rows)]
        )
        scores.pop("per_sample")
        by_task = {}
        for task in sorted({r["task_category"] for r in refs}):
            values = [r["ce"] for ref, r in zip(refs, rows) if ref["task_category"] == task]
            by_task[str(task)] = sum(values) / len(values)
        result[condition] = {
            "scores": scores,
            "sample_mean_answer_nll": sum(r["ce"] for r in rows) / len(rows),
            "sample_mean_answer_nll_by_task": by_task,
        }
    return result


def audit(c, out):
    d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU audit visibility")
    validate(c)
    d.require(not (out / "failure.json").exists(), "Failed run cannot be scored")
    exact(d.read(out / "registration.json"), c, "Audit registration")
    verify_seal(out, "measurement_seal.json", RUN_MEMBERS)
    _, _, _, dev, refs, expected, metadata, donors = inputs(c)
    from transformers import AutoTokenizer

    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.train_agrimoe_content_replay_sft_v3 import require_strict_snapshot

    tc = d.read(d.checked(ROOT, c["tokenizer_registration"]))
    for spec in tc["tokenizer_files"].values():
        d.checked(ROOT, spec)
    tokenizer = AutoTokenizer.from_pretrained(tc["tokenizer_dir"], local_files_only=True)
    original_runtime = d.read(Path(c["completed_run"]) / "control/final_runtime.json")
    provenance = d.read(out / "provenance.json")
    d.require(provenance["source_sha256"] == source_sha(), "Audit source drift")
    collected = {x: [] for x in CONDITIONS}
    fingerprints, lm_count, teacher_count = set(), 0, 0
    for task in range(len(GPU_UUIDS)):
        folder = out / str(task)
        verify_seal(folder, "measurement_seal.json", SHARD_MEMBERS)
        receipt = d.read(folder / "receipt.json")
        d.require(
            receipt["exit_code"] == 0 and 0 <= receipt["elapsed_seconds"] <= 7200,
            "Successful receipt",
        )
        selected = selected_metadata(metadata, task)
        positions = [m["position"] for m in selected]
        runtime = d.read(folder / "runtime.json")
        d.require(
            runtime["before_model"] == runtime["after_model"]
            and runtime["before_controls"] == runtime["after_controls"]
            and runtime["execution"]["deterministic_algorithms"] is True
            and runtime["execution"]["deterministic_warn_only"] is False,
            "Frozen strict runtime",
        )
        fingerprints.add(runtime["before_model"])
        d.require(
            runtime["before_controls"] == original_runtime["after_controls"], "Original controls"
        )
        require_strict_snapshot(runtime["execution"])
        trace = d.read(folder / "request_trace.json")
        trace_check(trace, positions, task)
        lm_count += sum(x["lm"] for x in trace if x["kind"] == "gen")
        teacher_count += sum(x["lm"] for x in trace if x["kind"] == "probe")
        correct = d.read(folder / "correct.json")
        for condition in CONDITIONS:
            rows = d.read(folder / (condition + ".json"))
            d.require([r["position"] for r in rows] == positions, "Shard order")
            for row, m, baseline in zip(rows, selected, correct):
                i = m["position"]
                changed = condition_sample(dev[i], dev[donors[i]], condition)
                ids = tokenizer.encode(
                    dev[i].answer, add_special_tokens=False, truncation=True, max_length=256
                ) + [tokenizer.eos_token_id]
                d.require(
                    row["sample_id"] == m["sample_id"]
                    and row["donor_position"] == (donors[i] if condition == "wrong_visual" else i)
                    and row["visual_sha256"]
                    == hashlib.sha256(changed.stage2.visual_tokens.numpy().tobytes()).hexdigest()
                    and row["prompt_sha256"] == baseline["prompt_sha256"]
                    and row["prompt_sha256"]
                    == d.prompt_hash(sanitize_sample(dev[i], format_question=True).question)
                    and row["target_ids_sha256"] == d.prompt_hash(json.dumps(ids))
                    and row["target_tokens"] == len(ids)
                    and row["target_tokens"] == baseline["target_tokens"]
                    and type(row["target_tokens"]) is int
                    and row["target_tokens"] > 0
                    and math.isfinite(row["ce"])
                    and row["ce"] >= 0,
                    "Measurement identity/content",
                )
                if condition == "correct":
                    d.require(row["prediction"] == expected[i]["prediction"], "Exact replay audit")
            collected[condition].extend(rows)
    d.require(
        fingerprints == {original_runtime["after_model"]}
        and teacher_count == 3471
        and lm_count <= 333216,
        "Joint budget/parent",
    )
    for rows in collected.values():
        rows.sort(key=lambda x: x["position"])
    plant_refs = [refs[m["position"]] for m in metadata]
    scores = summarize(plant_refs, collected)
    result = {
        "status": "CPU_AUDIT_PASS",
        "experiment_id": TRIAL,
        "metrics": scores,
        "optimizer_updates": 0,
        "generation_requests": 3471,
        "teacher_lm_forwards": teacher_count,
        "generation_lm_forwards": lm_count,
        "stage2_forwards": 6942,
        "measurement_seal_sha256": d.digest(out / "measurement_seal.json"),
        "limitations": (
            "Consumed Development; CPU evidence audit, not GPU replay or independent confirmation; "
            "no automatic training."
        ),
    }
    durable_json(out / "audit_summary.json", result)
    return result


def stop_owned(processes):
    for proc in processes:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 5
    for proc in processes:
        if proc.poll() is None:
            try:
                proc.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


def launch(c, path):
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    authorize(c, path)
    d.require(
        subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True) == "",
        "Commit/review run source and registration first",
    )
    inputs(c)
    for uuid in GPU_UUIDS.values():
        check_gpu_resource(
            {
                "gpu_uuid": uuid,
                "min_free_bytes": RESOURCE["minimum_free_bytes"],
                "require_no_compute_apps": True,
            }
        )
    out = validate(c, True)
    out.parent.mkdir(exist_ok=True)
    out.mkdir()
    durable_json(out / "registration.json", c)
    durable_json(
        out / "provenance.json",
        {
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "source_sha256": source_sha(),
            "config_sha256": d.digest(path),
            "controller_plan_sha256": d.digest(c["controller_plan"]),
            "controller_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=c["controller_root"], text=True
            ).strip(),
        },
    )
    processes, logs, starts = [], [], []
    started = time.monotonic()
    old_handlers = {}

    def interrupted(signum, frame):
        raise RuntimeError("Controller interrupted")

    for sig in (signal.SIGTERM, signal.SIGINT):
        old_handlers[sig] = signal.signal(sig, interrupted)
    try:
        with (out / "launcher.lock").open("x") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for task in range(len(GPU_UUIDS)):
                folder = out / str(task)
                folder.mkdir()
                log = (folder / "worker.log").open("x")
                logs.append(log)
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": GPU_UUIDS[str(task)],
                    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "AGRIMOE_PLANT_WORKER": str(folder),
                    "AGRIMOE_PLANT_LEASE": str(lock.fileno()),
                }
                starts.append(time.monotonic())
                processes.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            __name__
                            if __name__ != "__main__"
                            else "scripts.agrimoe_plant_visual_probe_v1",
                            "--mode",
                            "worker",
                            "--config",
                            str(path),
                            "--task",
                            str(task),
                        ],
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        pass_fds=(lock.fileno(),),
                    )
                )
            finished = set()
            barrier = False
            while len(finished) < len(GPU_UUIDS):
                d.require(time.monotonic() - started < 7200, "Controller wall budget exhausted")
                for task, proc in enumerate(processes):
                    code = proc.poll()
                    if code is not None and task not in finished:
                        durable_json(
                            out / str(task) / "receipt.json",
                            {
                                "exit_code": code,
                                "elapsed_seconds": time.monotonic() - starts[task],
                                "gpu_uuid": GPU_UUIDS[str(task)],
                            },
                        )
                        finished.add(task)
                        d.require(code == 0, "Worker failed; zero retries")
                        d.require(
                            (out / str(task) / "measurement_seal.json").is_file(),
                            "Successful worker missing measurement seal",
                        )
                if not barrier and all(
                    (out / str(t) / "baseline_seal.json").exists() for t in range(len(GPU_UUIDS))
                ):
                    for task in range(len(GPU_UUIDS)):
                        verify_seal(out / str(task), "baseline_seal.json")
                    durable_json(
                        out / "baseline_barrier.json", {"all_shard_correct_replays_passed": True}
                    )
                    barrier = True
                time.sleep(0.2)
    except BaseException as exc:
        stop_owned(processes)
        durable_json(
            out / "failure.json",
            {
                "error_type": type(exc).__name__,
                "exit_codes": [p.poll() for p in processes],
                "elapsed_seconds": time.monotonic() - started,
                "automatic_retry": False,
                "valid_performance_metrics": False,
            },
        )
        raise
    finally:
        for log in logs:
            log.close()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    names = ["registration.json", "provenance.json", "baseline_barrier.json"] + [
        str(t) + "/" + n
        for t in range(len(GPU_UUIDS))
        for n in ("measurement_seal.json", "receipt.json")
    ]
    durable_json(out / "measurement_seal.json", {name: d.digest(out / name) for name in names})
    try:
        audit(c, out)
    except BaseException as exc:
        durable_json(
            out / "audit_failure.json",
            {"error_type": type(exc).__name__, "valid_performance_metrics": False},
        )
        raise


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--mode", choices=("preflight", "run", "worker", "audit"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task", type=int, choices=range(len(GPU_UUIDS)))
    args = parser.parse_args()
    c = d.read(args.config)
    if args.mode == "preflight":
        *_, metadata, _ = inputs(c)
        import torch

        d.require(not torch.cuda.is_initialized(), "CPU preflight initialized CUDA")
        print(
            json.dumps(
                {
                    "status": "CPU_PREFLIGHT_PASS",
                    "rows": len(metadata),
                    "task_counts": {
                        str(t): sum(m["task"] == t for m in metadata) for t in range(6)
                    },
                    "shards": {
                        str(t): len(selected_metadata(metadata, t)) for t in range(len(GPU_UUIDS))
                    },
                    "source_sha256": source_sha(),
                    "execution_enabled": c["execution_enabled"],
                    "cuda_initialized": False,
                }
            )
        )
    elif args.mode == "run":
        launch(c, args.config)
    elif args.mode == "worker":
        d.require(args.task is not None, "Task shard required")
        worker(c, args.config, args.task)
    else:
        audit(c, validate(c))


if __name__ == "__main__":
    main()
