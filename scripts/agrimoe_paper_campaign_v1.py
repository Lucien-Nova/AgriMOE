"""Bounded fixed-weight paper evaluation queue, with immutable per-job evidence."""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

from scripts import compare_agrimoe_short_decode_v1 as d
from scripts.agrimoe_replay_evidence_v2 import durable_json

ROOT = Path(__file__).resolve().parents[1]
TRIAL = "agrimoe_paper_final_20261117_v1"
MODEL_SHA = "89b9ed76e4d87aaf0652762f3f7c41fc81236c8629a13abeaabc950b940a6f2e"
CACHE_SHA = "d4be117328a4d19a70fa6ed8255a421b6fed394fe08c76edb3a0e03ca7fa0fe0"
CONDITIONS = (
    "correct",
    "zero_visual",
    "wrong_visual",
    "no_prefix",
    "no_residual",
    "dense_only",
    "mask0",
    "mask1",
    "mask2",
    "mask3",
    "random_router",
    "fixed_pair",
    "swap01",
    "feature_noise",
    "feature_mask",
)
COUNTS = {
    "CDDM": 1168,
    "PlantExpertVQA": 108865,
    "EarthVQA": 55893,
    "AgMMU": 768,
    "AgroMind": 22049,
}
GPU_UUIDS = [
    "GPU-cda6fe81-63da-c256-362d-226bd355b6e1",
    "GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25",
    "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0",
    "GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75",
    "GPU-a680361b-b871-e0f3-0e03-2e317749d1b6",
    "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82",
    "GPU-fea86bbe-0cbb-b012-7030-805976d5eb9a",
    "GPU-1de8deba-8f38-86a3-1300-f9fbf0d5527b",
]
GENERATION = {"min_new_tokens": 1, "max_new_tokens": 96, "batch_size": 1, "do_sample": False}
BUDGET = {
    "generation_requests": 188743 + 2283 * len(CONDITIONS) + 392,
    "generation_lm_forwards_max": (188743 + 2283 * len(CONDITIONS) + 392) * 96,
    "optimizer_updates": 0,
    "backward_calls": 0,
    "automatic_retries": 0,
    "max_concurrent_jobs": 3,
    "seconds_per_job": 172800,
    "campaign_seconds": 1209600,
    "total_gpu_seconds": 1440000,
}
RESOURCE = {
    "gpu_pool": GPU_UUIDS,
    "allocator_cap_bytes": 20 * 1024**3,
    "minimum_free_bytes": 24000 * 1024**2,
    "require_no_compute_apps": True,
}
SCOPE = {
    "retained_test": COUNTS,
    "development": 2283,
    "parameter_updates": 0,
    "external_model_generations": 0,
    "independent_confirmation": False,
    "native_private_access": False,
    "automatic_next_stage_training": False,
}


def identity(record):
    return tuple(str(record[k]) for k in ("dataset", "split", "question_id"))


def validate(c, ready=False, *, protocol=None):
    if protocol is None and c.get("experiment_id") in {"agrimoe_four_dataset_ablation_20261201_v1", "agrimoe_four_dataset_ablation_20261201_v2", "agrimoe_four_dataset_ablation_20261202_v3", "agrimoe_four_dataset_ablation_20261202_v4", "agrimoe_four_dataset_ablation_20261202_v5", "agrimoe_four_dataset_ablation_20261202_v6", "agrimoe_agromind_prefix_recheck_20261203_v1"}:
        from scripts import agrimoe_four_dataset_ablation_v1 as ablation

        return ablation.validate(c, ready)
    if protocol is None and c.get("experiment_id") == "agrimoe_paper_final_20261127_v9":
        from scripts import agrimoe_paper_campaign_v9 as recovery

        return recovery.validate(c, ready)
    if protocol is None and c.get("experiment_id") == "agrimoe_paper_final_20261127_v8":
        from scripts import agrimoe_paper_campaign_v8 as recovery

        return recovery.validate(c, ready)
    if protocol is None and c.get("experiment_id") == "agrimoe_paper_final_20261126_v7":
        from scripts import agrimoe_paper_campaign_v7 as recovery

        return recovery.validate(c, ready)
    if protocol is None and c.get("experiment_id") == "agrimoe_paper_final_20261126_v6":
        from scripts import agrimoe_paper_campaign_v6 as recovery

        return recovery.validate(c, ready)
    if protocol is None and c.get("experiment_id") == "agrimoe_paper_final_20261118_v2":
        from scripts import agrimoe_paper_campaign_v2 as recovery

        return recovery.validate(c, ready)
    if protocol is None and c.get("experiment_id") == "agrimoe_paper_final_20261121_v3":
        from scripts import agrimoe_paper_campaign_v3 as recovery

        return recovery.validate(c, ready)
    if protocol is None and c.get("experiment_id") == "agrimoe_paper_final_20261121_v4":
        from scripts import agrimoe_paper_campaign_v3 as recovery

        return recovery.validate(c, ready)
    if protocol is None and c.get("experiment_id") == "agrimoe_paper_final_20261121_v5":
        from scripts import agrimoe_paper_campaign_v3 as recovery

        return recovery.validate(c, ready)
    protocol = protocol or sys.modules[__name__]
    from scripts.agrimoe_plant_visual_probe_v2 import exact

    trial = c["experiment_id"] if hasattr(protocol, "TRIALS") else protocol.TRIAL
    for k, v in {
        "schema": "agrimoe.paper_campaign.v1",
        "experiment_id": trial,
        "output_dir": "outputs/" + trial,
        "generation": GENERATION,
        "budget": protocol.BUDGET,
        "resource": getattr(protocol, "RESOURCE", RESOURCE),
        "scope": getattr(protocol, "SCOPE", SCOPE),
        "conditions": list(CONDITIONS),
    }.items():
        exact(c[k], v, k)
    frozen = d.read(d.checked(ROOT, c["model_freeze"]))
    d.require(
        frozen["checkpoint"]["sha256"] == MODEL_SHA
        and frozen["status"] == "FROZEN_BEFORE_TEST_CACHE_ACCESS",
        "Pre-Test fixed checkpoint selection required",
    )
    d.require(c["test_cache"]["sha256"] == CACHE_SHA, "Original full retained cache")
    if ready:
        d.require(
            c["approved_by_user"] is True
            and c["execution_enabled"] is True
            and bool(c["authorization_reference"])
            and d.sha(c["source_tree_sha256"])
            and c["prepared"] is not None,
            "Committed authorized campaign required",
        )
    return ROOT / c["output_dir"]


def plan_jobs(test_count=188743, dev_count=2283):
    d.require(test_count == 188743 and dev_count == 2283, "Complete registered cohorts")
    baseline = {
        "id": "dev_correct",
        "partition": "dev",
        "condition": "correct",
        "indices": list(range(dev_count)),
    }
    tests = [
        {
            "id": f"test_{i:02d}",
            "partition": "test",
            "condition": "correct",
            "indices": list(range(i * test_count // 48, (i + 1) * test_count // 48)),
        }
        for i in range(48)
    ]
    probes = [
        {
            "id": "dev_" + cond,
            "partition": "dev",
            "condition": cond,
            "indices": list(range(dev_count)),
        }
        for cond in CONDITIONS[1:]
    ]
    # Fixed task/source stratification of the benchmark is completed during preparation.
    jobs = [
        baseline,
        {"id": "efficiency", "partition": "dev", "condition": "correct", "indices": []},
    ]
    for i, job in enumerate(tests):
        jobs.append(job)
        if i % 3 == 2 and probes:
            jobs.append(probes.pop(0))
    jobs.extend(probes)
    return jobs


def donor_plan(metadata):
    groups = defaultdict(list)
    for i, r in enumerate(metadata):
        groups[(r["dataset"], r["task"])].append(i)
    donors = {}
    for positions in groups.values():
        positions.sort(key=lambda i: metadata[i]["sample_id"])
        for offset in range(1, len(positions)):
            proposed = {
                p: positions[(j + offset) % len(positions)] for j, p in enumerate(positions)
            }
            if all(
                metadata[p]["visual_sha256"] != metadata[q]["visual_sha256"]
                for p, q in proposed.items()
            ):
                donors.update(proposed)
                break
        else:
            raise ValueError("No answer-independent same-task visual derangement")
    return donors


def benchmark_indices(metadata):
    from scripts.agrimoe_lora_balance_v1 import quotas

    groups = defaultdict(list)
    for i, r in enumerate(metadata):
        groups[(r["dataset"], r["task"])].append(i)
    wanted = quotas({k: len(v) for k, v in groups.items()}, 128)
    selected = []
    for key, positions in sorted(groups.items()):
        selected.extend(
            sorted(
                positions,
                key=lambda i: hashlib.sha256(
                    ("20261117/" + metadata[i]["sample_id"]).encode()
                ).hexdigest(),
            )[: wanted[key]]
        )
    d.require(len(selected) == len(set(selected)) == 128, "Fixed benchmark cohort")
    return selected[:8] + selected * 3


def prepare(c, directory):
    import torch

    from agrimoe.data.mmap_cache import load_private_mmap_cache
    from scripts import agrimoe_lora_scale_data_v1 as data
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha

    validate(c)
    d.require(not directory.exists(), "No prepared-data overwrite")
    frozen = d.read(d.checked(ROOT, c["model_freeze"]))
    d.checked(ROOT, frozen["checkpoint"])
    audit = d.read(d.checked(ROOT, frozen["source_audit"]))
    d.require(
        audit["status"] == "CPU_AUDIT_PASS" and audit["registered_checks_pass"] is True,
        "Eligible completed recipe",
    )
    balance = d.read(d.checked(ROOT, frozen["source_registration"]))
    _, _, _, _, dev, refs = data.base_inputs(balance)
    ca = d.read(d.checked(ROOT, c["test_cache_audit"]))
    d.require(
        ca["status"] == "PASS" and ca["cache_sha256"] == CACHE_SHA and ca["record_count"] == 188743,
        "Original retained cache audit",
    )
    cached = load_private_mmap_cache(d.checked(ROOT, c["test_cache"]))
    d.require(
        len(cached["samples"]) == len(cached["records"]) == 188743
        and Counter(r["dataset"] for r in cached["records"]) == COUNTS,
        "Complete five-dataset cohort",
    )
    d.require(
        len({identity(r) for r in cached["records"]}) == 188743,
        "Unique compound dataset/split/question identities",
    )
    metadata = {}
    for partition, samples, records in (
        ("test", cached["samples"], cached["records"]),
        ("dev", dev, refs),
    ):
        metadata[partition] = [
            {
                "sample_id": s.stage2.sample_id,
                "dataset": r["dataset"],
                "task": int(s.stage2.semantics.task_id),
                "visual_sha256": visual_sha(s),
                "shape": list(s.stage2.visual_tokens.shape),
                "prompt_sha256": d.prompt_hash(
                    sanitize_sample(s, format_question=partition == "dev").question
                ),
            }
            for s, r in zip(samples, records)
        ]
    ready_path = d.checked(ROOT, balance["prepared_data"])
    expected_ready = d.read(ready_path)
    expected_path = ready_path.parent / "generation_inputs.json"
    d.require(
        d.digest(expected_path) == expected_ready["evidence"]["generation_inputs.json"],
        "Parent Development input seal",
    )
    expected_inputs = d.read(expected_path)
    d.require(
        [{k: m[k] for k in ("visual_sha256", "prompt_sha256")} for m in metadata["dev"]]
        == expected_inputs,
        "Parent Development prompts/visual inputs unchanged",
    )
    donors = donor_plan(metadata["dev"])
    jobs = plan_jobs()
    jobs[1]["indices"] = benchmark_indices(metadata["dev"])
    d.require(sum(len(j["indices"]) for j in jobs) == BUDGET["generation_requests"], "Exact budget")
    directory.mkdir(parents=True)
    torch.save({"samples": dev, "references": refs}, directory / "private_dev.pt")
    for name, value in (("metadata.json", metadata), ("donors.json", donors), ("jobs.json", jobs)):
        durable_json(directory / name, value)
    ready = {
        "status": "CPU_PREPARE_PASS",
        "model_freeze_sha256": c["model_freeze"]["sha256"],
        "test_cache_sha256": CACHE_SHA,
        "test_counts": COUNTS,
        "job_count": len(jobs),
        "generation_requests": BUDGET["generation_requests"],
        "model_calls": 0,
        "cuda_initialized": torch.cuda.is_initialized(),
        "evidence": {
            n: d.digest(directory / n)
            for n in ("private_dev.pt", "metadata.json", "donors.json", "jobs.json")
        },
    }
    d.require(not ready["cuda_initialized"], "CPU preparation only")
    durable_json(directory / "ready.json", ready)
    print(
        json.dumps(
            {
                k: ready[k]
                for k in (
                    "status",
                    "job_count",
                    "generation_requests",
                    "model_calls",
                    "cuda_initialized",
                )
            }
        ),
        flush=True,
    )


def prepared(c):
    if c.get("experiment_id") in {"agrimoe_four_dataset_ablation_20261201_v1", "agrimoe_four_dataset_ablation_20261201_v2", "agrimoe_four_dataset_ablation_20261202_v3", "agrimoe_four_dataset_ablation_20261202_v4", "agrimoe_four_dataset_ablation_20261202_v5", "agrimoe_four_dataset_ablation_20261202_v6", "agrimoe_agromind_prefix_recheck_20261203_v1"}:
        from scripts import agrimoe_four_dataset_ablation_v1 as ablation

        directory, jobs, _, _ = ablation.inputs(c)
        return directory, jobs
    p = d.checked(ROOT, c["prepared"])
    r = d.read(p)
    d.require(
        r["status"] == "CPU_PREPARE_PASS"
        and r["model_freeze_sha256"] == c["model_freeze"]["sha256"]
        and r["generation_requests"] == BUDGET["generation_requests"],
        "Prepared contract",
    )
    d.require(
        set(r["evidence"]) == {"private_dev.pt", "metadata.json", "donors.json", "jobs.json"},
        "Complete preparation evidence",
    )
    for name, h in r["evidence"].items():
        d.require(d.digest(p.parent / name) == h, "Prepared evidence drift")
    jobs = d.read(p.parent / "jobs.json")
    expected = plan_jobs()
    expected[1]["indices"] = benchmark_indices(d.read(p.parent / "metadata.json")["dev"])
    d.require(jobs == expected, "Fixed complete job ledger")
    return p.parent, jobs


def job_for(jobs, job_id):
    d.require(sum(j["id"] == job_id for j in jobs) == 1, "Unique registered job")
    return next(j for j in jobs if j["id"] == job_id)


@contextmanager
def intervention(model, condition):
    from contextlib import nullcontext

    with ExitStack() as stack:
        if condition == "no_prefix":
            stack.enter_context(model.without_visual_prefix())
        elif condition == "no_residual":
            handle = model.cached_visual_prefix_residual.register_forward_hook(
                lambda module, args, output: args[0]
            )
            stack.callback(handle.remove)
        elif condition == "dense_only" or condition.startswith("mask"):
            indices = set(range(4)) if condition == "dense_only" else {int(condition[-1])}
            stack.enter_context(model.moe_controller.zero_specialist_routes(indices))
        elif condition == "random_router":
            stack.enter_context(model.moe_controller.random_routing())
        elif condition == "fixed_pair":
            stack.enter_context(model.moe_controller.force_specialist_pair(0, 1))
        elif condition == "swap01":
            for layer in model.moe_controller.layers:
                first, second = layer.specialists[0], layer.specialists[1]
                layer.specialists[0], layer.specialists[1] = second, first

                def restore(layer=layer, first=first, second=second):
                    layer.specialists[0], layer.specialists[1] = first, second

                stack.callback(restore)
        else:
            stack.enter_context(nullcontext())
        yield


def donor_index(donors, index):
    """Retained ablations use integer keys; historical JSON maps use strings."""
    return int(donors[index] if index in donors else donors[str(index)])


def transform(sample, condition, donor=None, index=0):
    import torch

    stage = sample.stage2
    if condition == "zero_visual":
        visual = torch.zeros_like(stage.visual_tokens)
    elif condition == "wrong_visual":
        d.require(donor is not None, "Visual donor required")
        source = donor.stage2
        return dataclasses.replace(
            sample,
            stage2=dataclasses.replace(
                stage,
                visual_tokens=source.visual_tokens,
                modality_ids=source.modality_ids,
                token_type_ids=source.token_type_ids,
                token_wavelengths=source.token_wavelengths,
            ),
        )
    elif condition == "feature_noise":
        generator = torch.Generator(device="cpu").manual_seed(20261117 + index)
        x = stage.visual_tokens.float()
        noise = torch.randn(x.shape, generator=generator) * x.std(unbiased=False) * 0.1
        visual = (x + noise).to(stage.visual_tokens.dtype)
    elif condition == "feature_mask":
        visual = stage.visual_tokens.clone()
        generator = torch.Generator(device="cpu").manual_seed(20261117 + index)
        mask = torch.rand(visual.shape[0], generator=generator) < 0.25
        visual[mask] = 0
    else:
        return sample
    return dataclasses.replace(sample, stage2=dataclasses.replace(stage, visual_tokens=visual))


def plain_controls(model):
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract

    return {
        "runtime": runtime_contract(model),
        "prefix_suppressed": model._suppress_visual_prefix,
        "routers": [
            {
                "zeroed": sorted(layer.router.zeroed_specialists),
                "disabled": sorted(layer.router.disabled_specialists),
                "random": layer.router.force_random,
                "forced": layer.router.forced_specialists,
            }
            for layer in model.moe_controller.layers
        ],
    }


@contextmanager
def lm_timing(model, enabled, *, event_factory=None):
    events = []
    if not enabled:
        yield events
        return
    import torch

    event_factory = event_factory or torch.cuda.Event
    depth = 0

    def begin(module, args):
        nonlocal depth
        if depth == 0:
            first, last = event_factory(enable_timing=True), event_factory(enable_timing=True)
            first.record()
            events.append((first, last))
        depth += 1

    def end(module, args, output):
        nonlocal depth
        if depth:
            depth -= 1
            if depth == 0:
                events[-1][1].record()

    outer = model.language_model
    base = outer.get_base_model() if hasattr(outer, "get_base_model") else outer
    modules = [outer] if base is outer else [outer, base]
    handles = []
    try:
        for module in modules:
            handles.append(module.register_forward_pre_hook(begin))
            handles.append(module.register_forward_hook(end, always_call=True))
        yield events
    finally:
        for handle in handles:
            handle.remove()


def worker(c, path, job_id, uuid):
    import torch

    from agrimoe.data.mmap_cache import load_private_mmap_cache
    from agrimoe.data.stage4_cache import atomic_write_json
    from scripts import agrimoe_lora_scale_data_v1 as data
    from scripts import agrimoe_replay_evidence_v2 as evidence
    from scripts.agrimoe_deterministic_update_v1 import strict_determinism
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint, tree_digest
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory
    from scripts.train_agrimoe_mean_residual_v1 import Requests
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    root = validate(c, True)
    out = root / job_id
    d.require(os.environ.get("AGRIMOE_PAPER_WORKER") == str(out), "Controller lease required")
    fd = int(os.environ.get("AGRIMOE_PAPER_LEASE", "-1"))
    held, wanted = os.fstat(fd), (root / "launcher.lock").stat()
    d.require(
        (held.st_dev, held.st_ino) == (wanted.st_dev, wanted.st_ino), "Inherited launcher lease"
    )
    d.require(
        uuid in GPU_UUIDS
        and os.environ.get("CUDA_VISIBLE_DEVICES") == uuid
        and tree_digest() == c["source_tree_sha256"]
        and d.digest(path) == d.digest(root / "registration.json"),
        "Actual resource/config/source",
    )
    if c.get("experiment_id") in {"agrimoe_four_dataset_ablation_20261202_v3", "agrimoe_four_dataset_ablation_20261202_v4", "agrimoe_four_dataset_ablation_20261202_v5", "agrimoe_four_dataset_ablation_20261202_v6"}:
        from scripts.agrimoe_four_dataset_ablation_v1 import admit_or_defer

        admit_or_defer(uuid, out, trial=c["experiment_id"])
    elif c.get("experiment_id") == "agrimoe_paper_final_20261127_v9":
        from scripts.agrimoe_paper_campaign_v9 import wait_for_campaign_gpu

        wait_for_campaign_gpu(c, path, out, uuid)
    elif c.get("experiment_id") in {"agrimoe_paper_final_20261126_v6", "agrimoe_paper_final_20261126_v7", "agrimoe_paper_final_20261127_v8", "agrimoe_four_dataset_ablation_20261201_v1", "agrimoe_four_dataset_ablation_20261201_v2"}:
        from scripts.agrimoe_paper_campaign_v6 import wait_for_clean_gpu

        wait_for_clean_gpu(uuid, out, c["resource_wait_seconds"])
    else:
        check_gpu_resource(
            {
                "gpu_uuid": uuid,
                "min_free_bytes": RESOURCE["minimum_free_bytes"],
                "require_no_compute_apps": True,
            }
        )
    props = torch.cuda.get_device_properties(0)
    d.require(
        torch.cuda.device_count() == 1 and normalized_uuid(props.uuid) == uuid, "Bound GPU UUID"
    )
    torch.cuda.set_per_process_memory_fraction(RESOURCE["allocator_cap_bytes"] / props.total_memory)
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(1)
    directory, jobs = prepared(c)
    job = job_for(jobs, job_id)
    with strict_determinism():
        frozen = d.read(d.checked(ROOT, c["model_freeze"]))
        balance = d.read(d.checked(ROOT, frozen["source_registration"]))
        source, record, _, _, _, _ = data.base_inputs(balance)
        model, collator, crop, blind = d.load_model(source, record, Path(balance["asset_root"]))
        bank = torch.load(
            d.checked(ROOT, frozen["checkpoint"]), map_location="cpu", weights_only=False
        )
        d.restore_bank(model, bank["trainable_model"])
        del bank
        model.requires_grad_(False).eval()
        initial = fingerprint(model.state_dict())
        controls = plain_controls(model)
        previous = d.read(Path(frozen["completed_run"]) / "candidate/final_runtime.json")
        d.require(
            initial == previous["after_model"]
            and controls["runtime"] == previous["after_controls"],
            "Exact selected full checkpoint and runtime",
        )
        packed = (
            load_private_mmap_cache(d.checked(ROOT, c["test_cache"]))
            if job["partition"] == "test"
            else torch.load(directory / "private_dev.pt", map_location="cpu", weights_only=False)
        )
        samples = packed["samples"]
        if c.get("experiment_id") in {"agrimoe_four_dataset_ablation_20261201_v1", "agrimoe_four_dataset_ablation_20261201_v2", "agrimoe_four_dataset_ablation_20261202_v3", "agrimoe_four_dataset_ablation_20261202_v4", "agrimoe_four_dataset_ablation_20261202_v5", "agrimoe_four_dataset_ablation_20261202_v6", "agrimoe_agromind_prefix_recheck_20261203_v1"}:
            from scripts import agrimoe_four_dataset_ablation_v1 as ablation

            _, _, donors, metadata = ablation.inputs(c)
        else:
            donors = d.read(directory / "donors.json")
            metadata = d.read(directory / "metadata.json")[job["partition"]]
        durable_json(
            out / "setup.json",
            {
                "full_model_sha256": initial,
                "controls": controls,
                "gpu_uuid": uuid,
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "gpu_name": props.name,
                "gpu_total_memory": props.total_memory,
                "execution": evidence.execution_snapshot(),
            },
        )
        with (out / "private_predictions.jsonl").open("x") as stream, Requests(model) as observed:
            for position, index in enumerate(job["indices"]):
                sample = samples[index]
                m = metadata[index]
                d.require(
                    sample.stage2.sample_id == m["sample_id"]
                    and visual_sha(sample) == m["visual_sha256"],
                    "Actual cached input identity",
                )
                donor = (
                    samples[donor_index(donors, index)] if job["condition"] == "wrong_visual" else None
                )
                changed = transform(sample, job["condition"], donor, index)
                clean = dataclasses.replace(
                    sanitize_sample(changed, format_question=job["partition"] == "dev"),
                    answer="__INFERENCE_ONLY__",
                )
                batch = collator([clean]).to("cuda:0")
                blind.assert_label_blind(batch)
                d.require(
                    batch.answers == ("__INFERENCE_ONLY__",), "No reference-conditioned inference"
                )
                d.require(
                    d.prompt_hash(batch.questions[0]) == m["prompt_sha256"]
                    and torch.equal(
                        batch.stage2.visual_tokens[0].cpu(), changed.stage2.visual_tokens
                    ),
                    "Actual inference prompt and visual tensor differ",
                )
                if job["partition"] == "test":
                    d.require(
                        batch.questions == (sample.question,), "Cached formal prompt wrapped twice"
                    )
                crop.mode_guard(model)
                seed_everything(20261117 + index)
                torch.cuda.synchronize()
                start = time.perf_counter()
                condition = "no_prefix" if job["condition"] == "no_prefix" else "correct"
                observed.begin("gen", job_id, condition, position)
                profiling = job_id == "efficiency" and position == 7
                profile_context = (
                    torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ],
                        record_shapes=True,
                        with_flops=True,
                    )
                    if profiling
                    else nullcontext()
                )
                with (
                    profile_context as profile,
                    lm_timing(model, job_id == "efficiency") as events,
                    intervention(model, job["condition"]),
                    torch.no_grad(),
                    torch.autocast("cuda", dtype=torch.bfloat16),
                ):
                    answer = model.generate(batch, max_new_tokens=96, min_new_tokens=1)
                if profiling:
                    durable_json(
                        out / "flops_profile.json",
                        {
                            "scope": "one warmup;supported torch.profiler operators only",
                            "record_index": index,
                            "flops": sum(e.flops or 0 for e in profile.key_averages()),
                            "complete_model_flops": False,
                        },
                    )
                observed.end()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                d.require(
                    len(answer) == 1 and isinstance(answer[0], str), "One complete generation"
                )
                trace = observed.records.pop()
                row = {
                    "position": position,
                    "record_index": index,
                    "sample_id": sample.stage2.sample_id,
                    "prediction": answer[0],
                    "prompt_sha256": d.prompt_hash(batch.questions[0]),
                    "visual_sha256": visual_sha(changed),
                    "original_visual_sha256": m["visual_sha256"],
                    "elapsed_seconds": elapsed,
                    "trace": trace,
                }
                if job_id == "efficiency":
                    d.require(len(events) == trace["lm"] and bool(events), "All LM calls timed")
                    row.update(
                        prefill_ms=events[0][0].elapsed_time(events[0][1]),
                        decode_ms=sum(a.elapsed_time(b) for a, b in events[1:]),
                        decode_tokens=max(0, trace["lm"] - 1),
                    )
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                if (position + 1) % 25 == 0 or position + 1 == len(job["indices"]):
                    os.fsync(stream.fileno())
                    atomic_write_json(
                        out / "progress.json",
                        {
                            "job": job_id,
                            "completed": position + 1,
                            "total": len(job["indices"]),
                            "updated_unix": time.time(),
                        },
                    )
        d.require(
            initial == fingerprint(model.state_dict())
            and controls == plain_controls(model)
            and not any(p.requires_grad or p.grad is not None for p in model.parameters()),
            "Frozen parameters or restored intervention controls changed",
        )
        d.require(tree_digest() == c["source_tree_sha256"], "Source changed during worker")
        durable_json(
            out / "runtime.json",
            {
                "before_full": initial,
                "after_full": fingerprint(model.state_dict()),
                "controls_before": controls,
                "controls_after": plain_controls(model),
                "gpu_uuid": uuid,
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "execution": evidence.execution_snapshot(),
                "optimizer_updates": 0,
                "backward_calls": 0,
                "requests": len(job["indices"]),
                "gradient_tensors_present": any(
                    param.grad is not None for param in model.parameters()
                ),
            },
        )
        seal_directory(
            out,
            "measurement_seal.json",
            ["setup.json", "private_predictions.jsonl", "runtime.json"]
            + (["flops_profile.json"] if job_id == "efficiency" else [])
            + (["resource_admission.json"] if c.get("experiment_id") == "agrimoe_paper_final_20261127_v9" else []),
        )


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def audit_job(c, root, job, receipt):
    from scripts import train_agrimoe_content_replay_sft_v3 as strict
    from scripts.train_agrimoe_lora_scale_v1 import verify_seal

    directory, _ = prepared(c)
    out = root / job["id"]
    d.require(
        receipt["exit_code"] == 0
        and receipt["measurement_seal_sha256"] == d.digest(out / "measurement_seal.json"),
        "Actual successful sealed worker receipt",
    )
    verify_seal(
        out,
        "measurement_seal.json",
        {"setup.json", "private_predictions.jsonl", "runtime.json"}
        | ({"flops_profile.json"} if job["id"] == "efficiency" else set())
        | ({"resource_admission.json"} if c.get("experiment_id") == "agrimoe_paper_final_20261127_v9" and job["id"] not in c["resume_inheritance"]["jobs"] else set()),
    )
    runtime = d.read(out / "runtime.json")
    setup = d.read(out / "setup.json")
    if c.get("experiment_id") == "agrimoe_paper_final_20261127_v9" and job["id"] not in c["resume_inheritance"]["jobs"]:
        from scripts.agrimoe_paper_campaign_v9 import audit_admission

        audit_admission(c, root, out, receipt)
    d.require(
        runtime["gpu_uuid"] == setup["gpu_uuid"] == receipt["gpu_uuid"]
        and runtime["gpu_uuid"] in GPU_UUIDS
        and runtime["before_full"] == runtime["after_full"] == setup["full_model_sha256"]
        and runtime["controls_before"] == runtime["controls_after"] == setup["controls"]
        and runtime["optimizer_updates"]
        == runtime["backward_calls"]
        == setup["trainable_parameters"]
        == 0
        and runtime["gradient_tensors_present"] is False
        and runtime["peak_reserved_bytes"] <= RESOURCE["allocator_cap_bytes"],
        "Frozen worker/memory audit",
    )
    strict.require_strict_snapshot(runtime["execution"])
    rows = read_rows(out / "private_predictions.jsonl")
    d.require(len(rows) == len(job["indices"]), "Complete job prediction count")
    full_ablation = c.get("experiment_id") in {"agrimoe_four_dataset_ablation_20261201_v1", "agrimoe_four_dataset_ablation_20261201_v2", "agrimoe_four_dataset_ablation_20261202_v3", "agrimoe_four_dataset_ablation_20261202_v4", "agrimoe_four_dataset_ablation_20261202_v5", "agrimoe_four_dataset_ablation_20261202_v6", "agrimoe_agromind_prefix_recheck_20261203_v1"}
    if full_ablation:
        from scripts import agrimoe_four_dataset_ablation_v1 as ablation

        _, _, donors, meta = ablation.inputs(c)
    else:
        meta = d.read(directory / "metadata.json")[job["partition"]]
    if job["condition"] in {"zero_visual", "wrong_visual", "feature_noise", "feature_mask"}:
        import torch

        from scripts.agrimoe_plant_answer_pack_v1 import visual_sha

        if full_ablation:
            samples = ablation.test_samples(c["test_cache"]["path"], c["test_cache"]["sha256"])
        else:
            samples = torch.load(
                directory / "private_dev.pt", map_location="cpu", weights_only=False
            )["samples"]
            donors = d.read(directory / "donors.json")
        visual_hashes = {
            i: visual_sha(
                transform(
                    samples[i],
                    job["condition"],
                    samples[donor_index(donors, i)] if job["condition"] == "wrong_visual" else None,
                    i,
                )
            )
            for i in job["indices"]
        }
    else:
        visual_hashes = {i: meta[i]["visual_sha256"] for i in job["indices"]}
    for position, (index, row) in enumerate(zip(job["indices"], rows)):
        t = row["trace"]
        d.require(
            row["position"] == position
            and row["record_index"] == index
            and row["sample_id"] == meta[index]["sample_id"]
            and row["original_visual_sha256"] == meta[index]["visual_sha256"]
            and row["visual_sha256"] == visual_hashes[index]
            and row["prompt_sha256"] == meta[index]["prompt_sha256"]
            and t["kind"] == "gen"
            and t["arm"] == job["id"]
            and t["position"] == position
            and t["stage2"] == 1
            and 1 <= t["lm"] <= 96
            and t["condition"] == ("no_prefix" if job["condition"] == "no_prefix" else "correct")
            and type(row["elapsed_seconds"]) in (int, float)
            and math.isfinite(row["elapsed_seconds"])
            and row["elapsed_seconds"] > 0,
            "Actual generation request/identity budget",
        )
    if job["id"] == "efficiency":
        d.require(
            all(
                r["decode_tokens"] == r["trace"]["lm"] - 1
                and math.isfinite(r["prefill_ms"])
                and r["prefill_ms"] > 0
                and math.isfinite(r["decode_ms"])
                and r["decode_ms"] >= 0
                for r in rows
            ),
            "Actual benchmark timing counters",
        )
    if job["id"] == "dev_correct":
        frozen = d.read(d.checked(ROOT, c["model_freeze"]))
        expected = d.read(Path(frozen["completed_run"]) / "candidate/final_predictions.json")
        d.require(
            [{"sample_id": r["sample_id"], "prediction": r["prediction"]} for r in rows]
            == expected,
            "Exact historical full-Development replay required before any Test",
        )
    return {
        "status": "JOB_EVIDENCE_AUDIT_PASS",
        "job": job["id"],
        "requests": len(rows),
        "generation_lm_forwards": sum(r["trace"]["lm"] for r in rows),
        "measurement_seal_sha256": d.digest(out / "measurement_seal.json"),
    }


def preflight(c, path):
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest

    validate(c, True)
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    d.require(tree_digest() == c["source_tree_sha256"], "Committed frozen source tree")
    plan = Path(c["controller_plan"])
    p = d.read(plan)
    d.require(
        p["approved_by_user"] is True
        and p["execution_enabled"] is True
        and p["runtime_registration_sha256"] == d.digest(path)
        and p["budget"] == c["budget"]
        and p["resource"] == c["resource"]
        and p["source_tree_sha256"] == c["source_tree_sha256"],
        "Committed controller plan",
    )
    _clean_git(plan.parents[1], ["plans/" + plan.name])
    d.checked(ROOT, c["scorer"])
    for run in c["external_runs"]:
        report = d.read(d.checked(ROOT, run["summary"]))
        d.require(
            report["sample_count"] == report["metrics"]["sample_count"] == 188743,
            "Complete historical external summary",
        )
        d.checked(ROOT, run["predictions"])
    resources = c["metrics_resources"]
    for name, h in resources["bert"]["files"].items():
        d.checked(ROOT, {"path": str(Path(resources["bert"]["path"]) / name), "sha256": h})
    for name, h in resources["nltk"]["files"].items():
        d.checked(
            ROOT, {"path": str(Path(resources["nltk"]["path"]) / "corpora" / name), "sha256": h}
        )
    d.require(
        (Path(resources["nltk"]["path"]) / "corpora/wordnet/data.noun").is_file(),
        "Extracted frozen WordNet required",
    )
    prepared(c)
    return {
        "config_sha256": d.digest(path),
        "source_tree_sha256": tree_digest(),
        "controller_plan_sha256": d.digest(plan),
        "project_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "controller_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=plan.parents[1], text=True
        ).strip(),
    }


def worker_command(path, job, uuid):
    return [
        sys.executable,
        "-u",
        "-m",
        "scripts.agrimoe_paper_campaign_v1",
        "--mode",
        "worker",
        "--config",
        str(path),
        "--config-sha256",
        d.digest(path),
        "--job",
        job["id"],
        "--gpu",
        uuid,
    ]


def run(c, path):
    from agrimoe.data.stage4_cache import atomic_write_json
    from scripts import train_agrimoe_content_replay_sft_v3 as strict
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU controller required")
    root = validate(c, True)
    d.require(not root.exists(), "Fresh run; no automatic retry")
    provenance = preflight(c, path)
    directory, jobs = prepared(c)
    root.mkdir(parents=True)
    (root / "registration.json").write_bytes(path.read_bytes())
    durable_json(root / "provenance.json", provenance)
    budget = c["budget"]
    inherited_members = []
    pending = list(jobs)
    active = {}
    finished = {}
    started = time.monotonic()
    error = None
    with strict.termination_guard(), (root / "launcher.lock").open("x") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if c.get("baseline_inheritance"):
                from scripts.agrimoe_paper_campaign_v2 import inherit_baseline

                finished["dev_correct"] = inherit_baseline(c, path, root, jobs[0])
                pending.pop(0)
                inherited_members.append("dev_correct/inheritance.json")
            while pending or active:
                now = time.monotonic()
                d.require(now - started <= budget["campaign_seconds"], "Campaign deadline")
                spent = sum(r["elapsed_seconds"] for r in finished.values())
                spent += sum(now - item["started"] for item in active.values())
                d.require(spent <= budget["total_gpu_seconds"], "Total worker GPU-wall budget")
                for job_id, item in list(active.items()):
                    proc = item["proc"]
                    d.require(now - item["started"] <= budget["seconds_per_job"], "Worker timeout")
                    if proc.poll() is not None:
                        item["log"].close()
                        seal = root / job_id / "measurement_seal.json"
                        receipt = {
                            "exit_code": proc.returncode,
                            "pid": proc.pid,
                            "gpu_uuid": item["gpu"],
                            "elapsed_seconds": now - item["started"],
                            "config_sha256": d.digest(path),
                            "measurement_seal_sha256": d.digest(seal) if seal.exists() else None,
                        }
                        durable_json(root / job_id / "receipt.json", receipt)
                        finished[job_id] = receipt
                        del active[job_id]
                        d.require(proc.returncode == 0 and seal.exists(), "Job failed; no retry")
                        result = audit_job(c, root, item["job"], receipt)
                        durable_json(root / job_id / "audit.json", result)
                        if job_id == "dev_correct":
                            durable_json(root / "baseline_barrier.json", result)
                allowed = (root / "baseline_barrier.json").exists()
                occupied = {x["gpu"] for x in active.values()}
                for gpu in GPU_UUIDS:
                    if not pending or len(active) >= budget["max_concurrent_jobs"]:
                        break
                    if gpu in occupied or (
                        not allowed and (active or pending[0]["id"] != "dev_correct")
                    ):
                        continue
                    if (
                        allowed
                        and c.get("efficiency_gate")
                        and not (root / "efficiency/audit.json").exists()
                    ):
                        if active or pending[0]["id"] != "efficiency":
                            continue
                    try:
                        check_gpu_resource(
                            {
                                "gpu_uuid": gpu,
                                "min_free_bytes": RESOURCE["minimum_free_bytes"],
                                "require_no_compute_apps": True,
                            }
                        )
                    except (ValueError, RuntimeError, subprocess.SubprocessError):
                        continue
                    job = pending.pop(0)
                    out = root / job["id"]
                    out.mkdir()
                    env = {
                        k: v
                        for k, v in os.environ.items()
                        if k
                        not in {
                            "GH_TOKEN",
                            "GITHUB_TOKEN",
                            "HF_TOKEN",
                            "HUGGING_FACE_HUB_TOKEN",
                            "OPENAI_API_KEY",
                        }
                    }
                    env.update(
                        CUDA_VISIBLE_DEVICES=gpu,
                        CUBLAS_WORKSPACE_CONFIG=":4096:8",
                        HF_HUB_OFFLINE="1",
                        TRANSFORMERS_OFFLINE="1",
                        HF_HUB_DISABLE_TELEMETRY="1",
                        OMP_NUM_THREADS="1",
                        MKL_NUM_THREADS="1",
                        AGRIMOE_PAPER_WORKER=str(out),
                        AGRIMOE_PAPER_LEASE=str(lease.fileno()),
                    )
                    log = (out / "run.log").open("x")
                    proc = subprocess.Popen(
                        worker_command(path, job, gpu),
                        cwd=ROOT,
                        env=env,
                        pass_fds=(lease.fileno(),),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    active[job["id"]] = {
                        "proc": proc,
                        "gpu": gpu,
                        "job": job,
                        "log": log,
                        "started": time.monotonic(),
                    }
                    occupied.add(gpu)
                atomic_write_json(
                    root / "progress.json",
                    {
                        "controller_pid": os.getpid(),
                        "status": "RUNNING" if active else "WAITING_FOR_CLEAN_GPU",
                        "active": {
                            k: {"pid": v["proc"].pid, "gpu_uuid": v["gpu"]}
                            for k, v in active.items()
                        },
                        "completed_jobs": len(finished),
                        "total_jobs": len(jobs),
                        "pending_jobs": len(pending),
                        "baseline_passed": allowed,
                        "updated_unix": time.time(),
                    },
                )
                if pending or active:
                    time.sleep(10)
        except BaseException as exc:
            error = type(exc).__name__ + ": " + str(exc)
        finally:
            for job_id, item in active.items():
                strict.stop_process(item["proc"])
                item["log"].close()
                durable_json(
                    root / job_id / "interrupted_receipt.json",
                    {
                        "exit_code": item["proc"].returncode,
                        "gpu_uuid": item["gpu"],
                        "elapsed_seconds": time.monotonic() - item["started"],
                        "reason": error,
                        "automatic_retry": False,
                    },
                )
            if error:
                durable_json(
                    root / "failure.json",
                    {
                        "error": error,
                        "automatic_retry": False,
                        "valid_final_performance_metrics": False,
                    },
                )
        if error:
            atomic_write_json(
                root / "progress.json",
                {
                    "controller_pid": os.getpid(),
                    "status": "FAILED",
                    "active": {},
                    "completed_jobs": sum((root / j["id"] / "audit.json").exists() for j in jobs),
                    "total_jobs": len(jobs),
                    "error": error,
                    "automatic_retry": False,
                    "updated_unix": time.time(),
                },
            )
        d.require(
            error is None and len(finished) == len(jobs), "Campaign incomplete; retained evidence"
        )
    seal_directory(
        root,
        "measurement_seal.json",
        ["registration.json", "provenance.json", "baseline_barrier.json"]
        + inherited_members
        + [
            j["id"] + "/" + n
            for j in jobs
            for n in ("measurement_seal.json", "receipt.json", "audit.json")
        ],
    )
    from scripts.aggregate_agrimoe_paper_campaign_v1 import aggregate

    atomic_write_json(
        root / "progress.json",
        {
            "status": "ALL_MEASUREMENTS_SEALED_CPU_AUDIT_RUNNING",
            "completed_jobs": len(jobs),
            "total_jobs": len(jobs),
            "active": {},
        },
    )
    try:
        aggregate(c, path)
    except BaseException as exc:
        durable_json(
            root / "audit_failure.json",
            {
                "error": type(exc).__name__ + ": " + str(exc),
                "measurements_retained": True,
                "automatic_retry": False,
            },
        )
        atomic_write_json(root / "progress.json", {"status": "CPU_AUDIT_FAILED", "active": {}})
        raise
    atomic_write_json(
        root / "progress.json",
        {
            "status": "COMPLETE_CPU_EVIDENCE_AUDIT_PASS",
            "completed_jobs": len(jobs),
            "total_jobs": len(jobs),
            "active": {},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "run", "worker", "audit"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256")
    parser.add_argument("--prepare-dir", type=Path)
    parser.add_argument("--job")
    parser.add_argument("--gpu")
    args = parser.parse_args()
    c = d.read(args.config)
    if args.mode == "prepare":
        prepare(c, args.prepare_dir)
    else:
        d.require(d.digest(args.config) == args.config_sha256, "Frozen registration bytes")
        if args.mode == "run":
            run(c, args.config.resolve())
        elif args.mode == "worker":
            worker(c, args.config.resolve(), args.job, args.gpu)
        else:
            from scripts.aggregate_agrimoe_paper_campaign_v1 import aggregate

            aggregate(c, args.config.resolve())


if __name__ == "__main__":
    main()
