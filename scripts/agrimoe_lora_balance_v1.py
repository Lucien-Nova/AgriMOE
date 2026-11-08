"""Registered old-pool source-balance experiment, using the audited scale runner."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scripts import agrimoe_lora_scale_data_v1 as data
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts.agrimoe_replay_evidence_v2 import durable_json

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "agrimoe.lora_balance_run.v1"
TRIAL = "agrimoe_lora_dataset_balance_20261106_gpu01_v1"
SOURCE_CONFIG_SHA = "e0ae50a9e1f7cabb7499f885b40c5b145f7b699b8143e0eaaef9ec7c20a2764d"
SAMPLING = {
    "control": {"cddm": 11999, "plantexpertvqa": 80000},
    "candidate": {"cddm": 46000, "plantexpertvqa": 45999},
    "pool": "original audited 11999 CDDM and 12000 Plant rows only",
    "control_order": "exact previous scale control schedule",
    "candidate_order": "alternating sources; largest-remainder task quotas; cyclic task pools",
    "candidate_full_batch": {"cddm": 16, "plantexpertvqa": 16},
    "candidate_last_batch": {"cddm": 16, "plantexpertvqa": 15},
}
GATES = {
    "overall_macro_and_micro_not_lower_than_control": True,
    "maximum_dataset_drop_vs_control": 0.02,
    "maximum_short_drop_vs_control": 0.02,
    "minimum_plant_gain_vs_baseline": 0.02,
    "maximum_cddm_drop_vs_baseline": 0.02,
    "maximum_any_task_drop_vs_baseline_and_control": 0.05,
}


def source_config(c):
    d.require(c["source_registration"]["sha256"] == SOURCE_CONFIG_SHA, "Fixed prior registration")
    source = d.read(d.checked(ROOT, c["source_registration"]))
    d.require(source["schema"] == "agrimoe.lora_scale_run.v1", "Scale source registration")
    return source


def validate(c, ready=False, *, protocol=None):
    from scripts import train_agrimoe_lora_scale_v1 as worker

    protocol = protocol or sys.modules[__name__]
    d.require(
        c["schema"] == protocol.SCHEMA
        and c["experiment_id"] == protocol.TRIAL
        and c["seed"] == data.SEED,
        "Registered balance identity",
    )
    source = source_config(c)
    expected_training = {k: v for k, v in source["training"].items() if k != "candidate_passes"}
    d.require(
        c["training"] == expected_training
        and c["generation"] == source["generation"]
        and c["budget"] == source["budget"]
        and c["sampling"] == protocol.SAMPLING
        and c["evaluation_gates"] == protocol.GATES,
        "Fixed balance science, sampling, gates and budget",
    )
    d.require(
        all(
            c[k] == source[k]
            for k in (
                "asset_root",
                "checkpoint",
                "semantic_targets",
                "scorer",
                "reference_registration",
            )
        ),
        "Original audited parent/assets/scorer",
    )
    audit = d.read(d.checked(ROOT, c["source_audit"]))
    d.require(
        audit["status"] == "CPU_AUDIT_PASS"
        and audit["config_sha256"] == SOURCE_CONFIG_SHA
        and audit["experiment_id"] == source["experiment_id"],
        "Completed prior audit, not unreviewed control",
    )
    resource = c["resource"]
    d.require(
        resource["gpu_uuids"] == worker.registered_gpus(c)
        and resource["allocator_cap_bytes"] == 20 * 1024**3
        and resource["minimum_free_bytes"] == 24000 * 1024**2
        and resource["require_no_compute_apps"] is True,
        "Registered clean GPUs and fixed resource caps",
    )
    d.require(
        c["output_dir"] == "outputs/" + protocol.TRIAL
        and c["checkpoint_interval_updates"] == 256
        and c["scope"]
        == {
            "automatic_next_stage": False,
            "development": 2283,
            "independent_confirmation": False,
            "native_access": False,
            "test_access": False,
            "train": protocol.SAMPLING["pool"],
        },
        "Fixed output, recovery and Train/consumed Development scope",
    )
    if ready:
        d.require(
            c["execution_enabled"] is True
            and c["approved_by_user"] is True
            and bool(c["authorization_reference"])
            and d.sha(c["source_tree_sha256"])
            and c["prepared_data"] is not None,
            "Committed authorized execution required",
        )
    return ROOT / c["output_dir"]


def quotas(weights, count):
    """Integer proportional quotas with deterministic largest-remainder rounding."""
    total = sum(weights.values())
    d.require(total > 0 and count > 0 and all(v > 0 for v in weights.values()), "Positive quotas")
    result = {task: count * weight // total for task, weight in weights.items()}
    priority = sorted(weights, key=lambda t: (-(count * weights[t] % total), t))
    for task in priority[: count - sum(result.values())]:
        result[task] += 1
    return result


def resample(records, order, count):
    pools = defaultdict(list)
    for index in order:
        pools[records[index]["task"]].append(index)
    wanted = quotas({t: len(v) for t, v in pools.items()}, count)
    # Smooth task order; changing source counts must not silently change task proportions.
    used, deficit = Counter(), Counter()
    result = []
    for _ in range(count):
        for task in wanted:
            deficit[task] += wanted[task]
        task = max((t for t in wanted if used[t] < wanted[t]), key=lambda t: (deficit[t], -t))
        result.append(pools[task][used[task] % len(pools[task])])
        used[task] += 1
        deficit[task] -= count
    return result


def control_sequences(records, control):
    d.require(
        len(records) == 23999
        and all(row.get("old_index") == i for i, row in enumerate(records))
        and Counter(row["source"] for row in records) == {"cddm": 11999, "plantexpertvqa": 12000},
        "Original Train pool only",
    )
    d.require(
        len(control) == data.UPDATES
        and [len(b) for b in control] == [32] * (data.UPDATES - 1) + [31]
        and all(type(i) is int and 0 <= i < len(records) for b in control for i in b),
        "Complete old-pool control schedule",
    )
    sequences = defaultdict(list)
    for batch in control:
        for index in batch:
            sequences[records[index]["source"]].append(index)
    d.require(
        {s: len(v) for s, v in sequences.items()} == SAMPLING["control"],
        "Fixed control source exposures",
    )
    return sequences


def matched_plans(records, control):
    sequences = control_sequences(records, control)
    streams = {
        s: resample(records, sequences[s], count) for s, count in SAMPLING["candidate"].items()
    }
    order = []
    for i, cddm in enumerate(streams["cddm"]):
        order.append(cddm)
        if i < len(streams["plantexpertvqa"]):
            order.append(streams["plantexpertvqa"][i])
    candidate = [order[i : i + 32] for i in range(0, len(order), 32)]
    return {"control": control, "candidate": candidate}


def prior_data(c):
    source = source_config(c)
    ready, directory, records, plans = data.prepared(source)
    d.require(ready["old_records"] == 23999, "Original Train pool size")
    return source, ready, directory, records[:23999], plans["control"]


def prepare(c, out, *, protocol=None):
    import torch
    from transformers import AutoTokenizer

    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha

    protocol = protocol or sys.modules[__name__]
    protocol.validate(c)
    d.require(not out.exists(), "No prepared-data overwrite")
    source, prior_ready, prior_dir, records, control = protocol.prior_data(c)
    _, record, original, train, dev, refs = data.base_inputs(c)
    assets = Path(c["asset_root"])
    parent = d.read(d.checked(assets, original["parent_registration"]))
    config = d.read(d.checked(assets, parent["bindings"]["source_config"]))
    query = d.read(d.checked(assets, config["inputs"]["query_config"]))
    d.require(
        query["use_text"] is False and query["use_task"] is False, "No text/task conditioning"
    )
    tokenizer = AutoTokenizer.from_pretrained(config["qwen"]["path"], local_files_only=True)
    semantic = torch.load(
        d.checked(assets, record["semantic_targets"]), map_location="cpu", weights_only=False
    )
    d.require(len(train) == len(records), "Same original training pool")
    for i, sample in enumerate(train):
        d.require(
            records[i]["expected"] == data.target(sample, tokenizer, semantic)
            and records[i]["source"] == sample.stage2.sample_id.split("::", 1)[0]
            and records[i]["task"] == sample.stage2.semantics.task_id
            and bool(torch.isfinite(sample.stage2.visual_tokens).all()),
            "Original target/visual/task contract changed",
        )
    # Reuse the original audited boundary; do not claim a new perceptual-duplicate audit.
    dev_hashes = {visual_sha(sample) for sample in dev}
    overlap = sum(row["expected"]["visual_sha256"] in dev_hashes for row in records)
    d.require(overlap == 0, "Actual Train/Dev tensor overlap")
    d.require(refs == d.read(prior_dir / "references.json"), "Original consumed Development")
    plans = protocol.matched_plans(records, control)
    out.mkdir(parents=True)
    for name, value in (
        ("records.json", records),
        ("plans.json", plans),
        ("references.json", refs),
        ("generation_inputs.json", d.read(prior_dir / "generation_inputs.json")),
        ("chunk_hashes.json", {}),
    ):
        durable_json(out / name, value)
    ready = {
        "status": "CPU_DATA_CONTRACT_PASS",
        "experiment_id": protocol.TRIAL,
        "model_calls": 0,
        "cuda_initialized": torch.cuda.is_initialized(),
        "old_records": len(records),
        "records": len(records),
        "actual_visual_dev_overlap": overlap,
        "prior_prepared_data": source["prepared_data"],
        "prior_evidence": prior_ready["evidence"],
        "sampling": protocol.SAMPLING,
        "source_task_exposures": {
            arm: dict(
                Counter(f"{records[i]['source']}::{records[i]['task']}" for b in batches for i in b)
            )
            for arm, batches in plans.items()
        },
        "evidence": {
            n: d.digest(out / n)
            for n in (
                "records.json",
                "plans.json",
                "references.json",
                "generation_inputs.json",
                "chunk_hashes.json",
            )
        },
        "limitation": (
            "Original audited Train pool; exact cached-tensor overlap check, "
            "no new perceptual near-duplicate audit."
        ),
    }
    d.require(ready["cuda_initialized"] is False, "Preparation must remain CPU only")
    durable_json(out / "ready.json", ready)
    return ready


def prepared(c, *, protocol=None):
    protocol = protocol or sys.modules[__name__]
    path = d.checked(ROOT, c["prepared_data"])
    ready, directory = d.read(path), path.parent
    d.require(
        ready["status"] == "CPU_DATA_CONTRACT_PASS"
        and ready["experiment_id"] == protocol.TRIAL
        and ready["sampling"] == protocol.SAMPLING,
        "Prepared balance contract",
    )
    names = {
        "records.json",
        "plans.json",
        "references.json",
        "generation_inputs.json",
        "chunk_hashes.json",
    }
    d.require(set(ready["evidence"]) == names, "Complete prepared balance evidence")
    for name, digest in ready["evidence"].items():
        d.require(d.digest(directory / name) == digest, "Prepared balance evidence drift")
    records, plans = d.read(directory / "records.json"), d.read(directory / "plans.json")
    source, _, prior_dir, original_records, control = protocol.prior_data(c)
    d.require(
        records == original_records
        and plans == protocol.matched_plans(records, control)
        and ready["prior_prepared_data"] == source["prepared_data"]
        and d.read(directory / "references.json") == d.read(prior_dir / "references.json")
        and d.read(directory / "generation_inputs.json")
        == d.read(prior_dir / "generation_inputs.json")
        and d.read(directory / "chunk_hashes.json") == {},
        "Frozen original-pool targets, schedules and Development inputs",
    )
    return ready, directory, records, plans


def checks(metrics):
    b, control, candidate = (metrics[k]["primary"] for k in ("baseline", "control", "candidate"))
    return {
        "control": {
            "overall_macro_not_lower": candidate["macro_dataset_task"]
            >= control["macro_dataset_task"],
            "overall_micro_not_lower": candidate["micro"] >= control["micro"],
            "datasets_drop_at_most_02": all(
                candidate["dataset"][s] >= v - 0.02 for s, v in control["dataset"].items()
            ),
            "plant_short_drop_at_most_02": candidate["answer_mode"]["short"]
            >= control["answer_mode"]["short"] - 0.02,
        },
        "baseline": {
            "plant_primary_gain_ge_02": candidate["dataset"]["plantexpertvqa"]
            >= b["dataset"]["plantexpertvqa"] + 0.02,
            "cddm_drop_at_most_02": candidate["dataset"]["cddm"] >= b["dataset"]["cddm"] - 0.02,
        },
        "task_safety": {
            "no_task_drop_over_05_vs_baseline_and_control": all(
                candidate["dataset_task"][task] >= value - 0.05
                for ref in (b, control)
                for task, value in ref["dataset_task"].items()
            ),
        },
    }


def main(*, protocol=None):
    protocol = protocol or sys.modules[__name__]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--prepare-dir", type=Path, required=True)
    args = parser.parse_args()
    d.require(d.digest(args.config) == args.config_sha256, "Frozen preparation config")
    protocol.prepare(d.read(args.config), args.prepare_dir)
    print("CPU_DATA_CONTRACT_PASS; no model calls", flush=True)


if __name__ == "__main__":
    main()
