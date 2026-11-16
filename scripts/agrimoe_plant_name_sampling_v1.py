"""Train-only name-frequency sampling; paired LoRA continuation from a sealed bank."""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

from agrimoe.evaluation.formal_vlm import normalize_vqa_answer
from scripts import agrimoe_lora_balance_v1 as prior
from scripts import agrimoe_lora_scale_data_v1 as data
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts.agrimoe_replay_evidence_v2 import durable_json

ROOT = Path(__file__).resolve().parents[1]
TRIAL = "agrimoe_plant_name_sampling_20261115_gpu5_serial_v1"
SCHEMA = "agrimoe.plant_name_sampling.v1"
ORDER_SEED = 20261109
EXPOSURES = 16384
UPDATES = 512
GPU_UUIDS = {
    "control": "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82",
    "candidate": "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82",
}
SOURCE_COUNTS = {"cddm": round(EXPOSURES * 11999 / 91999)}
SOURCE_COUNTS["plantexpertvqa"] = EXPOSURES - SOURCE_COUNTS["cddm"]
SAMPLING = {
    "order_seed": ORDER_SEED,
    "source_counts_per_arm": SOURCE_COUNTS,
    "task_quotas": "largest remainder from original Train counts within each source",
    "positions": "smooth source/task quotas; paired identical positions and non-name rows",
    "control_species": "uniform original rows with replacement",
    "candidate_species": "row weight min(4,sqrt(max_train_name_frequency/name_frequency))",
    "species_coupling": "same seeded uniform variates; inverse CDF sampling",
    "other_rows": "seeded shuffled cyclic original task pools",
    "normalization": "frozen normalize_vqa_answer; Train strings only",
}
BUDGET = {
    "additional_seeds": 0,
    "automatic_next_stage": False,
    "automatic_retries": 0,
    "backward_calls": 2 * EXPOSURES,
    "controller_seconds": 86400,
    "generation_lm_forwards_max": 9132 * 96,
    "generation_requests": 9132,
    "max_concurrent_jobs": 1,
    "optimizer_updates": 2 * UPDATES,
    "seconds_per_worker": 43200,
    "stage2_forwards": 2 * EXPOSURES + 9132,
    "total_gpu_seconds": 86400,
    "training_exposures": 2 * EXPOSURES,
    "training_lm_forwards": 2 * EXPOSURES,
}
GATES = {
    "species_primary_gain_vs_control": 0.02,
    "plant_primary_not_lower_than_control": True,
    "overall_macro_and_micro_not_lower_than_control": True,
    "maximum_task_drop_vs_baseline_and_control": 0.02,
}
PARENT_SHA = "db7ae6bd1da101ee4b86ef88f5347e5aaae12ea9ea12309234cdcc5b4ad7ed3e"
VISUAL_AUDIT_SHA = "1c768ff1ac0a0eb12c7059a2b43fbc4f1e890b5c190329583d894e36b94e0061"


def validate(c, ready=False, *, protocol=None):
    from scripts.agrimoe_plant_visual_probe_v2 import exact

    protocol = protocol or sys.modules[__name__]
    exact(c["schema"], protocol.SCHEMA, "Schema")
    exact(c["experiment_id"], protocol.TRIAL, "Identity")
    exact(c["seed"], data.SEED, "Original model seed")
    source = prior.source_config(c)
    training = {k: v for k, v in source["training"].items() if k != "candidate_passes"}
    training.update(updates_per_arm=UPDATES, exposures_per_arm=EXPOSURES, last_accumulation=32)
    for key, value in {
        "execution": getattr(
            protocol, "EXECUTION", {"mode": "serial_arms", "order": ["control", "candidate"]}
        ),
        "training": training,
        "sampling": protocol.SAMPLING,
        "budget": protocol.BUDGET,
        "evaluation_gates": protocol.GATES,
        "generation": source["generation"],
        "resource": {
            "gpu_uuids": protocol.GPU_UUIDS,
            "allocator_cap_bytes": 20 * 1024**3,
            "minimum_free_bytes": 24000 * 1024**2,
            "require_no_compute_apps": True,
        },
        "scope": {
            "automatic_next_stage": False,
            "development": 2283,
            "independent_confirmation": False,
            "native_access": False,
            "test_access": False,
            "train": prior.SAMPLING["pool"],
        },
        "checkpoint_interval_updates": 256,
        "output_dir": "outputs/" + protocol.TRIAL,
    }.items():
        exact(c[key], value, key)
    for key in ("asset_root", "checkpoint", "semantic_targets", "scorer", "reference_registration"):
        exact(c[key], source[key], "Original asset " + key)
    d.require(c["continuation_parent"]["sha256"] == PARENT_SHA, "Fixed continuation bank")
    audit = d.read(d.checked(ROOT, c["visual_audit"]))
    d.require(
        c["visual_audit"]["sha256"] == VISUAL_AUDIT_SHA
        and audit["status"] == "CPU_AUDIT_PASS"
        and audit["experiment_id"] == "agrimoe_plant_visual_multigpu_20261109_v3",
        "Completed visual evidence required",
    )
    if hasattr(protocol, "LOSS_WEIGHTING"):
        exact(c["loss_weighting"], protocol.LOSS_WEIGHTING, "Fixed CE weighting")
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


def parent_directory(c):
    from scripts.train_agrimoe_lora_scale_v1 import verify_seal

    bank = d.checked(ROOT, c["continuation_parent"])
    directory = bank.parent
    audit = d.read(d.checked(ROOT, c["parent_audit"]))
    d.require(
        bank.name == "final.pt"
        and directory.name == "control"
        and audit["status"] == "CPU_AUDIT_PASS"
        and audit["measurement_seal_sha256"]
        == d.digest(directory.parent / "measurement_seal.json"),
        "Audited 13:87 parent chain",
    )
    verify_seal(directory.parent, "measurement_seal.json")
    verify_seal(directory, "measurement_seal.json")
    return directory


def parent_bank(c):
    directory = parent_directory(c)
    return torch.load(directory / "final.pt", map_location="cpu", weights_only=False)[
        "trainable_model"
    ]


def restore_parent(c, model):
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint

    bank = parent_bank(c)
    d.restore_bank(model, bank)
    previous = d.read(parent_directory(c) / "final_runtime.json")
    d.require(
        fingerprint(model.state_dict()) == previous["after_model"]
        and runtime_contract(model) == previous["after_controls"],
        "Exact continuation parent full state and controls",
    )
    return bank


def verify_parent_baseline(c, value):
    directory = parent_directory(c)
    expected = d.read(directory / "final_runtime.json")
    d.require(
        value["baseline_predictions.json"] == d.read(directory / "final_predictions.json")
        and value["setup.json"]["initial_full"] == expected["after_model"]
        and value["baseline_runtime.json"]["before_controls"] == expected["after_controls"],
        "Exact historical full-Development replay before any training",
    )


def serial_baseline_release(root, c, config_sha, arm, expected_inputs):
    from scripts import train_agrimoe_content_replay_sft_v3 as strict
    from scripts.train_agrimoe_lora_scale_v1 import verify_seal

    out = root / arm
    members = (
        "setup.json",
        "baseline_predictions.json",
        "baseline_inputs.json",
        "baseline_runtime.json",
    )
    verify_seal(out, "baseline_seal.json", members)
    value = {n: d.read(out / n) for n in members}
    runtime = value["baseline_runtime.json"]
    d.require(
        runtime["before_model"] == runtime["after_model"] == value["setup.json"]["initial_full"]
        and runtime["before_controls"] == runtime["after_controls"]
        and value["baseline_inputs.json"] == expected_inputs,
        "Serial baseline frozen state, controls and inputs",
    )
    for key in ("before_execution", "after_execution"):
        strict.require_strict_snapshot(runtime[key])
    verify_parent_baseline(c, value)
    return {
        "config_sha256": config_sha,
        "baseline_seals": {arm: d.digest(out / "baseline_seal.json")},
    }


def train_name_keys(train, records):
    result = {}
    for i, row in enumerate(records):
        if (row["source"], row["task"]) == ("plantexpertvqa", 1):
            text = normalize_vqa_answer(train[i].answer)
            d.require(bool(text), "Nonempty Train name")
            result[str(i)] = hashlib.sha256(text.encode()).hexdigest()
    d.require(len(result) == 2000, "Original 2000 species Train rows")
    return result


def smooth_order(counts):
    total, used, deficit = sum(counts.values()), Counter(), Counter()
    order = []
    for _ in range(total):
        for key, count in counts.items():
            deficit[key] += count
        key = max((k for k in counts if used[k] < counts[k]), key=lambda k: (deficit[k], k))
        order.append(key)
        used[key] += 1
        deficit[key] -= total
    return order


def matched_plans(records, name_keys):
    d.require(
        len(records) == 23999
        and all(r["old_index"] == i for i, r in enumerate(records))
        and Counter(r["source"] for r in records) == {"cddm": 11999, "plantexpertvqa": 12000},
        "Original Train pool only",
    )
    pools = defaultdict(list)
    for i, row in enumerate(records):
        pools[(row["source"], row["task"])].append(i)
    species = pools[("plantexpertvqa", 1)]
    d.require(
        set(name_keys) == {str(i) for i in species} and all(d.sha(k) for k in name_keys.values()),
        "Complete Train-only name identities",
    )
    frequencies = Counter(name_keys.values())
    maximum = max(frequencies.values())
    weights = [min(4.0, math.sqrt(maximum / frequencies[name_keys[str(i)]])) for i in species]
    rng = random.Random(ORDER_SEED)
    for key in sorted(pools):
        if key != ("plantexpertvqa", 1):
            rng.shuffle(pools[key])
    task_orders = {
        source: iter(
            smooth_order(
                prior.quotas({t: len(v) for (s, t), v in pools.items() if s == source}, count)
            )
        )
        for source, count in SOURCE_COUNTS.items()
    }
    orders, used = {a: [] for a in data.ARMS}, Counter()
    control_rng, candidate_rng = random.Random(ORDER_SEED + 1), random.Random(ORDER_SEED + 1)
    for source in smooth_order(SOURCE_COUNTS):
        task = next(task_orders[source])
        key = source, task
        if key == ("plantexpertvqa", 1):
            orders["control"].append(control_rng.choices(species, k=1)[0])
            orders["candidate"].append(candidate_rng.choices(species, weights=weights, k=1)[0])
        else:
            index = pools[key][used[key] % len(pools[key])]
            for arm in data.ARMS:
                orders[arm].append(index)
        used[key] += 1
    return {a: [order[i : i + 32] for i in range(0, EXPOSURES, 32)] for a, order in orders.items()}


def prepare(c, out, *, protocol=None):
    protocol = protocol or sys.modules[__name__]
    protocol.validate(c)
    d.require(not out.exists(), "No prepared-data overwrite")
    _, _, directory, records, _ = prior.prior_data(c)
    _, _, _, train, _, _ = data.base_inputs(c)
    keys = train_name_keys(train, records)
    plans = protocol.matched_plans(records, keys)
    parent_directory(c)
    out.mkdir(parents=True)
    values = {"records.json": records, "plans.json": plans, "train_name_keys.json": keys}
    for name in ("references.json", "generation_inputs.json"):
        values[name] = d.read(directory / name)
    values["chunk_hashes.json"] = {}
    for name, value in values.items():
        durable_json(out / name, value)
    result = {
        "status": "CPU_DATA_CONTRACT_PASS",
        "experiment_id": protocol.TRIAL,
        "model_calls": 0,
        "cuda_initialized": torch.cuda.is_initialized(),
        "records": len(records),
        "sampling": protocol.SAMPLING,
        "source_task_exposures": {
            a: dict(Counter(f"{records[i]['source']}::{records[i]['task']}" for b in p for i in b))
            for a, p in plans.items()
        },
        "evidence": {name: d.digest(out / name) for name in values},
        "limitation": "Original audited Train/Dev boundaries; no new near-duplicate audit.",
    }
    d.require(not result["cuda_initialized"], "CPU-only preparation")
    durable_json(out / "ready.json", result)
    return result


def prepared(c, *, protocol=None):
    protocol = protocol or sys.modules[__name__]
    directory = d.checked(ROOT, c["prepared_data"]).parent
    ready = d.read(directory / "ready.json")
    expected_names = {
        "records.json",
        "plans.json",
        "train_name_keys.json",
        "references.json",
        "generation_inputs.json",
        "chunk_hashes.json",
    }
    d.require(
        ready["status"] == "CPU_DATA_CONTRACT_PASS"
        and ready["experiment_id"] == protocol.TRIAL
        and ready["sampling"] == protocol.SAMPLING
        and set(ready["evidence"]) == expected_names,
        "Complete prepared name sampling contract",
    )
    for name, digest in ready["evidence"].items():
        d.require(d.digest(directory / name) == digest, "Prepared evidence drift")
    _, _, previous, records, _ = prior.prior_data(c)
    _, _, _, train, _, _ = data.base_inputs(c)
    keys = train_name_keys(train, records)
    plans = protocol.matched_plans(records, keys)
    expected = {
        "records.json": records,
        "plans.json": plans,
        "train_name_keys.json": keys,
        "chunk_hashes.json": {},
    }
    expected.update(
        {n: d.read(previous / n) for n in ("references.json", "generation_inputs.json")}
    )
    d.require(
        all(d.read(directory / n) == v for n, v in expected.items()),
        "Reconstructed original Train identities, name frequencies, schedules and Dev",
    )
    return ready, directory, records, plans


def checks(metrics):
    b, control, candidate = (metrics[k]["primary"] for k in ("baseline", "control", "candidate"))
    task = "plantexpertvqa::1"
    return {
        "effect": {
            "species_gain_ge_02": candidate["dataset_task"][task]
            >= control["dataset_task"][task] + 0.02,
            "plant_not_lower": candidate["dataset"]["plantexpertvqa"]
            >= control["dataset"]["plantexpertvqa"],
            "macro_not_lower": candidate["macro_dataset_task"] >= control["macro_dataset_task"],
            "micro_not_lower": candidate["micro"] >= control["micro"],
        },
        "protection": {
            "all_tasks_drop_at_most_02": all(
                candidate["dataset_task"][t] >= v - 0.02
                for ref in (b, control)
                for t, v in ref["dataset_task"].items()
            ),
        },
    }


def name_slices(c, records, refs, raw):
    from agrimoe.evaluation.formal_vlm import token_f1

    _, _, _, train, _, _ = data.base_inputs(c)
    keys = train_name_keys(train, records)
    frequencies = Counter(keys.values())
    result = {}
    for arm, predictions in raw.items():
        groups, per_name = defaultdict(list), defaultdict(list)
        for ref, pred in zip(refs, predictions):
            if ref["dataset"] != "plantexpertvqa" or str(ref["task_category"]) != "1":
                continue
            d.require(ref["sample_id"] == pred["sample_id"], "Name slice identity")
            name = normalize_vqa_answer(ref["reference"])
            key = hashlib.sha256(name.encode()).hexdigest()
            frequency = frequencies[key]
            correct = float(normalize_vqa_answer(pred["prediction"]) == name)
            value = correct, token_f1(pred["prediction"], ref["reference"])
            groups["all"].append(value)
            groups["multiword" if len(name.split()) > 1 else "singleword"].append(value)
            groups[
                "unseen" if not frequency else "seen_1_20" if frequency <= 20 else "seen_over_20"
            ].append(value)
            per_name[key].append(correct)
        result[arm] = {
            group: {
                "count": len(rows),
                "exact_match": sum(v[0] for v in rows) / len(rows),
                "token_f1": sum(v[1] for v in rows) / len(rows),
            }
            for group, rows in groups.items()
        }
        result[arm]["macro_name_string_exact_match"] = (
            sum(sum(v) / len(v) for v in per_name.values()) / len(per_name) if per_name else None
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepare-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(d.read(args.config), args.prepare_dir)
    print("CPU_DATA_CONTRACT_PASS; zero model calls", flush=True)


if __name__ == "__main__":
    main()
