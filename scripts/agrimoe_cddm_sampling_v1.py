"""Pair the v9 continuation schedule with within-crop CDDM resampling."""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts import agrimoe_lora_balance_v2 as balance
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts.agrimoe_replay_evidence_v2 import durable_json

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "agrimoe.cddm_sampling.v1"
TRIAL = "agrimoe_cddm_within_crop_20261130_v1"
UPDATES, ORDER_SEED = 256, 20261130
TARGETS = {"disease_identification", "health_assessment"}
GPU_UUIDS = {
    "control": "GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75",
    "candidate": "GPU-a680361b-b871-e0f3-0e03-2e317749d1b6",
}
SHARED_RUN = "agrimoe_cddm_within_crop_20261130_v3"
RUNTIME_GPUS = {
    SHARED_RUN: GPU_UUIDS,
    TRIAL: GPU_UUIDS,
    "agrimoe_cddm_within_crop_20261130_v2": {
        "control": "GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75",
        "candidate": "GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25",
    },
}


def registered_gpus(c):
    d.require(c["experiment_id"] in RUNTIME_GPUS, "Registered CDDM deployment")
    return RUNTIME_GPUS[c["experiment_id"]]


BUDGET = {
    "controller_seconds": 43200,
    "seconds_per_worker": 43200,
    "total_gpu_seconds": 86400,
    "max_concurrent_jobs": 2,
    "automatic_retries": 0,
    "automatic_next_stage": False,
    "additional_seeds": 0,
    "optimizer_updates": 2 * UPDATES,
    "training_exposures": 2 * UPDATES * 32,
    "backward_calls": 2 * UPDATES * 32,
    "training_lm_forwards": 2 * UPDATES * 32,
    "generation_requests": 4 * 2283,
    "generation_lm_forwards_max": 4 * 2283 * 96,
    "stage2_forwards": 2 * UPDATES * 32 + 4 * 2283,
}
MODEL_SHA = "89b9ed76e4d87aaf0652762f3f7c41fc81236c8629a13abeaabc950b940a6f2e"
FREEZE_SHA = "beb285de59df51151ea97411dc136519585ae1cf1138dd1255d1b05eb00a3264"
MANIFEST_SHA = {
    "cddm_train": "9a3e1a73eb5e1727ea346d20a76c75333b7f1cb61a6983c12bbac4e88e63d0ed",
    "cddm_dev": "27a541ea665cf708bf0e5250f0f30e69b6c0c120604d3455e303dc232676f07b",
}
GATES = {"minimum_disease_gain": 0.02, "maximum_retention_drop": 0.02}
SAMPLING = {
    "seed": ORDER_SEED,
    "control": "first 256 batches of original 25:75 candidate",
    "candidate": "balance observed diseases or health states by crop and task in Train",
    "unchanged": "crop/task at every slot; all Plant and other CDDM indices",
}


def source(c):
    return d.read(d.checked(ROOT, c["balance_registration"]))


def manifest(c, key):
    d.require(c[key]["sha256"] == MANIFEST_SHA[key], "Original CDDM manifest")
    return d.read(d.checked(ROOT, c[key]))["records"]


def scope(c):
    return {
        "train": 23999,
        "development": 2283,
        "test_access": False,
        "native_access": False,
        "independent_confirmation": False,
    }


def validate(c, ready=False):
    from scripts.agrimoe_plant_visual_probe_v2 import exact
    from scripts.train_agrimoe_lora_scale_v1 import verify_seal

    f = d.read(d.checked(ROOT, c["model_freeze"]))
    d.require(
        c["model_freeze"]["sha256"] == FREEZE_SHA and f["checkpoint"]["sha256"] == MODEL_SHA,
        "Selected 25:75 v9 parent",
    )
    a = source(c)
    exact(c["balance_registration"], f["source_registration"], "Original balance registration")
    exact(c["continuation_parent"], f["checkpoint"], "v9 continuation bank")
    for key in (
        "asset_root",
        "checkpoint",
        "semantic_targets",
        "scorer",
        "reference_registration",
        "generation",
        "seed",
    ):
        exact(c[key], a[key], key)
    training = {k: v for k, v in a["training"].items() if k != "candidate_passes"}
    training.update(updates_per_arm=UPDATES, exposures_per_arm=UPDATES * 32, last_accumulation=32)
    for key, val in {
        "schema": SCHEMA,
        "experiment_id": c["experiment_id"],
        "output_dir": "outputs/" + c["experiment_id"],
        "training": training,
        "budget": BUDGET,
        "sampling": SAMPLING,
        "evaluation_gates": GATES,
        "scope": scope(c),
        "execution": {"mode": "parallel_arms", "order": ["control", "candidate"]},
        "checkpoint_interval_updates": 256,
        "resource": {
            "gpu_uuids": registered_gpus(c),
            "allocator_cap_bytes": 20 * 1024**3,
            "minimum_free_bytes": 24000 * 1024**2,
            "require_no_compute_apps": c["experiment_id"] != SHARED_RUN,
        },
    }.items():
        exact(c[key], val, key)
    parent = d.checked(ROOT, c["continuation_parent"]).parent
    audit = d.read(d.checked(ROOT, f["source_audit"]))
    d.require(
        parent.name == "candidate"
        and audit["status"] == "CPU_AUDIT_PASS"
        and audit["registered_checks_pass"] is True
        and audit["measurement_seal_sha256"] == d.digest(parent.parent / "measurement_seal.json"),
        "Original audited parent chain",
    )
    verify_seal(parent, "measurement_seal.json")
    if ready:
        d.require(
            c["approved_by_user"] is True
            and c["execution_enabled"] is True
            and bool(c["authorization_reference"])
            and d.sha(c["source_tree_sha256"])
            and c["prepared_data"] is not None,
            "Authorized committed launch required",
        )
    return ROOT / c["output_dir"]


def parent_directory(c):
    return Path(c["continuation_parent"]["path"]).parent


def parent_bank(c):
    import torch

    return torch.load(
        d.checked(ROOT, c["continuation_parent"]), map_location="cpu", weights_only=False
    )["trainable_model"]


def restore_parent(c, model):
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint

    bank = parent_bank(c)
    d.restore_bank(model, bank)
    old = d.read(parent_directory(c) / "final_runtime.json")
    d.require(
        fingerprint(model.state_dict()) == old["after_model"]
        and runtime_contract(model) == old["after_controls"],
        "Exact v9 model and controls",
    )
    return bank


def verify_parent_baseline(c, value):
    directory = parent_directory(c)
    old = d.read(directory / "final_runtime.json")
    d.require(
        value["baseline_predictions.json"] == d.read(directory / "final_predictions.json")
        and value["setup.json"]["initial_full"] == old["after_model"]
        and value["baseline_runtime.json"]["before_controls"] == old["after_controls"],
        "Exact v9 Dev replay required before training",
    )


def labels(record):
    host, disease = Path(record["image_reference"]).parent.name.lower().split(",", 1)
    return host.strip(), disease.strip()


def matched_plans(records, control, train):
    by_id = {"cddm::" + r["question_id"]: r for r in train}
    d.require(len(by_id) == len(train), "Unique CDDM training identity")
    sample = {
        i: by_id[r["expected"]["sample_id"]] for i, r in enumerate(records) if r["source"] == "cddm"
    }
    d.require(len(sample) == len(by_id), "Complete CDDM pool")
    pools = defaultdict(lambda: defaultdict(list))
    groups = {}
    for i, r in sample.items():
        task = r["task"]
        if task not in TARGETS:
            continue
        crop, disease = labels(r)
        group = (task, crop)
        state = (
            disease
            if task == "disease_identification"
            else ("healthy" if disease == "healthy" else "diseased")
        )
        groups[i] = group
        pools[group][state].append(i)
    rng = random.Random(ORDER_SEED)
    orders = {}
    cursors = Counter()
    uses = Counter()
    for group, buckets in sorted(pools.items()):
        orders[group] = sorted(buckets)
        rng.shuffle(orders[group])
        for k in sorted(buckets):
            rng.shuffle(buckets[k])
    candidate = []
    for batch in control:
        updated = []
        for i in batch:
            group = groups.get(i)
            if group is None or len(orders[group]) < 2:
                updated.append(i)
                continue
            state = orders[group][cursors[group] % len(orders[group])]
            pool = pools[group][state]
            selected = pool[uses[group, state] % len(pool)]
            d.require(records[i]["task"] == records[selected]["task"], "Task remains at same slot")
            cursors[group] += 1
            uses[group, state] += 1
            updated.append(selected)
        candidate.append(updated)
    return {"control": control, "candidate": candidate}


def payload(c):
    _, directory, records, plans = balance.prepared(source(c))
    control = plans["candidate"][:UPDATES]
    d.require(
        len(control) == UPDATES
        and all(
            len(b) == 32 and sum(records[i]["source"] == "cddm" for i in b) == 8 for b in control
        ),
        "Original matched 25:75 batches",
    )
    new = matched_plans(records, control, manifest(c, "cddm_train"))
    return {
        "records.json": records,
        "plans.json": new,
        **{
            n: d.read(directory / n)
            for n in ("references.json", "generation_inputs.json", "chunk_hashes.json")
        },
    }


def prepare(c, out):
    validate(c)
    value = payload(c)
    out.mkdir(parents=True)
    for key, val in value.items():
        durable_json(out / key, val)
    plans = value["plans.json"]
    report = {
        "status": "CPU_DATA_CONTRACT_PASS",
        "experiment_id": TRIAL,
        "model_calls": 0,
        "evidence": {n: d.digest(out / n) for n in value},
        "changed_cddm_slots": sum(
            i != j for a, b in zip(plans["control"], plans["candidate"]) for i, j in zip(a, b)
        ),
        "updates_per_arm": UPDATES,
        "exposures_per_arm": UPDATES * 32,
    }
    durable_json(out / "ready.json", report)
    return report


def prepared(c):
    r = d.checked(ROOT, c["prepared_data"])
    saved = d.read(r)
    value = payload(c)
    d.require(
        saved["status"] == "CPU_DATA_CONTRACT_PASS"
        and saved["experiment_id"] == TRIAL
        and set(saved["evidence"]) == set(value)
        and all(
            d.digest(r.parent / n) == saved["evidence"][n] and d.read(r.parent / n) == x
            for n, x in value.items()
        ),
        "Rebuild matched Train/Dev schedules",
    )
    return saved, r.parent, value["records.json"], value["plans.json"]


def _literal(text, concepts):
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer

    t = normalize_vqa_answer(text)
    hits = []
    if re.search(r"\b(?:not|no|rather than|possibly|might be)\b", t):
        return None
    for k in concepts:
        for m in re.finditer(r"(?<!\w)" + re.escape(normalize_vqa_answer(k)) + r"(?!\w)", t):
            hits.append((m.start(), m.end(), k))
    keys = {
        k for i, j, k in hits if not any(x <= i and y >= j and (i, j) != (x, y) for x, y, _ in hits)
    }
    return next(iter(keys)) if len(keys) == 1 else None


def _health(text):
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer

    t = normalize_vqa_answer(text)
    if re.search(r"\b(?:not healthy|unhealthy)\b", t):
        return "diseased"
    if re.search(r"\b(?:not infected|no (?:signs?|symptoms?) of disease|free of disease)\b", t):
        return "healthy" if not re.search(r"\bdiseased\b", t) else None
    yes = bool(re.search(r"\bhealthy\b", t))
    no = bool(re.search(r"\b(?:diseased|infected|afflicted|showing signs of disease)\b", t))
    return "healthy" if yes and not no else "diseased" if no and not yes else None


def diagnostics(c, refs, raw):
    from agrimoe.evaluation.formal_vlm import score_prediction_rows

    dev = {"cddm::" + r["question_id"]: r for r in manifest(c, "cddm_dev")}
    train = manifest(c, "cddm_train")
    concepts = sorted({labels(r)[1] for r in [*train, *dev.values()]})
    d.require(
        {r["sample_id"] for r in refs if r["dataset"] == "cddm"} == set(dev),
        "Original CDDM Development identities",
    )
    result = {}
    for arm, pred in raw.items():
        counts = Counter()
        denom = Counter()
        short = []
        for r, p in zip(refs, pred):
            i = r["sample_id"]
            d.require(i == p["sample_id"], "Development prediction identity")
            if r["dataset"] == "plantexpertvqa" and r["answer_mode"] == "short":
                short.append({**r, "prediction": p["prediction"]})
            if i not in dev:
                continue
            task = dev[i]["task"]
            disease = labels(dev[i])[1]
            if task == "disease_identification" and _literal(r["reference"], concepts) == disease:
                denom["disease"] += 1
                counts["disease"] += _literal(p["prediction"], concepts) == disease
            if task == "health_assessment":
                state = "healthy" if disease == "healthy" else "diseased"
                if _health(r["reference"]) == state:
                    denom[state] += 1
                    counts[state] += _health(p["prediction"]) == state
        d.require(
            dict(denom) == {"disease": 144, "healthy": 32, "diseased": 156},
            "Frozen semantic Dev denominators",
        )
        result[arm] = {
            "counts": dict(counts),
            "denominators": dict(denom),
            **{k: counts[k] / denom[k] for k in denom},
            "plant_short": score_prediction_rows(short)["micro"]["exact_match"],
        }
    return result


def checks(metrics, diagnostic):
    c, d, b = (diagnostic[k] for k in ("candidate", "control", "baseline"))

    def plant(arm):
        return metrics[arm]["by_dataset"]["plantexpertvqa"]["macro_task"]["token_f1"]

    return {
        "effect": {
            "disease_gain_ge_02": c["disease"]
            >= max(b["disease"], d["disease"]) + GATES["minimum_disease_gain"],
            "healthy_improves": c["healthy"] > max(b["healthy"], d["healthy"]),
        },
        "protection": {
            "diseased_retained": c["diseased"]
            >= max(b["diseased"], d["diseased"]) - GATES["maximum_retention_drop"],
            "plant_macro_f1_retained": plant("candidate")
            >= max(plant("baseline"), plant("control")) - GATES["maximum_retention_drop"],
            "plant_short_retained": c["plant_short"]
            >= max(b["plant_short"], d["plant_short"]) - GATES["maximum_retention_drop"],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepare-dir", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(d.read(args.config), args.prepare_dir))
