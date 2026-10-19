#!/usr/bin/env python3
"""Frozen Train-only contract probe: no optimizer, no calibration or Test inference."""
from __future__ import annotations
import argparse
import fcntl
import gc
import hashlib
import json
import subprocess
import sys
import shutil
from collections import defaultdict
from pathlib import Path

from scripts import tune_agrimoe_public_routes_micro2 as profile
from scripts import run_gpu2_shared_agrimoe_v2 as resources
from scripts.prepare_w35_candidate_head_pilot import digest
from scripts.resume_native_dense_gpu4_confirmation import atomic_json

ROOT = profile.pilot.ROOT
ARMS = profile.pilot.ARMS
CONDITIONS = (
    "raw_right_batch4",
    "raw_left_batch4",
    "formatted_right_batch4",
    "formatted_left_batch4",
    "raw_single",
    "oracle_train_only_right_batch4",
)
TRAIN_CONFIG = "configs/development/agrimoe_public_routes_dev_20261010_v3.json"
TRAIN_CONFIG_SHA = "230891d5328b0c7008fe414f762ce6f51397480d024d6ecc1a711d0826ae0a6b"


def checked(spec):
    p = Path(spec["path"])
    p = p if p.is_absolute() else ROOT / p
    if p.is_symlink() or digest(p) != spec["sha256"]:
        raise ValueError(f"Probe artifact changed: {p}")
    return p


def identity(sample):
    return hashlib.sha256(sample.stage2.sample_id.encode()).hexdigest()


def select_probe(train):
    from scripts.tune_agrimoe_adaptation_warmup_dev import stratum

    buckets = defaultdict(list)
    for sample in train:
        buckets[stratum(sample)].append(sample)
    if len(buckets) != 12:
        raise ValueError("Expected12 Train task strata")
    selected = []
    for key in sorted(buckets):
        group = sorted(
            buckets[key],
            key=lambda s: hashlib.sha256(
                ("contract-probe-v1|" + s.stage2.sample_id).encode()
            ).hexdigest(),
        )
        if len(group) < 8:
            raise ValueError("Insufficient Train task bucket")
        selected += group[:8]
    if len({identity(s) for s in selected}) != 96:
        raise ValueError("Train probe must have96 unique IDs")
    return selected


def validate_probe(c):
    if (
        c.get("status") != "AGRIMOE_TRAIN_CONTRACT_PROBE_REGISTERED"
        or c.get("optimizer_updates") != 0
        or c.get("sample_count") != 96
        or c.get("conditions") != list(CONDITIONS)
        or c.get("arms") != list(ARMS)
        or c.get("calibration_forwards") != 0
        or c.get("test_forwards") != 0
        or c.get("oracle_condition_deployable") is not False
        or c.get("train_registration") != {"path": TRAIN_CONFIG, "sha256": TRAIN_CONFIG_SHA}
    ):
        raise PermissionError("Fixed Train-only non-promoting probe registration required")
    if len(c["probe_id_sha256"]) != 96 or len(set(c["probe_id_sha256"])) != 96:
        raise ValueError("Probe identity count differs")
    for spec in c["implementation"]:
        checked(spec)
    for spec in c["checkpoints"].values():
        checked(spec)
    config = json.loads(checked(c["train_registration"]).read_text())
    with profile.micro2_profile() as pilot:
        # Pin and validate provenance/parent; do not select or infer on calibration records.
        from scripts import tune_agrimoe_adaptation_warmup_dev as warmup

        paths, _, _ = pilot.checked_inputs(config, verify_data=False)
        shas = {
            key: config["input_sha256"][
                next(alias for alias, registered in pilot.FILES.items() if registered == relative)
            ]
            for key, relative in warmup.FILES.items()
        }
        _, audit = warmup.checked_inputs(
            {"input_sha256": shas, "qwen_sha256": config["qwen_sha256"]}
        )
        from agrimoe.data.mmap_cache import load_private_mmap_cache
        from agrimoe.data.track_b import balanced_interleave
        from scripts.run_agrimoe_track_b import _split_by_dataset

        cache = load_private_mmap_cache(paths["cache"])
        if cache["provenance"] != audit["provenance"]:
            raise ValueError("Probe cache provenance differs")
        train = balanced_interleave(_split_by_dataset(cache["train"]), seed=pilot.SEED, epoch=1)[
            :4096
        ]
        if [warmup.id_digest(s) for s in train] != config["train_id_sha256"]:
            raise ValueError("Registered Train order differs")
        selected = select_probe(train)
        if [identity(s) for s in selected] != c["probe_id_sha256"]:
            raise ValueError("Registered96 IDs/order differ")
        query = json.loads(paths["query_config"].read_text())
        if query.get("use_text") is not False:
            raise ValueError(
                "Cached raw-question embeddings requireuse_text=false for format factor"
            )
    return paths, selected


def score_output(sample, prediction):
    from agrimoe.evaluation.formal_vlm import parse_prediction, normalize_vqa_answer, token_f1

    args = {
        "answer_mode": sample.answer_mode,
        "valid_letters": sample.valid_letters,
        "options": sample.options,
    }
    parsed = parse_prediction(prediction, **args)
    reference = parse_prediction(sample.answer, **args)
    return {
        "id_sha256": identity(sample),
        "dataset": sample.stage2.sample_id.split("::")[0],
        "task": sample.stage2.semantics.task_id,
        "answer_mode": sample.answer_mode,
        "token_f1": token_f1(prediction, sample.answer),
        "task_correct": float(bool(reference) and parsed == reference),
        "parse_failure": float(not parsed),
        "prediction_words": len(normalize_vqa_answer(prediction).split()),
        "prediction_sha256": hashlib.sha256(prediction.encode()).hexdigest(),
    }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[f'{row["dataset"]}::task_{row["task"]}'].append(row)
    metrics = ("token_f1", "task_correct", "parse_failure", "prediction_words")
    grouped = {
        key: {
            "count": len(values),
            **{m: sum(float(r[m]) for r in values) / len(values) for m in metrics},
        }
        for key, values in sorted(groups.items())
    }
    return {
        "count": len(rows),
        "groups": grouped,
        "macro_dataset_task_token_f1": sum(v["token_f1"] for v in grouped.values()) / len(grouped),
        "micro": {m: sum(float(r[m]) for r in rows) / len(rows) for m in metrics},
    }


def run_arm(c, paths, selected, arm, out):
    import torch
    from argparse import Namespace
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from scripts import run_agrimoe_track_b as model_api
    from scripts import tune_agrimoe_adaptation_warmup_dev as parent_api
    from scripts.agrimoe_development_repair import sanitize_sample, install_generation_repair
    from scripts.native_streaming_frozen_guard import FrozenStreamingGuard

    model_api.seed_everything(profile.pilot.SEED)
    resource = resources.check_resources(c)
    torch.cuda.set_per_process_memory_fraction(c["memory_fraction"])
    model = model_api.build_model(
        Namespace(
            **{
                k: paths[k]
                for k in ["qwen_model", "query_config", "moe_config", "concept_vocabulary"]
            }
        ),
        ConceptVocabulary.load(paths["concept_vocabulary"]),
        torch.device("cuda:0"),
    )
    names, common = profile.pilot._load_parent_and_restore(
        model, parent_api.load_epoch1(paths["checkpoint"])
    )
    if arm == "dense":
        profile.pilot.unwrap_dense(model, common)
    profile.pilot.configure_arm(model, arm, 32)
    _, active = profile.pilot.parameter_groups(model, names, arm)
    payload = torch.load(checked(c["checkpoints"][arm]), map_location="cpu", weights_only=True)
    expected = {n for values in active.values() for n in values}
    if (
        payload.get("arm") != arm
        or payload.get("pilot_updates") != 32
        or set(payload["trainable_model"]) != expected
    ):
        raise ValueError("Completed pilot checkpoint topology differs")
    tensors = payload["trainable_model"]
    current = model.state_dict()
    for name, tensor in tensors.items():
        if current[name].shape != tensor.shape or current[name].dtype != tensor.dtype:
            raise ValueError("Pilot parameter schema differs")
    result = model.load_state_dict(tensors, strict=False)
    if result.unexpected_keys or set(result.missing_keys) & expected:
        raise ValueError("Inexact pilot restore")
    model.requires_grad_(False).eval()
    guard = FrozenStreamingGuard(model)
    collator = VisionLanguageCollator(ConceptVocabulary.load(paths["concept_vocabulary"]))
    original_inputs = model._language_inputs
    results = {}
    rows_by_condition = {}
    for condition in CONDITIONS:
        resources.check_resources(c, resident=True)
        model._language_inputs = original_inputs
        if "_left_" in condition:
            install_generation_repair(model)
        oracle = condition.startswith("oracle_")
        formatted = condition.startswith("formatted_")
        rows = (
            selected
            if oracle
            else [sanitize_sample(s, format_question=formatted) for s in selected]
        )
        batch_size = 1 if condition == "raw_single" else 4
        scored = []
        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                resources.check_resources(c, resident=True)
                subset = rows[start : start + batch_size]
                batch = collator(subset).to("cuda:0")
                pred = model.generate(batch, max_new_tokens=96, min_new_tokens=2)
                if len(pred) != len(subset):
                    raise ValueError("Train probe generation count differs")
                scored += [score_output(sample, value) for sample, value in zip(subset, pred)]
        guard.check(full=True)
        rows_by_condition[condition] = scored
        results[condition] = summarize(scored)
        atomic_json(
            out / f"{arm}_{condition}.json",
            {
                "scope": "TRAIN_ONLY_FROZEN_CONTRACT_DIAGNOSTIC",
                "oracle_annotations": oracle,
                "oracle_condition_deployable": False,
                "weight_fingerprint_sha256": guard.sha256,
                "records": scored,
                "summary": results[condition],
            },
        )
        print(
            "TRAIN_CONTRACT_COMPLETE",
            arm,
            condition,
            results[condition]["macro_dataset_task_token_f1"],
            flush=True,
        )
    single = rows_by_condition["raw_single"]
    consistency = {
        condition: sum(
            a["prediction_sha256"] != b["prediction_sha256"]
            for a, b in zip(rows_by_condition[condition], single)
        )
        / 96
        for condition in ["raw_right_batch4", "raw_left_batch4"]
    }
    if "_language_inputs" in model.__dict__:
        delattr(model, "_language_inputs")
    del original_inputs, guard, model, current, active, result
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "conditions": results,
        "batch_mismatch_fraction_vs_single": consistency,
        "optimizer_updates": 0,
        "checkpoint_sha256": c["checkpoints"][arm]["sha256"],
        "train_only_not_generalization": True,
        "promote": False,
    }


def completed_arm(c, arm, out):
    results, rows_by_condition, fingerprints = {}, {}, set()
    for condition in CONDITIONS:
        value = json.loads((out / f"{arm}_{condition}.json").read_text())
        rows = value["records"]
        if (
            value.get("scope") != "TRAIN_ONLY_FROZEN_CONTRACT_DIAGNOSTIC"
            or value.get("oracle_annotations") != condition.startswith("oracle_")
            or value.get("oracle_condition_deployable") is not False
            or len(rows) != 96
            or [r["id_sha256"] for r in rows] != c["probe_id_sha256"]
            or value["summary"] != summarize(rows)
        ):
            raise ValueError("Completed Train probe identity/metric contract differs")
        fingerprints.add(value["weight_fingerprint_sha256"])
        results[condition], rows_by_condition[condition] = value["summary"], rows
    if len(fingerprints) != 1:
        raise ValueError("Frozen parameter fingerprint changed across conditions")
    single = rows_by_condition["raw_single"]
    mismatch = {
        condition: sum(
            a["prediction_sha256"] != b["prediction_sha256"]
            for a, b in zip(rows_by_condition[condition], single)
        )
        / 96
        for condition in ["raw_right_batch4", "raw_left_batch4"]
    }
    return {
        "conditions": results,
        "batch_mismatch_fraction_vs_single": mismatch,
        "optimizer_updates": 0,
        "checkpoint_sha256": c["checkpoints"][arm]["sha256"],
        "weight_fingerprint_sha256": fingerprints.pop(),
        "train_only_not_generalization": True,
        "promote": False,
    }


def import_dense(c, out):
    if set(c["imported_dense_conditions"]) != set(CONDITIONS):
        raise ValueError("Must preserve exactly six completed Dense conditions")
    for condition, spec in c["imported_dense_conditions"].items():
        shutil.copyfile(checked(spec), out / f"dense_{condition}.json")
    return completed_arm(c, "dense", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--validate", action="store_true")
    p.add_argument("--arm", choices=ARMS)
    a = p.parse_args()
    c = json.loads(checked({"path": str(a.config.resolve()), "sha256": a.sha256}).read_text())
    paths, selected = validate_probe(c)
    if a.validate:
        print("TRAIN_CONTRACT96_CPU_VALIDATED_NO_MODEL_FORWARD", flush=True)
        return
    out = ROOT / c["output"]
    if a.arm:
        if not out.is_dir() or any((out / f"{a.arm}_{cond}.json").exists() for cond in CONDITIONS):
            raise FileExistsError("Arm worker must not overwrite prior completed conditions")
        with profile.micro2_profile():
            run_arm(c, paths, selected, a.arm, out)
        print("ISOLATED_TRAIN_CONTRACT_ARM_COMPLETE", a.arm, flush=True)
        return
    with (ROOT / "logs/.agrimoe_train_contract_probe.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resources.check_resources(c)
        out.mkdir(exist_ok=False)
        atomic_json(out / "registration.json", c)
        results = {"dense": import_dense(c, out)}
        for arm in ARMS[1:]:
            resources.check_resources(c)
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "scripts.diagnose_agrimoe_train_contract",
                    "--config",
                    str(a.config.resolve()),
                    "--sha256",
                    a.sha256,
                    "--arm",
                    arm,
                ],
                cwd=ROOT,
                check=True,
            )
            results[arm] = completed_arm(c, arm, out)
        report = {
            "status": "TRAIN_CONTRACT_PROBE_COMPLETE",
            "results": results,
            "sample_count": 96,
            "optimizer_updates": 0,
            "calibration_forwards": 0,
            "test_forwards": 0,
            "oracle_condition_deployable": False,
            "independent_confirmation": False,
            "promote": False,
        }
        atomic_json(out / "report.json", report)
        print("TRAIN_CONTRACT_PROBE_COMPLETE_NO_PROMOTION", flush=True)


if __name__ == "__main__":
    main()
