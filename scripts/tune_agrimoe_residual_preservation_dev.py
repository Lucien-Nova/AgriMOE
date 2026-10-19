#!/usr/bin/env python3
"""Train-only gate post-training; inherited token-MoE weights must remain unchanged."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

from scripts import evaluate_agrimoe_canonical_contract_dev as canonical
from scripts import run_gpu2_shared_agrimoe_v2 as resource
from scripts import tune_agrimoe_public_routes_micro2 as profile
from scripts.agrimoe_bounded_residual_gate import (
    install_bounded_residual_gates,
    inherited_parameters,
)
from scripts.native_streaming_frozen_guard import parameter_fingerprint
from scripts.resume_native_dense_gpu4_confirmation import atomic_json
from scripts.prepare_w35_candidate_head_pilot import digest

ROOT = profile.pilot.ROOT
ARMS = ("global", "public_task")
BUDGET = {
    "updates_per_arm": 32,
    "train_exposures_per_arm": 4096,
    "micro_batch": 2,
    "accumulation": 64,
    "effective_batch": 128,
    "development_samples": 256,
    "extra_optimizer_updates": 0,
}
TOKEN_SHA = "88944c9fcf02e2eb28dfacc8abc9baa9ed5a5c213265608fa349728382384476"


def read(path):
    return json.loads(path.read_text())


def checked(spec):
    p = Path(spec["path"])
    p = p if p.is_absolute() else ROOT / p
    if p.is_symlink() or digest(p) != spec["sha256"]:
        raise ValueError(f"Gate source artifact changed: {p}")
    return p


def validate(c, *, data=False):
    if (
        c.get("status") != "AGRIMOE_RESIDUAL_PRESERVATION_DEV_REGISTERED"
        or c.get("arms") != list(ARMS)
        or c.get("budget") != BUDGET
        or c.get("initial_gate") != 0.95
        or c.get("gate_lr") != 0.2
        or c.get("inherited_weights_frozen") is not True
        or c.get("loss") != "sample_mean_language_only"
        or c.get("test_allowed") is not False
        or c.get("independent_confirmation") is not False
        or c.get("gate_acceptance")
        != {
            "macro_gain_vs_global": 0.01,
            "macro_drop_vs_legacy_token": 0.01,
            "maximum_task_drop_vs_dense": 0.02,
            "promote": False,
        }
    ):
        raise PermissionError("Fixed gate-only scientific registration required")
    if (
        c.get("gpu_uuid") != resource.base.GPU2
        or c.get("user_authorized_sharing") is not True
        or c.get("memory_fraction") != 0.28
        or c.get("load_min_free_mib") != 17500
        or c.get("resident_min_free_mib") != 4000
        or not c.get("approved_owner_uids")
    ):
        raise PermissionError("Bounded registered GPU2 gate execution required")
    if c["source_science"] != {
        "path": str(canonical.CONFIG_REL),
        "sha256": canonical.CONFIG_SHA256,
    }:
        raise ValueError("Source science changed")
    for spec in c["implementation"]:
        checked(spec)
    if c["token_checkpoint"]["sha256"] != TOKEN_SHA:
        raise ValueError("Token-MoE parent changed")
    checked(c["token_checkpoint"])
    checked(c["legacy_canonical_protocol"])
    checked(c["legacy_canonical_comparison"])
    legacy = {a: read(checked(c["legacy_canonical_arms"][a])) for a in ["dense", "token_moe"]}
    for a, v in legacy.items():
        if v["arm"] != a or len(v["records"]) != 256 or v["optimizer_updates"] != 0:
            raise ValueError("Fixed canonical baseline incomplete")
    config, paths, selected = canonical.load_fixed_registration(
        checked(c["source_science"]), canonical.CONFIG_SHA256, verify_data=data
    )
    if data:
        from scripts.agrimoe_development_repair import sanitize_sample

        selected = {
            k: [sanitize_sample(s, format_question=True) for s in selected[k]]
            for k in ["train", "calibration"]
        }
        if [canonical.sample_identity(s) for s in selected["calibration"]] != config[
            "calibration_id_sha256"
        ]:
            raise ValueError("Development ordered IDs changed")
    return config, paths, selected, legacy


def load_token(paths):
    import torch
    from argparse import Namespace
    from agrimoe.data import ConceptVocabulary
    from scripts import run_agrimoe_track_b as builder
    from scripts import tune_agrimoe_adaptation_warmup_dev as parent

    builder.seed_everything(20260911)
    model = builder.build_model(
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
        model, parent.load_epoch1(paths["checkpoint"])
    )
    profile.pilot.configure_arm(model, "token_moe", 32)
    canonical.set_eval_capacity_factor(model, "token_moe")
    _, active = profile.pilot.parameter_groups(model, names, "token_moe")
    payload = torch.load(
        checked(
            {
                "path": "outputs/agrimoe_public_routes_dev_20261010_v3/token_moe/checkpoint_pilot.pt",
                "sha256": TOKEN_SHA,
            }
        ),
        map_location="cpu",
        weights_only=True,
    )
    tensors = payload["trainable_model"]
    expected = {n for values in active.values() for n in values}
    if set(tensors) != expected or payload["pilot_updates"] != 32:
        raise ValueError("Token tensor topology differs")
    current = model.state_dict()
    for name, tensor in tensors.items():
        if current[name].shape != tensor.shape or current[name].dtype != tensor.dtype:
            raise ValueError("Token tensor schema differs")
    result = model.load_state_dict(tensors, strict=False)
    if result.unexpected_keys or set(result.missing_keys) & expected:
        raise ValueError("Token restore incomplete")
    model.requires_grad_(False).eval()
    from scripts.agrimoe_development_repair import install_generation_repair

    install_generation_repair(model)
    return model


def train_step(model, opt, gates):
    import torch

    if any(p.requires_grad for p in inherited_parameters(model).values()):
        raise RuntimeError("Inherited parameter became trainable")
    before = [p.detach().clone() for p in gates]
    if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in gates):
        raise FloatingPointError("Gate gradient missing/nonfinite")
    grad = math.sqrt(sum(float(p.grad.double().square().sum()) for p in gates))
    if not math.isfinite(grad) or grad <= 0:
        raise RuntimeError("Aggregate gate gradient zero")
    norm = torch.nn.utils.clip_grad_norm_(gates, 1.0, error_if_nonfinite=True)
    opt.step()
    change = math.sqrt(
        sum(float((p.detach().double() - q.double()).square().sum()) for p, q in zip(gates, before))
    )
    if not math.isfinite(change) or change <= 0:
        raise RuntimeError("Gate update zero/nonfinite")
    if any(p.grad is not None for p in inherited_parameters(model).values()):
        raise RuntimeError("Inherited gradient populated")
    opt.zero_grad(set_to_none=True)
    return {"gate_grad_norm": grad, "gate_update_norm": change, "clipped": float(norm) > 1.0}


def run_arm(c, sha, arm, paths, data, legacy, out):
    import torch
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from scripts.evaluate_agrimoe_track_b_calibration import TaskBatchSampler

    resource.check_resources(c)
    torch.cuda.set_per_process_memory_fraction(c["memory_fraction"])
    model = load_token(paths)
    expected_fp = legacy["token_moe"]["weight_fingerprint_sha256"]
    before = parameter_fingerprint(dict(model.named_parameters()))
    if before != expected_fp:
        raise ValueError("Inherited model fingerprint differs")
    gates = install_bounded_residual_gates(model, arm, initial=c["initial_gate"])
    if sum(p.numel() for p in gates) != (12 if arm == "global" else 72):
        raise ValueError("Expected12decoder residual layers")
    optimizer = torch.optim.AdamW(gates, lr=c["gate_lr"], weight_decay=0.0)
    if optimizer.state:
        raise RuntimeError("Gate optimizer has stale moments")
    folder = out / arm
    folder.mkdir(exist_ok=False)
    atomic_json(
        folder / "optimizer_start.json",
        {
            "moment_entries": 0,
            "trainable_parameters": sum(p.numel() for p in gates),
            "inherited_weights_frozen": True,
            "gate_lr": c["gate_lr"],
            "initial_all_tasks": c["initial_gate"],
        },
    )
    collator = VisionLanguageCollator(ConceptVocabulary.load(paths["concept_vocabulary"]))
    optimizer.zero_grad(set_to_none=True)
    history = []
    for update in range(1, 33):
        resource.check_resources(c, resident=True)
        total = 0.0
        for micro in range(64):
            offset = (update - 1) * 128 + micro * 2
            batch = collator(data["train"][offset : offset + 2]).to("cuda:0")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(batch)
                values = result["per_sample_language_loss"]
                loss = values.mean()
            if values.shape != (2,) or not bool(torch.isfinite(loss)):
                raise FloatingPointError("Gate language loss invalid")
            (loss / 64).backward()
            total += float(loss.detach())
        audited = train_step(model, optimizer, gates)
        history.append(
            {
                "update": update,
                "exposures": update * 128,
                "language_loss": total / 64,
                **audited,
                "gate_values": [p.detach().sigmoid().cpu().tolist() for p in gates],
            }
        )
        atomic_json(folder / "updates.json", {"records": history}, replace=True)
        if update % 4 == 0:
            print("RESIDUAL_GATE_TRAIN", arm, update, update * 128, flush=True)
    after = parameter_fingerprint(inherited_parameters(model))
    if after != before:
        raise RuntimeError("Inherited weight bytes changed")
    state = {
        n: p.detach().cpu()
        for n, p in model.named_parameters()
        if n.endswith(".residual_gate_logits")
    }
    torch.save(
        {"gate_logits": state, "arm": arm, "source_token_sha256": TOKEN_SHA, "updates": 32},
        folder / "gate.pt",
    )
    records = [None] * 256
    with torch.no_grad():
        for indices in TaskBatchSampler(data["calibration"], 4):
            resource.check_resources(c, resident=True)
            subset = [data["calibration"][i] for i in indices]
            pred = model.generate(
                collator(subset).to("cuda:0"), max_new_tokens=96, min_new_tokens=2
            )
            if len(pred) != len(indices):
                raise ValueError("Gate development generation count differs")
            for i, s, v in zip(indices, subset, pred):
                records[i] = canonical.score_output(s, v)
    if any(r is None for r in records):
        raise ValueError("Gate development rows missing")
    if parameter_fingerprint(inherited_parameters(model)) != before:
        raise RuntimeError("Inherited weights changed during eval")
    summary = canonical.summarize(records)
    atomic_json(
        folder / "report.json",
        {
            "status": "GATE_TRAIN_AND_DEV_COMPLETE",
            "arm": arm,
            "records": records,
            "summary": summary,
            "budget": BUDGET,
            "inherited_fp_before": before,
            "inherited_fp_after": after,
            "config_sha256": sha,
            "gate_values": [p.detach().sigmoid().cpu().tolist() for p in gates],
            "new_gate_optimizer_updates": 32,
            "base_updates": 0,
            "test_forwards": 0,
            "promote": False,
        },
    )
    print("RESIDUAL_GATE_COMPLETE", arm, summary["macro_dataset_task_answer_token_f1"], flush=True)


def assemble(c, legacy, out):
    from agrimoe.evaluation.formal_vlm import paired_stratified_bootstrap

    reports = {a: read(out / a / "report.json") for a in ARMS}
    ids = [r["id_sha256"] for r in legacy["token_moe"]["records"]]
    for a, r in reports.items():
        if (
            r["arm"] != a
            or [x["id_sha256"] for x in r["records"]] != ids
            or r["summary"] != canonical.summarize(r["records"])
        ):
            raise ValueError("Gate report identity or summary differs")
        if r["inherited_fp_before"] != r["inherited_fp_after"] or r["budget"] != BUDGET:
            raise ValueError("Gate inherited/budget audit differs")
    task = reports["public_task"]["summary"]
    glob = reports["global"]["summary"]
    delta = task["macro_dataset_task_answer_token_f1"] - glob["macro_dataset_task_answer_token_f1"]
    base_delta = (
        task["macro_dataset_task_answer_token_f1"]
        - legacy["token_moe"]["summary"]["macro_dataset_task_answer_token_f1"]
    )
    minimum = min(
        task["groups"][k]["answer_token_f1"]
        - legacy["dense"]["summary"]["groups"][k]["answer_token_f1"]
        for k in task["groups"]
    )

    def paired(r):
        return [
            {
                "sample_id": x["id_sha256"],
                "dataset": x["dataset"],
                "task_category": str(x["task"]),
                "f1": x["numeric_f1"],
            }
            for x in r["records"]
        ]

    statistic = paired_stratified_bootstrap(
        paired(reports["public_task"]),
        paired(reports["global"]),
        metric="f1",
        repeats=2000,
        seed=20261011,
    )
    gates = {
        "gain_vs_global_ge_0_01": delta >= 0.01,
        "macro_not_down_vs_legacy_more_than_0_01": base_delta >= -0.01,
        "task_not_down_vs_dense_more_than_0_02": minimum >= -0.02,
        "paired_low_positive": statistic["ci95_lower"] > 0,
    }
    result = {
        "status": "RESIDUAL_GATE_DEV_COMPARISON_COMPLETE",
        "gates": gates,
        "development_gate_passed": all(gates.values()),
        "macro_delta_vs_global": delta,
        "macro_delta_vs_legacy_token": base_delta,
        "minimum_task_delta_vs_dense": minimum,
        "paired": statistic,
        "promote": False,
        "independent_confirmation": False,
        "extra_gate_training_budget_vs_legacy_acknowledged": True,
        "next_action": "REGISTER_NEW_UNTOUCHED_CONFIRMATION"
        if all(gates.values())
        else "NO_PROMOTION_RETURN_TO_TRAIN_DIAGNOSIS",
    }
    atomic_json(out / "comparison.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--mode", choices=["validate", "run", "assemble"], default="validate")
    p.add_argument("--arm", choices=ARMS)
    a = p.parse_args()
    c = read(checked({"path": str(a.config.resolve()), "sha256": a.sha256}))
    config, paths, data, legacy = validate(c, data=a.mode in ["validate", "run"])
    out = ROOT / c["output"]
    if a.mode == "validate":
        print("GATE_ONLY_FIXED_TRAIN_DEV_CPU_VALIDATED_NO_MODEL", flush=True)
        return
    if a.mode == "assemble":
        assemble(c, legacy, out)
        return
    if a.arm not in ARMS:
        raise ValueError("One gate arm per process required")
    resource.check_resources(c)
    if not out.exists():
        out.mkdir(exist_ok=False)
        atomic_json(out / "registration.json", c)
    elif read(out / "registration.json") != c:
        raise ValueError("Gate output registration differs")
    if (out / a.arm).exists():
        raise FileExistsError("Gate arm exists; no rerun")
    run_arm(c, a.sha256, a.arm, paths, data, legacy, out)


if __name__ == "__main__":
    main()
