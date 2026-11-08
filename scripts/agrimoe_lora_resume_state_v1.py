"""Explicit checkpoint restoration; never selects a checkpoint or starts a retry."""

from __future__ import annotations

import json
import random

import numpy as np
import torch

from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import compare_agrimoe_short_decode_v1 as d


def load_bank(model, names, parent, saved, batches, out, bindings):
    step, position = saved["completed_updates"], saved["data_position"]
    d.require(
        type(step) is int and 0 < step < len(batches) and step % 256 == 0,
        "Explicit complete periodic checkpoint required",
    )
    d.require(
        position == sum(map(len, batches[:step]))
        and saved["bindings"] == bindings
        and saved["automatic_resume"] is False,
        "Checkpoint data/bindings differ",
    )
    for file, field, count in [
        ("reports.jsonl", "reports_sha256", step),
        ("target_receipts.jsonl", "target_receipts_sha256", position),
    ]:
        path = out / file
        d.require(d.digest(path) == saved[field], "Checkpoint prefix hash differs")
        with path.open() as stream:
            rows = [json.loads(line) for line in stream]
        d.require(len(rows) == count, "Checkpoint prefix count differs")
        key = "step" if file == "reports.jsonl" else "position"
        start = 1 if key == "step" else 0
        d.require(
            [r[key] for r in rows] == list(range(start, count + start)),
            "Checkpoint prefix positions differ",
        )
        if key == "step":
            d.require(
                set(saved["optimizer_states"]) == set(names)
                and all(
                    float(saved["optimizer_states"][n].get("step", 0))
                    == rows[-1]["optimizer_parameter_steps"][n]
                    for n in names
                ),
                "Checkpoint AdamW counters differ from retained receipts",
            )
    bank, state = saved["trainable_model"], model.state_dict()
    d.require(set(bank) == set(parent) and set(names) <= set(bank), "Recovery bank whitelist")
    for name, value in bank.items():
        d.require(
            value.dtype == state[name].dtype
            and value.shape == state[name].shape
            and bool(torch.isfinite(value).all()),
            "Recovery bank topology/nonfinite",
        )
        if name not in names:
            d.require(
                torch.equal(value.cpu(), parent[name].cpu())
                and torch.equal(state[name].cpu(), parent[name].cpu()),
                "Recovery changed frozen bank",
            )
    with torch.no_grad():
        for name in names:
            state[name].copy_(bank[name])
    return step, position


def restore_optimizer(model, optimizer, stepper, names, saved):
    from scripts.train_agrimoe_lora_scale_v1 import optimizer_states

    optimizer.load_state_dict(saved["optimizer_state_dict"])
    d.require(
        len(optimizer.param_groups) == 1
        and optimizer.param_groups[0]["lr"] == 1e-5
        and optimizer.param_groups[0]["weight_decay"] == 0.01
        and optimizer.param_groups[0]["betas"] == (0.9, 0.999)
        and optimizer.param_groups[0]["eps"] == 1e-8,
        "Restored AdamW hyperparameters differ",
    )
    d.require(
        evidence.exact_tree(optimizer_states(model, optimizer, names), saved["optimizer_states"]),
        "Restored AdamW tensors differ",
    )
    parameters = dict(model.named_parameters())
    stepper.completed = saved["completed_updates"]
    stepper.steps = {n: int(optimizer.state.get(parameters[n], {}).get("step", 0)) for n in names}
    d.require(all(0 <= v <= stepper.completed for v in stepper.steps.values()), "AdamW step range")
    stepper._guard()
    return {n: v for n, v in stepper.steps.items()}


def restore_rng(saved, device):
    random.setstate(saved["python_rng"])
    np.random.set_state(saved["numpy_rng"])
    torch.set_rng_state(saved["cpu_rng"])
    if str(device).startswith("cuda"):
        d.require(saved["cuda_rng"] is not None, "CUDA RNG missing")
        torch.cuda.set_rng_state(saved["cuda_rng"])
    ns, wanted = np.random.get_state(), saved["numpy_rng"]
    d.require(
        random.getstate() == saved["python_rng"]
        and ns[0] == wanted[0]
        and np.array_equal(ns[1], wanted[1])
        and ns[2:] == wanted[2:]
        and torch.equal(torch.get_rng_state(), saved["cpu_rng"])
        and (
            not str(device).startswith("cuda")
            or torch.equal(torch.cuda.get_rng_state(), saved["cuda_rng"])
        ),
        "Restored RNG state differs",
    )
