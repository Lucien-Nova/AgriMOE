"""CPU reconstruction of formal residual evidence, not independent GPU replay."""

from __future__ import annotations

import math
import os

import torch

from scripts import agrimoe_formal_residual_v1 as c
from scripts.agrimoe_plant_answer_pack_v1 import entity_record, visual_sha
from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint


def check_reports(reports, names, states, counts, groups):
    c.require(len(reports) == len(counts) and set(states) == set(names), "Optimizer names/count")
    previous = dict.fromkeys(names, 0)
    for step, (report, count) in enumerate(zip(reports, counts), 1):
        c.require(
            report["step"] == step
            and report["optimizer_updates"] == 1
            and report["backward_calls"] == count
            and len(report["micro_losses"]) == count,
            "Update report",
        )
        c.require(
            all(
                type(v) in (float, int) and math.isfinite(v) and v >= 0
                for v in report["micro_losses"]
            ),
            "Finite losses",
        )
        unused = report["parameters_without_gradient"]
        c.require(
            len(unused) == len(set(unused)) and set(unused) <= set(names), "Unused parameters"
        )
        previous = {name: previous[name] + int(name not in unused) for name in names}
        c.require(
            report["optimizer_parameter_steps"] == previous, "Persistent optimizer increments"
        )
        c.require(
            math.isfinite(report["grad_norm_before_clip"])
            and 0 <= report["grad_norm_after_clip"] <= 1.00001,
            "Gradient clipping",
        )
        c.require(report["optimizer_groups"] == groups, "Optimizer groups")
    for name, values in states.items():
        c.require(float(values.get("step", 0)) == previous[name], "Final optimizer step")
        c.require(
            all(
                not isinstance(v, torch.Tensor) or bool(torch.isfinite(v).all())
                for v in values.values()
            ),
            "Finite optimizer states",
        )


def check_evidence(out, config, trial, cache, parent, roles, tokenizer, spec, tables):
    """Inputs have already been hash checked and semantic tables rebuilt by audit()."""
    from scripts.agrimoe_mean_residual_protocol_v1 import EXTRA_NAME

    train, dev = cache["train"], cache["calibration"]
    c.validate_samples(train, dev)
    batches = c.schedule(
        trial["seed"],
        len(train),
        config["training"]["epochs"],
        config["training"]["gradient_accumulation"],
    )
    order = [i for batch in batches for i in batch]
    training = c.read(out / "private_training.json")
    c.require(
        training["order"] == order
        and training["train_count"] == len(train)
        and training["sample_exposures"] == len(order),
        "Train order/count receipt",
    )
    initial = torch.load(out / "initial_bank.pt", map_location="cpu", weights_only=False)
    c.require(
        set(initial["trainable_model"]) == set(parent)
        and all(torch.equal(initial["trainable_model"][n], v) for n, v in parent.items())
        and initial["initial_fingerprint"] == fingerprint(parent),
        "Initial bank",
    )
    saved_targets = torch.load(
        out / "private_semantic_targets.pt", map_location="cpu", weights_only=False
    )
    c.require(
        saved_targets["spec"] == spec
        and set(saved_targets["tables"]) == set(tables)
        and all(torch.equal(saved_targets["tables"][k], v) for k, v in tables.items()),
        "Semantic tables",
    )
    targets = []
    for sample in train:
        record = entity_record(sample)
        target, table_sha = None, None
        if record and record["entity"] in spec["classes"][record["source"]]:
            target = spec["classes"][record["source"]].index(record["entity"])
            table_sha = fingerprint({"table": tables[record["source"]]})
        targets.append(
            {
                "sample_id": sample.stage2.sample_id,
                "answer_token_ids": tokenizer.encode(
                    sample.answer, add_special_tokens=False, truncation=True, max_length=256
                )
                + [tokenizer.eos_token_id],
                "semantic_target": target,
                "table_sha256": table_sha,
                "visual_sha256": visual_sha(sample),
            }
        )
    trace = c.read(out / "request_trace.json")
    budget = c.validate_trace(trace, batches, len(dev))
    runtime = c.read(out / "runtime.json")
    c.require(
        all(runtime[k] == v for k, v in budget.items())
        and runtime["gpu_uuid"] == trial["gpu_uuid"]
        and 0 <= runtime["peak_reserved_bytes"] <= config["resource"]["allocator_cap_bytes"],
        "Runtime budget",
    )
    c.require(
        runtime["arms"]["control"]["initial_full"] == runtime["arms"]["candidate"]["initial_full"],
        "Common initialization",
    )
    for arm in c.ARMS:
        saved = torch.load(out / f"{arm}.pt", map_location="cpu", weights_only=False)
        values = saved["trainable_model"]
        names = roles["bridge"] + roles["lora"] + ([EXTRA_NAME] if arm == "candidate" else [])
        c.require(
            set(values) == set(parent)
            and all(
                v.shape == parent[n].shape
                and v.dtype == parent[n].dtype
                and bool(torch.isfinite(v).all())
                for n, v in values.items()
            ),
            "Checkpoint topology/finite",
        )
        c.require(
            all(torch.equal(v, parent[n]) for n, v in values.items() if n not in names),
            "Frozen bank changed",
        )
        c.require(
            bool((values[EXTRA_NAME] == 0).all())
            if arm == "control"
            else bool((values[EXTRA_NAME] != 0).any()),
            "Residual change scope",
        )
        r = runtime["arms"][arm]
        c.require(
            r["active_names"] == names
            and r["optimizer_steps"] == len(batches)
            and r["sample_exposures"] == len(order)
            and r["frozen_before"] == r["frozen_after"]
            and r["active_before"] == fingerprint({n: parent[n] for n in names})
            and r["active_after"] == fingerprint({n: values[n] for n in names})
            and r["active_before"] != r["active_after"],
            "Arm integrity",
        )
        c.require(
            any(not torch.equal(values[n], parent[n]) for n in roles["lora"]), "LoRA unchanged"
        )
        group = {"lr": 1e-5, "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8}
        groups = [{**group, "names": roles["bridge"] + roles["lora"]}]
        if arm == "candidate":
            groups.append({**group, "names": [EXTRA_NAME], "lr": 1e-3})
        reports = training["reports"][arm]
        check_reports(reports, names, saved["optimizer_states"], list(map(len, batches)), groups)
        receipts = training["target_receipts"][arm]
        losses = [loss for report in reports for loss in report["micro_losses"]]
        c.require(len(receipts) == len(order), "Target receipt count")
        for position, (row, index, loss) in enumerate(zip(receipts, order, losses)):
            c.require(
                row["position"] == position and all(row[k] == v for k, v in targets[index].items()),
                "Original target receipt",
            )
            c.require(
                all(
                    type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] >= 0
                    for k in ("ce", "auxiliary", "total")
                )
                and row["total"] == loss
                and math.isclose(
                    row["total"], row["ce"] + 0.1 * row["auxiliary"], rel_tol=2e-6, abs_tol=2e-6
                )
                and (row["semantic_target"] is not None or row["auxiliary"] == 0),
                "Loss components",
            )
    refs = c.read(out / "private_references.json")
    c.require(refs == c.reference_rows(dev), "Pinned Development references")
    donors = c.donor_indices(dev)
    donor_ids = {sid: dev[index].stage2.sample_id for sid, index in donors.items()}
    c.require(c.read(out / "private_donors.json") == donor_ids, "Observable donors")
    visuals = c.read(out / "private_visual_receipts.json")
    expected_visuals = []
    from dataclasses import replace

    for group in c.GROUPS:
        arm, condition = group.split("_", 1)
        for position, sample in enumerate(dev):
            if condition == "zero_visual":
                value = replace(
                    sample,
                    stage2=replace(
                        sample.stage2, visual_tokens=torch.zeros_like(sample.stage2.visual_tokens)
                    ),
                )
            elif condition == "wrong_visual":
                value = dev[donors[sample.stage2.sample_id]]
            else:
                value = sample
            expected_visuals.append(
                {
                    "arm": arm,
                    "condition": condition,
                    "position": position,
                    "sample_id": sample.stage2.sample_id,
                    "visual_sha256": visual_sha(value),
                }
            )
    c.require(visuals == expected_visuals, "Generation visual receipts")
    raw = c.read(out / "private_predictions.json")
    c.require(set(raw) == set(c.GROUPS), "Generation groups")
    for group in c.GROUPS:
        c.require(
            len(raw[group]) == len(dev)
            and all(
                set(row) == {"sample_id", "prediction"}
                and row["sample_id"] == ref["sample_id"]
                and isinstance(row["prediction"], str)
                for row, ref in zip(raw[group], refs)
            ),
            "Prediction identity/order",
        )
    return budget


def audit(config, trial, out, config_sha):
    c.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU visibility required")
    c.validate(config, ready=True)
    receipt = c.verify(out, config, trial, config_sha)
    from scripts import agrimoe_direct_residual_protocol_v4 as old
    from scripts.agrimoe_visual_semantic_targets_v1 import audit_targets
    from scripts.train_agrimoe_direct_residual_formal_v1 import _load_cache

    parent_config = c.read(c.checked(config["parent_registration"]))
    old.validate(parent_config, True)
    paths = {k: old.shared.legacy.checked(v) for k, v in parent_config["bindings"].items()}
    parent = torch.load(paths["parent"], map_location="cpu", weights_only=False)["trainable_model"]
    from scripts.agrimoe_mean_residual_protocol_v1 import EXTRA_NAME

    initial = torch.load(out / "initial_bank.pt", map_location="cpu", weights_only=False)[
        "trainable_model"
    ]
    c.require(
        set(initial) == set(parent) | {EXTRA_NAME} and bool((initial[EXTRA_NAME] == 0).all()),
        "Initial residual bank",
    )
    parent = {**parent, EXTRA_NAME: torch.zeros_like(initial[EXTRA_NAME])}
    pack = torch.load(paths["train_pack"], map_location="cpu", weights_only=False)
    audit_targets(parent_config, pack, out)
    from transformers import AutoTokenizer

    source = c.read(paths["source_config"])
    tokenizer = AutoTokenizer.from_pretrained(source["qwen"]["path"], local_files_only=True)
    saved = torch.load(out / "private_semantic_targets.pt", map_location="cpu", weights_only=False)
    roles = c.read(paths["optimizer_audit"])["trainable_names"]
    budget = check_evidence(
        out,
        config,
        trial,
        _load_cache(config),
        parent,
        roles,
        tokenizer,
        saved["spec"],
        saved["tables"],
    )
    return {
        "status": "CPU_AUDIT_PASS",
        "trial_id": trial["trial_id"],
        "budget": budget,
        "development_count": config["evaluation"]["count"],
        "receipt_elapsed_seconds": receipt["elapsed_seconds"],
        "measurement_seal_sha256": c.digest(out / "measurement_seal.json"),
        "completion_receipt_sha256": c.digest(out / "completion_receipt.json"),
        "limitation": "CPU receipts and banks; not independent full GPU replay",
    }
