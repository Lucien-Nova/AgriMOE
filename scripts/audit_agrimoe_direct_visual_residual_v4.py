"""CPU request/optimizer/checkpoint/scoring audit; no independent full-model replay."""

from __future__ import annotations

import math

from scripts import agrimoe_direct_residual_protocol_v4 as p
from scripts.audit_agrimoe_mean_residual_v1 import score
from scripts.audit_agrimoe_prefix_ablation_v1 import _compare


def check_reports(reports, names, states, updates=128):
    p.shared.require(
        len(reports) == updates and set(states) == set(names), "Step/optimizer names"
    )
    previous = {n: 0 for n in names}
    for index, report in enumerate(reports):
        p.shared.require(
            report["step"] == index + 1
            and report["backward_calls"] == 4
            and report["optimizer_updates"] == 1
            and len(report["micro_losses"]) == 4,
            "Step report",
        )
        p.shared.require(
            all(
                isinstance(v, (int, float)) and math.isfinite(v) and v >= 0
                for v in report["micro_losses"]
            ),
            "Micro losses",
        )
        unused = report["parameters_without_gradient"]
        p.shared.require(
            len(unused) == len(set(unused)) and set(unused) <= set(names),
            "Unused parameters",
        )
        expected = {n: previous[n] + int(n not in unused) for n in names}
        p.shared.require(
            report["optimizer_parameter_steps"] == expected,
            "Persistent optimizer increment",
        )
        p.shared.require(
            0 <= report["grad_norm_after_clip"] <= 1.00001
            and math.isfinite(report["grad_norm_before_clip"]),
            "Gradient clipping",
        )
        previous = expected
    import torch

    for name, values in states.items():
        p.shared.require(
            float(values.get("step", 0)) == previous[name], "Final optimizer steps"
        )
        p.shared.require(
            all(
                not isinstance(v, torch.Tensor) or torch.isfinite(v).all()
                for v in values.values()
            ),
            "Nonfinite optimizer state",
        )


def expected_trace(train_rows=64, probe_rows=16, updates=128):
    p.shared.require(
        all(type(v) is int and v > 0 for v in (train_rows, probe_rows, updates)),
        "Trace dimensions",
    )
    rows = [("gen", "parent", "correct", i) for i in range(probe_rows)]
    for arm in ("control", "candidate"):
        rows += [("train", arm, "correct", i) for i in range(updates * 4)]
        rows += [
            ("gen", arm, c, i)
            for c in ("correct", "zero_visual", "wrong_visual")
            for i in range(probe_rows)
        ]
    return rows


def audit(config, config_sha):
    out = p.validate(config, True)
    pro, receipt = p.shared.verify_seal_and_receipt(config, config_sha, out, p.SEALED)
    import torch

    from scripts.audit_agrimoe_visual_features_v1 import extract_pack

    roles = p.shared.read(
        p.shared.legacy.checked(config["bindings"]["optimizer_audit"])
    )["trainable_names"]
    parent = torch.load(
        p.shared.legacy.checked(config["bindings"]["parent"]),
        map_location="cpu",
        weights_only=False,
    )["trainable_model"]
    pack = torch.load(
        p.shared.legacy.checked(config["bindings"]["train_pack"]),
        map_location="cpu",
        weights_only=False,
    )
    extract_pack(pack)
    from transformers import AutoTokenizer
    from scripts.agrimoe_direct_residual_order_v4 import audit_targets

    source = p.shared.read(p.shared.legacy.checked(config["bindings"]["source_config"]))
    from pathlib import Path

    root = Path(source["qwen"]["path"])
    for filename, sha in source["qwen"]["files"].items():
        if filename.startswith("tokenizer") or filename in (
            "vocab.json",
            "merges.txt",
            "config.json",
        ):
            p.shared.legacy.checked({"path": str(root / filename), "sha256": sha})
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    audit_targets(
        p.shared.read(out / "private_training_target_receipts.json"),
        p.shared.read(out / "private_train_order.json"),
        pack,
        tokenizer,
        config["training"]["seed"],
    )
    from scripts.agrimoe_visual_semantic_targets_v1 import audit_targets as audit_semantic, audit_components
    audit_semantic(config, pack, out)
    components = p.shared.read(out / "private_loss_components.json")
    semantic = p.shared.read(out / "private_semantic_receipts.json")
    order = p.shared.read(out / "private_train_order.json")
    import torch
    saved_targets = torch.load(out / "private_semantic_targets.pt", map_location="cpu", weights_only=False)
    spec = saved_targets["spec"]
    p.shared.require(set(semantic) == {"control", "candidate"}, "Semantic receipt arms")
    for arm in ("control", "candidate"):
        expected_semantic = []
        for index in order:
            row = pack["metadata"]["train"][index]
            expected_semantic.append({"sample_id": row["sample_id"],
                                     "target": spec["classes"][row["source"]].index(row["entity"]),
                                     "table_sha256": p.shared.legacy.fingerprint({"table": saved_targets["tables"][row["source"]]}),
                                     "weight": p.TRAINING["semantic_weight_" + arm]})
        p.shared.require(semantic[arm] == expected_semantic, "Actual semantic targets differ")
    refs = p.shared.read(out / "private_references.json")
    expected_refs = [
        {"sample_id": m["sample_id"], "source": m["source"], "reference": s.answer}
        for m, s in zip(pack["metadata"]["probe"], pack["probe"])
    ]
    p.shared.require(refs == expected_refs, "Pinned references differ")
    trace = p.shared.read(out / "request_trace.json")
    expected = expected_trace()
    p.shared.require(len(trace) == len(expected) == 1136, "Request count")
    total = {"stage2": 0, "train_lm": 0, "gen_lm": 0, "generation_requests": 0}
    for row, (kind, arm, condition, position) in zip(trace, expected):
        p.shared.require(
            (row["kind"], row["arm"], row["condition"], row["position"])
            == (kind, arm, condition, position)
            and type(row["stage2"]) is int
            and row["stage2"] == 1
            and type(row["lm"]) is int
            and (row["lm"] == 1 if kind == "train" else 1 <= row["lm"] <= 96),
            "Request identity/work",
        )
        total["stage2"] += 1
        total["train_lm" if kind == "train" else "gen_lm"] += row["lm"]
        total["generation_requests"] += int(kind == "gen")
    p.shared.require(
        total["train_lm"] == 1024
        and total["generation_requests"] == 112
        and total["gen_lm"] <= 10752,
        "Model budget",
    )
    runtime = p.shared.read(out / "runtime.json")
    p.shared.require(
        runtime["gpu_uuid"] == config["resource"]["gpu_uuid"]
        and runtime["peak_reserved_bytes"] <= 20 * 1024 ** 3
        and runtime["optimizer_updates"] == 256
        and runtime["backward_calls"] == 1024,
        "Runtime",
    )
    p.shared.require(
        runtime["arms"]["control"]["initial_full"]
        == runtime["arms"]["candidate"]["initial_full"],
        "Common initial model",
    )
    reports = p.shared.read(out / "private_step_reports.json")
    details = {}
    for arm in ("control", "candidate"):
        saved = torch.load(out / (arm + ".pt"), map_location="cpu", weights_only=False)
        values = saved["trainable_model"]
        extra = p.shared.prior.EXTRA_NAME
        p.shared.require(
            set(values) == set(parent) | {extra}
            and (bool((values[extra] == 0).all()) if arm == "control"
                 else bool((values[extra] != 0).any())),
            "Checkpoint topology/zero residual",
        )
        active = roles["bridge"] + roles["lora"]
        if arm == "candidate":
            active = active + [extra]
        r = runtime["arms"][arm]
        p.shared.require(
            r["active_names"] == active and r["frozen_before"] == r["frozen_after"],
            "Roles/frozen reports",
        )
        p.shared.require(
            all(torch.equal(values[n], parent[n]) for n in parent if n not in active),
            "Frozen small-bank value changed",
        )
        p.shared.require(
            all(torch.isfinite(v).all() for v in values.values()),
            "Nonfinite checkpoint",
        )
        p.shared.require(
            r["active_before"] != r["active_after"]
            and r["active_after"]
            == p.shared.legacy.fingerprint({n: values[n] for n in active}),
            "Active delta",
        )
        p.shared.require(
            r["trainable_elements"] == sum(values[n].numel() for n in active),
            "Parameter count",
        )
        check_reports(reports[arm], active, saved["optimizer_states"])
        expected_groups = [{"names": roles["bridge"] + roles["lora"], "lr": 1e-5,
                            "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8}]
        if arm == "candidate":
            expected_groups.append({"names": [extra], "lr": config["training"]["residual_learning_rate"], "weight_decay": 0.01,
                                    "betas": [0.9, 0.999], "eps": 1e-8})
        p.shared.require(all(row["optimizer_groups"] == expected_groups
                             for row in reports[arm]), "Optimizer groups differ")
        audit_components(components[arm], reports[arm], p.TRAINING["semantic_weight_" + arm])
        details[arm] = {
            "trainable_elements": r["trainable_elements"],
            "direct_visual_residual_l2": float(values[extra].double().norm()),
            "first_update_loss": sum(reports[arm][0]["micro_losses"]) / 4,
            "last_update_loss": sum(reports[arm][-1]["micro_losses"]) / 4,
            "lora_changed": any(
                not torch.equal(values[n], parent[n]) for n in roles["lora"]
            ),
        }
        p.shared.require(
            details[arm]["lora_changed"] is True, "LoRA change scope"
        )
    raw = p.shared.read(out / "private_raw_generations.json")
    independent = score(raw, refs)
    measured = p.shared.read(out / "metrics.json")
    _compare(measured, independent)
    summary = {
        "status": "CPU_AUDIT_PASS",
        "metrics_and_gate": independent,
        "training": details,
        "target_receipts_verified": 1024,
        "semantic_receipts_verified": 1024,
        "train_loss_aggregates": {arm: {
            "mean_ce": sum(r["ce"] for r in components[arm]) / 512,
            "mean_auxiliary": sum(r["auxiliary"] for r in components[arm]) / 512,
        } for arm in ("control", "candidate")},
        "budget": total,
        "optimizer_updates": 256,
        "backward_calls": 1024,
        "source_commit": pro["project_commit"],
        "controller_commit": pro["controller_commit"],
        "config_sha256": config_sha,
        "elapsed_seconds": receipt["elapsed_seconds"],
        "peak_reserved_bytes": runtime["peak_reserved_bytes"],
        "promote": False,
        "claim_sota": False,
        "independent_confirmation": False,
    }
    p.shared.write(out / "audit_summary.json", summary)
    return summary
