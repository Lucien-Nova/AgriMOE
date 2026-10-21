"""Independent CPU seal, processor and precision-error audit for the registered study."""

from __future__ import annotations

from pathlib import Path

from scripts import diagnose_agrimoe_precision_contract_v1 as p


def summarize(evidence):
    import torch

    require = p.shared.require
    require(len(evidence) == 24, "Request count")
    positions = sorted({r["position"] for r in evidence})
    require(len(positions) == 4, "Row count")
    expected = {
        (a, c, i)
        for a in ("bf16", "fp32")
        for c in ("correct", "zero_visual", "wrong_visual")
        for i in positions
    }
    require(
        {(r["precision"], r["condition"], r["position"]) for r in evidence} == expected,
        "Request identities",
    )
    groups = {}
    for precision in ("bf16", "fp32"):
        counts = {"stage2": 0, "gen_lm": 0, "replay_lm": 0}
        errors, top1, passes, prefixes = [], 0, 0, []
        for row in [r for r in evidence if r["precision"] == precision]:
            ids, n = row["generated_ids"], row["counts"]
            require(
                n["stage2"] == 1 and 2 <= n["gen_lm"] <= 96 and ids.shape == (1, n["gen_lm"]),
                "Generation count",
            )
            steps = min(8, n["gen_lm"])
            require(
                n["replay_lm"] == steps
                and all(len(row[k]) == steps for k in ("raw", "processed", "replay")),
                "Replay count",
            )
            for k in counts:
                counts[k] += n[k]
            prefixes.append(row["prefix_equal"])
            for step, (raw, scores, replay) in enumerate(
                zip(row["raw"], row["processed"], row["replay"])
            ):
                require(
                    raw.shape == scores.shape == replay.shape
                    and raw.ndim == 2
                    and raw.shape[0] == 1
                    and torch.isfinite(raw).all()
                    and torch.isfinite(replay).all(),
                    "Nonfinite/shape",
                )
                expected_scores = raw.clone()
                history = ids[:, :step]
                old = expected_scores.gather(1, history)
                expected_scores.scatter_(1, history, torch.where(old < 0, old * 1.05, old / 1.05))
                if step == 0:
                    allowed = torch.zeros(raw.shape[-1], dtype=torch.bool)
                    allowed[list(row["allowed_first_ids"])] = True
                    expected_scores[:, ~allowed] = -torch.inf
                if step < 2:
                    expected_scores[:, row["eos_id"]] = -torch.inf
                valid = torch.isfinite(expected_scores)
                require(
                    torch.equal(valid, torch.isfinite(scores))
                    and torch.isneginf(scores[~valid]).all(),
                    "Processor masks",
                )
                require(
                    torch.allclose(expected_scores[valid], scores[valid], atol=2e-6, rtol=2e-7),
                    "Processor values",
                )
                require(torch.equal(scores.argmax(-1), ids[:, step]), "Greedy selection")
                diff = (raw - replay).abs()
                errors.append(float(diff.max()))
                top1 += int(torch.equal(raw.argmax(-1), replay.argmax(-1)))
                passes += int(
                    torch.all(
                        diff
                        <= p.SETTINGS[precision + "_atol"]
                        + p.SETTINGS[precision + "_rtol"] * replay.abs()
                    )
                )
        groups[precision] = {
            "counts": counts,
            "checked_steps": len(errors),
            "max_abs_logit_error": max(errors),
            "mean_step_max_error": sum(errors) / len(errors),
            "raw_top1_match_steps": top1,
            "within_registered_tolerance_steps": passes,
            "all_prefixes_equal": all(prefixes),
        }
    require(
        sum(v["counts"]["stage2"] for v in groups.values()) == 24
        and sum(v["counts"]["gen_lm"] for v in groups.values()) <= 2304
        and sum(v["counts"]["replay_lm"] for v in groups.values()) <= 192,
        "Total cap",
    )
    return {
        "precisions": groups,
        "fp32_contract_matches": groups["fp32"]["within_registered_tolerance_steps"]
        == groups["fp32"]["checked_steps"],
        "promote": False,
        "claim_sota": False,
        "independent_confirmation": False,
    }


def audit(config, config_sha):
    out = p.validate(config, True)
    pro, receipt = p.shared.verify_seal_and_receipt(config, config_sha, out, p.SEALED)
    source = p.shared.read(p.shared.legacy.checked(config["bindings"]["source_config"]))
    metadata_path = p.shared.legacy.checked(
        {
            "path": str(Path(source["qwen"]["path"]) / "generation_config.json"),
            "sha256": source["qwen"]["files"]["generation_config.json"],
        }
    )
    p.shared.require(p.shared.read(metadata_path)["repetition_penalty"] == 1.05, "Pinned processor")
    runtime = p.shared.read(out / "runtime.json")
    p.shared.require(
        runtime["gpu_uuid"] == config["resource"]["gpu_uuid"]
        and runtime["peak_reserved_bytes"] <= 20 * 1024**3
        and runtime["tf32_enabled"] is False
        and runtime["optimizer_updates"] == runtime["backward_calls"] == 0,
        "Runtime",
    )
    for precision in ("bf16", "fp32"):
        state = runtime["precisions"][precision]
        p.shared.require(state["state_before"] == state["state_after"], "State changed")
    p.shared.require(
        runtime["precisions"]["fp32"]["language_parameter_dtype"] == "torch.float32", "FP32 dtype"
    )
    import torch

    evidence = torch.load(out / "private_evidence.pt", map_location="cpu", weights_only=False)
    expected = [
        (a, c, i)
        for a in ("bf16", "fp32")
        for c in ("correct", "zero_visual", "wrong_visual")
        for i in runtime["chosen_positions"]
    ]
    p.shared.require(
        [(r["precision"], r["condition"], r["position"]) for r in evidence] == expected,
        "Request order",
    )
    summary = summarize(evidence)
    summary.update(
        status="CPU_AUDIT_PASS",
        source_commit=pro["project_commit"],
        controller_commit=pro["controller_commit"],
        config_sha256=config_sha,
        elapsed_seconds=receipt["elapsed_seconds"],
        peak_reserved_bytes=runtime["peak_reserved_bytes"],
        scope=(
            "Same parent;four consumed Train-derived probes;"
            "precision intervention is not model-quality evidence"
        ),
    )
    p.shared.write(out / "audit_summary.json", summary)
    return summary
