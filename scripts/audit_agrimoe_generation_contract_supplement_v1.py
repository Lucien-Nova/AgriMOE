"""Post-hoc CPU supplement: original auditor omitted pinned repetition penalty.

Never relabel this as prospective audit success or change the original failed report.
"""

from __future__ import annotations

import os
from pathlib import Path

from scripts import agrimoe_campaign_20261021_v1 as campaign
from scripts import diagnose_agrimoe_generation_contract_v1 as protocol
from scripts.agrimoe_prefix_probe_protocol_v1 import digest, read, require, write


def summarize(evidence, repetition_penalty):
    import torch

    require(len(evidence) == 36, "Request count")
    metrics, selected = [], sorted({r["position"] for r in evidence})
    require(len(selected) == 4, "Position count")
    expected = [
        (arm, condition, i)
        for arm in protocol.ARMS
        for condition in protocol.CONDITIONS
        for i in selected
    ]
    # Selected positions are source-order in runner, which is checked separately below.
    require(
        sorted((r["arm"], r["condition"], r["position"]) for r in evidence) == sorted(expected),
        "Request identities",
    )
    require(
        len({(r["position"], r["source"]) for r in evidence}) == 4
        and all(sum(r["source"] == s for r in evidence) == 18 for s in ("cddm", "plantexpertvqa")),
        "Sources",
    )
    totals = {"stage2": 0, "gen_lm": 0, "replay_lm": 0}
    for row in evidence:
        counts, ids = row["counts"], row["generated_ids"]
        require(
            counts["stage2"] == 1
            and 2 <= counts["gen_lm"] <= 96
            and ids.shape == (1, counts["gen_lm"]),
            "Forward totals",
        )
        steps = min(8, counts["gen_lm"])
        require(
            counts["replay_lm"] == steps
            and all(len(row[k]) == steps for k in ("raw", "processed", "replay")),
            "Replay totals",
        )
        require(type(row["prefix_equal"]) is bool, "Prefix evidence type")
        for key in totals:
            totals[key] += counts[key]
        errors, matches, finite_checks = [], [], []
        for step, (raw, processed, teacher) in enumerate(
            zip(row["raw"], row["processed"], row["replay"])
        ):
            require(
                raw.ndim == 2
                and raw.shape[0] == 1
                and raw.shape == processed.shape == teacher.shape
                and torch.isfinite(raw).all()
                and torch.isfinite(teacher).all(),
                "Invalid logits",
            )
            expected_scores = raw.clone()
            history = ids[:, :step]
            if history.numel():
                old = expected_scores.gather(1, history)
                corrected = torch.where(old < 0, old * repetition_penalty, old / repetition_penalty)
                expected_scores.scatter_(1, history, corrected)
            if step == 0:
                allowed = torch.zeros(raw.shape[-1], dtype=torch.bool)
                allowed[list(row["allowed_first_ids"])] = True
                expected_scores[:, ~allowed] = -torch.inf
            if step < 2:
                expected_scores[:, row["eos_id"]] = -torch.inf
            finite = torch.isfinite(expected_scores)
            require(torch.equal(finite, torch.isfinite(processed)), "Fixed processor masks differ")
            require(
                torch.isneginf(expected_scores[~finite]).all()
                and torch.isneginf(processed[~finite]).all(),
                "Processor nonfinite values differ",
            )
            require(
                torch.allclose(expected_scores[finite], processed[finite], rtol=2e-7, atol=2e-6),
                "Fixed logits processors differ",
            )
            require(torch.equal(processed.argmax(-1), ids[:, step]), "Non-greedy token")
            difference = (raw - teacher).abs()
            errors.append(float(difference.max()))
            matches.append(bool(torch.equal(raw.argmax(-1), teacher.argmax(-1))))
            finite_checks.append(bool(torch.all(difference <= 0.125 + 0.01 * teacher.abs())))
        metrics.append(
            {
                "arm": row["arm"],
                "condition": row["condition"],
                "position": row["position"],
                "prefix_equal": row["prefix_equal"],
                "replay_steps": steps,
                "max_logit_absolute_error": max(errors),
                "raw_top1_matches": sum(matches),
                "tolerance_pass_steps": sum(finite_checks),
            }
        )
    require(
        totals["stage2"] == 36 and totals["gen_lm"] <= 3456 and totals["replay_lm"] <= 288,
        "Total cap",
    )
    sensitivity = {}
    for arm in protocol.ARMS:
        rows = [r for r in evidence if r["arm"] == arm]
        groups = {(r["condition"], r["position"]): r for r in rows}
        contrasts = []
        for i in selected:
            correct = groups[("correct", i)]
            for condition in ("zero_visual", "wrong_visual"):
                other = groups[(condition, i)]
                contrasts.append(
                    {
                        "first_raw_max_abs_difference": float(
                            (correct["raw"][0] - other["raw"][0]).abs().max()
                        ),
                        "same_generated_sequence": torch.equal(
                            correct["generated_ids"], other["generated_ids"]
                        ),
                    }
                )
        sensitivity[arm] = {
            "first_raw_logit_difference_min": min(
                r["first_raw_max_abs_difference"] for r in contrasts
            ),
            "first_raw_logit_difference_max": max(
                r["first_raw_max_abs_difference"] for r in contrasts
            ),
            "same_sequence_fraction": sum(r["same_generated_sequence"] for r in contrasts)
            / len(contrasts),
        }
    return {
        "visual_condition_contrasts": sensitivity,
        "requests": metrics,
        "totals": totals,
        "all_prefixes_equal": all(x["prefix_equal"] for x in metrics),
        "all_steps_within_tolerance": all(
            x["tolerance_pass_steps"] == x["replay_steps"] for x in metrics
        ),
        "max_logit_absolute_error": max(x["max_logit_absolute_error"] for x in metrics),
        "raw_top1_match_fraction": sum(x["raw_top1_matches"] for x in metrics)
        / totals["replay_lm"],
        "optimizer_updates": 0,
        "backward_calls": 0,
        "promote": False,
        "claim_sota": False,
        "independent_confirmation": False,
    }


def audit(config, config_sha):
    require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU audit visibility")
    out = protocol.validate(config, True)
    require(not (out / "failure.json").exists(), "Failed run")
    require(
        read(out / "registration.json") == config
        and digest(out / "registration.json") == config_sha,
        "Registration changed",
    )
    seal = read(out / "measurement_seal.json")
    require(
        seal["sealed_before_analysis"] is True and set(seal["artifacts"]) == set(protocol.SEALED),
        "Seal schema",
    )
    for name, expected in seal["artifacts"].items():
        require(digest(out / name) == expected, "Sealed evidence changed")
    pro = read(out / "provenance.json")
    require(
        pro["config_sha256"] == config_sha
        and pro["source_tree_sha256"] == config["source_tree_sha256"],
        "Provenance",
    )
    folder = campaign.folder()
    reservation = folder / (config["experiment_id"] + ".reservation.json")
    receipt = read(folder / (config["experiment_id"] + ".completion.json"))
    require(
        digest(reservation) == pro["reservation_sha256"]
        and receipt["launcher_succeeded"] is True
        and receipt["config_sha256"] == config_sha
        and receipt["reserved_seconds"] == 7200
        and 0 <= receipt["elapsed_seconds"] <= 7200,
        "Receipt",
    )
    reservations = list(folder.glob("*.reservation.json"))
    require(
        len(reservations) <= 4
        and all(read(p)["reserved_seconds"] == 7200 for p in reservations)
        and not (folder / "budget_overrun.json").exists(),
        "Campaign overrun",
    )
    runtime = read(out / "runtime.json")
    require(
        runtime["gpu_uuid"] == config["resource"]["gpu_uuid"]
        and runtime["peak_reserved_bytes"] <= 20 * 1024**3
        and runtime["optimizer_updates"] == runtime["backward_calls"] == 0,
        "Runtime",
    )
    for arm in protocol.ARMS:
        require(
            runtime["arms"][arm]["state_before"] == runtime["arms"][arm]["state_after"],
            "State changed",
        )
    import torch

    evidence = torch.load(out / "private_evidence.pt", map_location="cpu", weights_only=False)
    expected = [
        (a, c, i)
        for a in protocol.ARMS
        for c in protocol.CONDITIONS
        for i in runtime["chosen_positions"]
    ]
    require(
        [(r["arm"], r["condition"], r["position"]) for r in evidence] == expected, "Request order"
    )
    source_spec = config["bindings"]["source_config"]
    source_path = protocol.legacy.checked(source_spec)
    source = read(source_path)
    metadata_path = protocol.legacy.checked(
        {
            "path": str(Path(source["qwen"]["path"]) / "generation_config.json"),
            "sha256": source["qwen"]["files"]["generation_config.json"],
        }
    )
    metadata = read(metadata_path)
    require(metadata.get("repetition_penalty") == 1.05, "Unexpected metadata penalty")
    original_failure = read(out / "cpu_audit_v1_failure.json")
    require(original_failure["reason"] == "fixed_processor_mismatch", "Original failure absent")
    summary = summarize(evidence, repetition_penalty=1.05)
    summary.update(
        status="POSTHOC_CPU_SUPPLEMENT_VALIDATED",
        prospective_audit_pass=False,
        original_audit_status="CPU_AUDIT_FAILED",
        amendment=(
            "Pinned repetition_penalty1.05 omitted in original CPU processor reconstruction; "
            "GPU/CPU float32 score tolerance2e-6+2e-7abs; no decoding/model rerun"
        ),
        generation_metadata_sha256=digest(metadata_path),
        elapsed_seconds=receipt["elapsed_seconds"],
        peak_reserved_bytes=runtime["peak_reserved_bytes"],
        config_sha256=config_sha,
        source_commit=pro["project_commit"],
        controller_commit=pro["controller_commit"],
        scope="Four consumed Train-derived probes; no reference-based performance selection",
    )
    write(out / "supplemental_audit_summary.json", summary)
    return summary


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    args = parser.parse_args()
    require(digest(args.config) == args.config_sha256, "Explicit config hash")
    audit(read(args.config), args.config_sha256)
    print("POSTHOC_CPU_SUPPLEMENT_VALIDATED: original audit remains failed; no promotion")


if __name__ == "__main__":
    main()
