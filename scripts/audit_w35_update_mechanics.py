"""CPU-only post-hoc audit of completed training, never unfinished output scores."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path

from scripts.replay_w35_rgb_input_cache_v1 import bind, digest, verify_bound, write_new_json


def distribution(values):
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Expected nonempty finite observations")
    return {
        "min": min(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def analyze_updates(rows, accumulation, expected_ids, learning_rates):
    if not rows or accumulation <= 0:
        raise ValueError("Missing updates or invalid accumulation")
    observed, norms, coefficients, role_shares = [], [], [], defaultdict(list)
    grouped = defaultdict(list)
    for step, row in enumerate(rows, 1):
        if row["step"] != step or len(row["samples"]) != accumulation:
            raise ValueError("Update order/accumulation changed")
        if row["learning_rates"] != learning_rates:
            raise ValueError("Learning rates changed")
        norm = row["total_grad_norm_before_clip"]
        roles = row["role_gradient_norms_before_clip"]
        if (
            not math.isfinite(norm)
            or norm < 0
            or any(not math.isfinite(v) or v < 0 for v in roles.values())
        ):
            raise ValueError("Invalid gradient norm")
        if row["clip_applied"] != (norm > 1.0):
            raise ValueError("Recorded clipping decision changed")
        energy = sum(v * v for v in roles.values())
        if not math.isclose(math.sqrt(energy), norm, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError("Role gradients do not cover the global norm")
        norms.append(norm)
        coefficients.append(min(1.0, 1.0 / (norm + 1e-6)))
        for role, value in roles.items():
            role_shares[role].append(value * value / energy if energy else 0.0)
        totals = []
        for sample in row["samples"]:
            observed.append(sample["sample_id"])
            mode, weight = sample["answer_mode"], sample["mode_weight"]
            expected_weights = {
                "generation": 1.0,
                "short": 1.5,
                "choice": 1.5,
                "numeric": 1.25,
                "numeric_range": 1.25,
            }
            if weight != expected_weights.get(mode) or sample["used_candidate_ranking"] not in (
                0,
                1,
            ):
                raise ValueError("Frozen mode/ranking contract changed")
            ranked = bool(sample["used_candidate_ranking"])
            if not ranked and sample["ranking_loss"] != 0:
                raise ValueError("Non-candidate sample has a ranking loss")
            components = {
                "gold": weight * sample["gold_ce"] * (0.5 if ranked else 1.0),
                "ranking": weight * sample["ranking_loss"] * (0.5 if ranked else 0.0),
                "stage2": weight * sample["stage2_contribution"],
                "moe": weight * sample["moe_contribution"],
            }
            total = sum(components.values())
            if not all(math.isfinite(v) for v in components.values()) or not math.isclose(
                total, sample["optimized_total"], rel_tol=1e-5, abs_tol=1e-6
            ):
                raise ValueError("Logged optimized loss does not replay")
            totals.append(sample["optimized_total"])
            grouped[mode].append(
                {
                    **components,
                    "ranked": int(ranked),
                    "truncated": sample["native_prefix_truncated"],
                }
            )
        if not math.isclose(
            statistics.mean(totals), row["optimized_mean_loss"], rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("Update mean loss changed")
    if observed != expected_ids:
        raise ValueError("Actual sample exposure order differs from the frozen plan")
    modes = {}
    for mode, samples in sorted(grouped.items()):
        means = {
            key: statistics.mean(r[key] for r in samples)
            for key in ("gold", "ranking", "stage2", "moe")
        }
        denominator = sum(means.values())
        modes[mode] = {
            "exposures": len(samples),
            "ranking_exposures": sum(r["ranked"] for r in samples),
            "truncated_exposures": sum(r["truncated"] for r in samples),
            "mean_weighted_loss_components": means,
            "loss_value_shares": {
                k: v / denominator if denominator else None for k, v in means.items()
            },
        }
    return {
        "updates": len(rows),
        "exposures": len(observed),
        "clipped_updates": sum(r["clip_applied"] for r in rows),
        "pre_clip_norm": distribution(norms),
        "gradient_rescale_formula": distribution(coefficients),
        "mean_per_update_role_gradient_energy_share": {
            k: statistics.mean(v) for k, v in sorted(role_shares.items())
        },
        "by_mode": modes,
    }


def delta_by_role(before, after, role_of):
    import torch

    if not before or before.keys() != after.keys():
        raise ValueError("Checkpoint tensor names differ")
    grouped = defaultdict(
        lambda: {
            "tensors": 0,
            "elements": 0,
            "changed_elements": 0,
            "base_squared": 0.0,
            "delta_squared": 0.0,
            "max_abs_delta": 0.0,
        }
    )
    for name in before:
        a, b = before[name], after[name]
        if a.shape != b.shape or a.dtype != b.dtype or a.dtype != torch.float32:
            raise ValueError("Checkpoint shape/dtype differs from FP32 source")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("Nonfinite checkpoint tensor")
        role = role_of(name)
        if role is None:
            raise ValueError("Unclassified trainable tensor")
        row = grouped[role]
        delta = b.double() - a.double()
        row["tensors"] += 1
        row["elements"] += a.numel()
        row["changed_elements"] += int((a != b).sum())
        row["base_squared"] += float(a.double().square().sum())
        row["delta_squared"] += float(delta.square().sum())
        row["max_abs_delta"] = max(row["max_abs_delta"], float(delta.abs().max()))
    for row in grouped.values():
        base, delta = math.sqrt(row.pop("base_squared")), math.sqrt(row.pop("delta_squared"))
        row.update(
            base_l2=base,
            delta_l2=delta,
            delta_rms=delta / math.sqrt(row["elements"]),
            relative_l2_delta=delta / base if base else None,
        )
    return dict(grouped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or digest(args.config) != args.sha256:
        raise ValueError("CPU visibility or registration identity differs")
    cfg = json.loads(args.config.read_text())
    paths = {k: verify_bound(v) for k, v in cfg["artifacts"].items()}
    train = json.loads(paths["training_config"].read_text())
    terminal = json.loads(paths["training_completion"].read_text())
    if (
        terminal["config_sha256"] != digest(paths["training_config"])
        or terminal["result_sha256"] != digest(paths["training_result"])
        or terminal["optimizer_updates"] != 90
        or terminal["status"] != "TRAIN_EQUAL_EXPOSURE_CONTROLLED_COMPLETED"
    ):
        raise ValueError("Training terminal binding differs")
    if train["gold_ce_weight"] != 0.5 or train["ranking_weight"] != 0.5:
        raise ValueError("Audit requires the frozen half-CE/half-ranking objective")
    from scripts.w35_frozen_runtime import install_registered_bridge

    install_registered_bridge(paths["bridge"])
    import torch

    from scripts.train_uft_r2s_w29_unified_batch1 import parameter_role

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result, initial, reference_order = {}, None, None
    for arm in ("accumulation_4", "accumulation_32"):
        plan = json.loads(paths[arm + ":plan"].read_text())
        order = plan["ordered_sample_ids"]
        if reference_order is not None and order != reference_order:
            raise ValueError("Paired exposure plans differ")
        reference_order = order
        rows = [json.loads(line) for line in paths[arm + ":log"].read_text().splitlines()]
        report = analyze_updates(
            rows, train["accumulations"][arm], order, train["conservative_learning_rates"]
        )
        before = torch.load(paths[arm + ":before"], map_location="cpu", weights_only=False)
        after = torch.load(paths[arm + ":after"], map_location="cpu", weights_only=False)
        for checkpoint, step in ((before, 0), (after, report["updates"])):
            if (
                checkpoint["config_sha256"] != digest(paths["training_config"])
                or checkpoint["arm"] != arm
                or checkpoint["optimizer_updates"] != step
            ):
                raise ValueError("Checkpoint training/arm/step header differs")
        before, after = before["model_state"], after["model_state"]
        if initial is not None and (
            initial.keys() != before.keys()
            or any(not torch.equal(initial[k], before[k]) for k in initial)
        ):
            raise ValueError("Paired initial states differ")
        initial = before
        report["actual_endpoint_delta"] = delta_by_role(
            before, after, lambda name: parameter_role(name, top_decoder_layers=set())
        )
        if sum(v["elements"] for v in report["actual_endpoint_delta"].values()) != 7217071:
            raise ValueError("Incomplete trainable endpoint chain")
        result[arm] = report
    for entry in cfg["artifacts"].values():
        verify_bound(entry)
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=False)
    write_new_json(
        output / "result.json",
        {
            "status": "COMPLETED_POST_HOC_TRAIN_UPDATE_AUDIT",
            "config_sha256": args.sha256,
            "arms": result,
            "model_forwards": 0,
            "parameter_updates": 0,
            "development_forwards": 0,
            "test_forwards": 0,
            "limitations": cfg["limitations"],
            "automatic_promotion": False,
        },
    )
    write_new_json(
        output / "completion.json",
        {"result": bind(output / "result.json"), "config_sha256": args.sha256},
    )
    print(json.dumps({"status": "COMPLETED_POST_HOC_TRAIN_UPDATE_AUDIT", "output": str(output)}))


if __name__ == "__main__":
    main()
