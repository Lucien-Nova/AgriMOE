#!/usr/bin/env python3
"""CPU-only independent audit of a completed, jointly sealed Development pilot.

No runner imports, model forwards, optimizer operations, GPU calls or cache loads.
References are opened only after COMPLETE, exit 0 and all joint-seal hashes pass.
Only a new completion_audit.json is written; existing reports are never replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("joint", "connector_only")
SEALED_FILES = ("predictions.json", "checkpoint_final.pt", "updates.json",
                "optimizer_start_audit.json", "frozen_parameter_audit.json")
SCOPE = {"development_only": True, "previously_consumed": True,
         "formal_test_used": False, "native_references_read": False,
         "candidate_only": True, "promote": False}
GATE = {"macro_gain_ge": .02, "paired_ci_lower_gt": 0.,
        "max_task_category_drop_ge": -.02, "micro_f1_gain_ge": 0.,
        "apply_to": ["joint_vs_connector_only", "frozen_parent_vs_connector_only"]}
TRAINING = {"unique_train_count": 512, "updates_per_arm": 64, "micro_batch_size": 2,
            "gradient_accumulation": 4, "effective_batch_size": 8, "exposures_per_arm": 512,
            "learning_rate": 1e-4, "weight_decay": .01, "betas": [.9, .999], "eps": 1e-8,
            "max_grad_norm": 1., "seed": 20261013, "objective": "sample-balanced",
            "stage2_auxiliary_weight": 0., "regularizer_lifecycle_fixed": True,
            "router_noise": 0., "warmup_updates": 0, "checkpoint_rule": "final_64_only"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> Any:
    def reject(value):
        raise ValueError(f"nonfinite JSON constant: {value}")
    def finite_float(value):
        number = float(value)
        require(math.isfinite(number), "nonfinite JSON number")
        return number
    return json.loads(path.read_text(), parse_constant=reject, parse_float=finite_float)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def checked(spec: dict) -> Path:
    require(isinstance(spec, dict) and {"path", "sha256"} <= set(spec), "invalid hash spec")
    require(isinstance(spec["sha256"], str) and
            re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]) is not None, "invalid SHA256")
    path = resolve(spec["path"])
    require(path.is_file() and sha256_file(path) == spec["sha256"], f"SHA256 mismatch: {path}")
    return path


def id_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def preflight(out: Path, config: dict) -> tuple[dict, dict]:
    """Fail closed before opening any scored-reference file (including old ones)."""
    require(not (out / "completion_audit.json").exists(), "completion audit already exists")
    require(not (out / "failure.json").exists(), "run has a failure artifact")
    result = read_json(out / "result.json")
    status = read_json(out / "pipeline_status.json")
    require(result.get("status") == "COMPLETE" and status.get("phase") == "COMPLETE",
            "COMPLETE required before references")
    require((out / "exit_code.txt").read_text().strip() == "0", "exit 0 required")
    require(read_json(out / "registration.json") == config, "config snapshot differs")
    seal = read_json(out / "prediction_seal.json")
    require(seal.get("sealed_before_scoring") is True, "joint seal required")
    require(seal.get("registration_sha256") == sha256_file(out / "registration.json"),
            "sealed registration SHA256 differs")
    expected = {f"{arm}/{name}" for arm in ARMS for name in SEALED_FILES}
    require(set(seal.get("artifacts", {})) == expected, "incomplete joint artifact seal")
    for name, digest in seal["artifacts"].items():
        checked({"path": str(out / name), "sha256": digest})
    return result, seal


def tensor_fingerprint(state: dict, names: list[str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(names):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def validate_trace(steps: list[dict], ids: list[str], active: dict) -> dict:
    require(len(ids) == len(set(ids)) == 512 and len(steps) == 64, "64/512 trace budget differs")
    for update, step in enumerate(steps, 1):
        require(step["update"] == update and step["exposures"] == update * 8 and
                step["sample_ids"] == ids[(update - 1) * 8:update * 8], "ordered Train trace differs")
        for key in ("mean_loss", "moe_loss", "preclip_global_norm"):
            require(math.isfinite(step[key]), f"nonfinite {key}")
        require(step["preclip_global_norm"] > 0, "zero global gradient")
        require(set(step["roles"]) == set(active), "gradient roles differ")
        for role, names in active.items():
            values = step["roles"][role]
            require(values["registered_tensors"] == len(names), "registered tensor count differs")
            require(0 < values["gradient_tensors"] <= len(names), "missing gradient tensors")
            require(0 < values["changed_tensors"] <= len(names), "no actual update tensors")
            for key in ("preclip_norm", "update_norm", "parameter_norm"):
                require(math.isfinite(values[key]) and values[key] >= 0, f"nonfinite/negative {key}")
            require(values["preclip_norm"] > 0 and values["update_norm"] > 0, "zero gradient/update")
    return {"updates": 64, "ordered_unique_exposures": 512,
            "finite_gradient_steps": 64, "nonzero_update_steps": 64}


def load_small_checkpoint(path: Path) -> dict:
    require(path.stat().st_size <= 128 * 1024 * 1024, "refusing large checkpoint/cache")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(payload, dict) and isinstance(payload.get("trainable_model"), dict),
            "invalid small checkpoint")
    for value in payload["trainable_model"].values():
        require(isinstance(value, torch.Tensor) and value.device.type == "cpu" and
                bool(torch.isfinite(value).all()), "invalid/nonfinite CPU checkpoint tensor")
    return payload


def validate_checkpoint(initial: dict, final: dict, start: dict, frozen_audit: dict,
                        roles: dict, arm: str) -> dict:
    require(final.get("arm") == arm and final.get("updates") == 64, "final checkpoint metadata differs")
    require(set(final["trainable_model"]) == set(initial), "checkpoint keyset differs")
    expected_roles = set(roles) if arm == "joint" else {"bridge"}
    require(set(roles) == {"bridge", "lora", "moe"}, "initial registered role topology differs")
    active = start["active_names"]
    require(start.get("arm") == arm and set(active) == expected_roles and
            all(active[role] == roles[role] and active[role] for role in active), "active roles differ")
    all_names = [name for names in roles.values() for name in names]
    require(len(all_names) == len(set(all_names)) and set(all_names) == set(initial),
            "initial role keyset differs")
    active_names = {name for names in active.values() for name in names}
    frozen = sorted(set(initial) - active_names)
    require(len(start["frozen_names"]) == len(set(start["frozen_names"])) and
            sorted(start["frozen_names"]) == frozen, "frozen list differs")
    require(start["fresh_optimizer_state_entries"] == 0, "optimizer moments not fresh")
    require(start["initial_fingerprint"] == tensor_fingerprint(initial, list(initial)),
            "initial fingerprint differs")
    require(start["trainable_parameter_count"] == sum(initial[n].numel() for n in active_names),
            "trainable parameter count differs")
    frozen_hash = tensor_fingerprint(initial, frozen)
    changed = {role: 0 for role in active}
    state = final["trainable_model"]
    for name, before in initial.items():
        after = state[name]
        require(before.shape == after.shape and before.dtype == after.dtype,
                f"checkpoint tensor schema differs: {name}")
        if name in frozen:
            require(torch.equal(before, after), f"frozen tensor changed: {name}")
        else:
            for role in active:
                if name in active[role]:
                    changed[role] += int(not torch.equal(before, after))
    require(all(changed.values()), "active role final weights did not change")
    require(start["frozen_fingerprint"] == frozen_hash and frozen_audit.get("unchanged") is True and
            frozen_audit["before"] == frozen_audit["after"] == frozen_hash and
            tensor_fingerprint(state, frozen) == frozen_hash, "frozen fingerprint audit differs")
    return {"frozen_tensor_count": len(frozen), "changed_active_tensors": changed,
            "initial_fingerprint": start["initial_fingerprint"], "fresh_optimizer_state_entries": 0}


def answer_token_f1(prediction: str, reference: str) -> float:
    """Independent implementation of the project's answer-token F1 semantics."""
    a = Counter(re.findall(r"[a-z0-9]+", prediction.lower()))
    b = Counter(re.findall(r"[a-z0-9]+", reference.lower()))
    if not a or not b:
        return float(a == b)
    overlap = sum((a & b).values())
    precision, recall = overlap / sum(a.values()), overlap / sum(b.values())
    return 2 * precision * recall / max(precision + recall, 1e-12)


def normalized_exact_match(prediction: str, reference: str) -> float:
    return float(re.findall(r"[a-z0-9]+", prediction.lower()) ==
                 re.findall(r"[a-z0-9]+", reference.lower()))


def validate_rows(raw: dict, scored: list[dict], cohort_hash: str) -> list[dict]:
    rows = raw["rows"]
    ids = [row["sample_id"] for row in rows]
    require(raw.get("status") == "SEALED" and len(ids) == len(set(ids)) == 256 and
            id_hash(ids) == raw.get("ordered_id_hash") == cohort_hash, "raw256 cohort/order differs")
    require(len(scored) == 256, "scored row count differs")
    for row, score in zip(rows, scored):
        require("reference" not in row and set(row) == {"sample_id", "task", "prediction"},
                "raw predictions contain reference/unexpected fields")
        require(all(row[key] == score[key] for key in row), "raw/scored ID/task/prediction differs")
        require(isinstance(score["reference"], str), "invalid reference")
        require(math.isclose(answer_token_f1(row["prediction"], score["reference"]),
                             score["token_f1"], rel_tol=1e-12, abs_tol=1e-12), "stored row F1 differs")
    return scored


def metrics(rows: list[dict]) -> dict:
    groups = {}
    for row in rows:
        groups.setdefault(row["task"], []).append((answer_token_f1(row["prediction"], row["reference"]),
                                                 normalized_exact_match(row["prediction"], row["reference"])))
    require(bool(groups), "empty score cohort")
    count = len(rows)
    return {"count": count,
            "micro_token_f1": sum(v[0] for g in groups.values() for v in g) / count,
            "micro_exact_match": sum(v[1] for g in groups.values() for v in g) / count,
            "macro_dataset_task_token_f1": sum(sum(v[0] for v in g) / len(g) for g in groups.values()) / len(groups),
            "macro_dataset_task_exact_match": sum(sum(v[1] for v in g) / len(g) for g in groups.values()) / len(groups)}


def compare(before: list[dict], after: list[dict]) -> dict:
    require(len(before) == len(after) and bool(before), "unpaired cohort")
    groups, categories = {}, {}
    for a, b in zip(before, after):
        require(all(a[k] == b[k] for k in ("sample_id", "task", "reference")), "paired identity/reference differs")
        pair = (answer_token_f1(a["prediction"], a["reference"]),
                answer_token_f1(b["prediction"], b["reference"]))
        groups.setdefault(a["task"], []).append(pair)
        categories.setdefault(a["task"].rsplit("::", 1)[-1], []).append(pair)
    gains = {k: sum(b - a for a, b in v) / len(v) for k, v in groups.items()}
    category_gains = {k: sum(b - a for a, b in v) / len(v) for k, v in categories.items()}
    rng = random.Random(20261013)
    bootstrap = []
    for _ in range(2000):
        sampled_means = []
        for values in groups.values():
            pairs = [values[rng.randrange(len(values))] for _ in values]
            sampled_means.append(sum(b - a for a, b in pairs) / len(pairs))
        bootstrap.append(sum(sampled_means) / len(sampled_means))
    bootstrap.sort()
    return {"before": metrics(before), "after": metrics(after),
            "changed_predictions": sum(a["prediction"] != b["prediction"] for a, b in zip(before, after)),
            "paired_macro_token_f1": {"metric": "paired_macro_dataset_task_token_f1",
                "gain": sum(gains.values()) / len(gains), "ci_lower": bootstrap[49],
                "ci_upper": bootstrap[1950], "max_task_drop": min(category_gains.values()),
                "task_gains": gains, "task_category_gains": category_gains,
                "repeats": 2000, "seed": 20261013}}


def gate(comparison: dict) -> bool:
    paired = comparison["paired_macro_token_f1"]
    values = (paired["gain"], paired["ci_lower"], paired["max_task_drop"],
              comparison["after"]["micro_token_f1"] - comparison["before"]["micro_token_f1"])
    require(all(math.isfinite(v) for v in values), "nonfinite gate")
    return values[0] >= .02 and values[1] > 0 and values[2] >= -.02 and values[3] >= 0


def assert_same(actual: Any, expected: Any, label: str) -> None:
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), f"{label} keys differ")
        for key in expected:
            assert_same(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(expected, float):
        require(isinstance(actual, (int, float)) and math.isfinite(actual) and
                math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), f"{label} differs")
    else:
        require(actual == expected, f"{label} differs")


def audit(config_path: Path) -> dict:
    config = read_json(config_path)
    out = resolve(config["output_dir"])
    result, seal = preflight(out, config)
    require(config.get("schema") == "agrimoe.connector_alignment.v1" and
            config.get("scope") == SCOPE and config.get("gate") == GATE and
            config.get("training") == TRAINING, "fixed registration contract differs")
    require(result["scope"] == SCOPE and result["training"] == TRAINING and
            result["promote"] is False, "result scope/training/promotion differs")
    for key, value in (("total_optimizer_updates", 128), ("total_train_exposures", 1024),
                       ("unique_train_count_per_arm", 512), ("calibration_count_per_arm", 256),
                       ("initial_weights_equal", True)):
        require(result[key] == value, f"result {key} differs")
    code_hashes = {}
    visual = read_json(checked(config["visual_path_registration"]))
    prior = read_json(checked(visual["contract_registration"]))
    paths = {name: checked(spec) for name, spec in prior["artifacts"].items()}
    old = read_json(paths["source_registration"])
    for registration in (config, visual, prior, old):
        for spec in registration.get("code", registration.get("code_sha256", {})).values():
            path = checked(spec)
            code_hashes[str(path)] = spec["sha256"]
    for name in ("visual_path_result", "visual_path_audit"):
        checked(config[name])
    require(read_json(checked(config["visual_path_audit"]))["status"] == "AUDIT_PASS",
            "visual-path audit not passed")
    baseline_seal = read_json(paths["baseline_seal"])
    for name, artifact in (("fixed/predictions.json", "baseline_predictions"),
                           ("fixed/checkpoint_final.pt", "checkpoint")):
        require(baseline_seal.get("sealed_before_scoring") is True and
                baseline_seal["artifacts"][name] == prior["artifacts"][artifact]["sha256"],
                "initial baseline seal differs")
    prepared = read_json(out / "prepare.json")
    ids = prepared["train_ids"]
    require(prepared["unique_train_count"] == 512 and prepared["calibration_count"] == 256 and
            id_hash(ids) == prepared["train_id_sha256"] and
            prepared["calibration_id_sha256"] == prior["cohort_id_sha256"], "prepare IDs/budget differ")
    require(sorted(Counter(sid.split("::", 1)[0] for sid in ids).values()) == [256, 256],
            "Train dataset counts differ")
    roles = read_json(paths["optimizer_audit"])["trainable_names"]
    initial = load_small_checkpoint(paths["checkpoint"])["trainable_model"]
    arm_audits, starts = {}, {}
    for arm in ARMS:
        folder = out / arm
        start = read_json(folder / "optimizer_start_audit.json")
        starts[arm] = start
        arm_audits[arm] = {
            "checkpoint": validate_checkpoint(initial, load_small_checkpoint(folder / "checkpoint_final.pt"),
                start, read_json(folder / "frozen_parameter_audit.json"), roles, arm),
            "trace": validate_trace(read_json(folder / "updates.json"), ids, start["active_names"]),
        }
    require(starts["joint"]["initial_fingerprint"] == starts["connector_only"]["initial_fingerprint"],
            "arm initial fingerprints differ")
    require(starts["joint"]["training_capacity_factor"] == starts["connector_only"]["training_capacity_factor"],
            "arm training capacities differ")
    # Only small JSON references are read; never load the source cache or parent 3B model.
    scored = {}
    for arm in ARMS:
        scored_path = out / arm / "scored.json"
        require(scored_path.stat().st_mtime_ns >= (out / "prediction_seal.json").stat().st_mtime_ns,
                "scoring predates joint seal")
        scored[arm] = validate_rows(read_json(out / arm / "predictions.json"),
                                    read_json(scored_path), prior["cohort_id_sha256"])
    evidence = read_json(paths["prior_evidence_manifest"])["artifacts"]
    require(len(evidence) == 20 and len({e["path"] for e in evidence}) == 20, "old20 evidence required")
    for spec in evidence:
        checked(spec)
    parent_scored_path = paths["baseline_predictions"].with_name("predictions_scored.json")
    require(any(resolve(spec["path"]).resolve() == parent_scored_path.resolve() for spec in evidence),
            "parent scored references missing from pinned old evidence")
    parent = validate_rows(read_json(paths["baseline_predictions"]), read_json(parent_scored_path),
                           prior["cohort_id_sha256"])
    comparison = compare(scored["joint"], scored["connector_only"])
    # Comparing to pinned parent scores also independently anchors both arms' references.
    compare(parent, scored["joint"])
    parent_comparison = compare(parent, scored["connector_only"])
    assert_same(result["comparison"], comparison, "comparison")
    assert_same(result["parent_comparison"], parent_comparison, "parent_comparison")
    passed = gate(comparison) and gate(parent_comparison)
    require(result["continue_gate_passed"] is passed, "two-comparison gate decision differs")
    require(result["next_step"] == ("REGISTER_SCALE_AND_THREE_SEEDS" if passed else
                                   "STOP_THIS_RECIPE_NO_SCALE_NO_CONFIRMATION"), "next step differs")
    manifest = read_json(checked(old["inputs"]["protected_assets_manifest"]))
    assets = []
    for spec in manifest["assets"]:
        path = checked(spec)
        assets.append({"path": spec["path"], "sha256": spec["sha256"], "size": path.stat().st_size})
    require(len(assets) == 9 and len({a["path"] for a in assets}) == 9, "nine protected assets required")
    for name in ("protected_assets_before.json", "protected_assets_verified.json"):
        require(read_json(out / name) == assets, "protected assets changed")
    report = {"status": "AUDIT_PASS", "schema": "agrimoe.connector_alignment.completion_audit.v1",
              "scope": SCOPE, "promote": False, "continue_gate_passed": passed,
              "config_sha256": sha256_file(config_path), "registration_sha256": seal["registration_sha256"],
              "joint_seal_sha256": sha256_file(out / "prediction_seal.json"),
              "result_sha256": sha256_file(out / "result.json"),
              "prepare_sha256": sha256_file(out / "prepare.json"),
              "initial_checkpoint": prior["artifacts"]["checkpoint"],
              "sealed_artifacts": seal["artifacts"], "code_artifacts": code_hashes,
              "arms": arm_audits, "comparison": comparison, "parent_comparison": parent_comparison,
              "protected_assets": assets, "prior_evidence_artifacts": evidence,
              "verification_model_forwards": 0, "checkpoint_load_device": "cpu",
              "scored_sha256": {a: sha256_file(out / a / "scored.json") for a in ARMS},
              "scope_limits": ["Previously consumed Development; not independent confirmation or Test.",
                               "Finite gradients/per-step updates are sealed runtime attestations; no replay.",
                               "Frozen checks cover every registered small-checkpoint tensor, not the absent base model."]}
    # Recheck the sealed inputs before publishing and never overwrite an existing audit.
    for name, digest in seal["artifacts"].items():
        checked({"path": str(out / name), "sha256": digest})
    serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with (out / "completion_audit.json").open("x") as stream:
        stream.write(serialized)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
