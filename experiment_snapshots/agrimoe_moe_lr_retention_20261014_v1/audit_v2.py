#!/usr/bin/env python3
"""CPU audit revision: full-model runtime records plus independent small weights.

Never imports a runner, loads a base model, or replays training. All other checks
and exclusive completion_audit.json publication are delegated to the sealed v1.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts" / "audit_agrimoe_moe_lr_retention_v1.py"
_spec = importlib.util.spec_from_file_location("sealed_retention_auditor", SOURCE)
original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(original)
require = original.require


def digest_record(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
            f"invalid {label} runtime fingerprint")
    return value


def validate_checkpoint(initial, final, start, frozen_audit, roles, arm):
    require(arm in original.ARMS and final.get("arm") == start.get("arm") == arm and
            final.get("updates") == 64, "checkpoint arm/update metadata differs")
    require(set(roles) == {"bridge", "lora", "moe"}, "registered role topology differs")
    active = start["active_names"]
    require(set(active) == set(roles) and
            all(active[r] == roles[r] and active[r] for r in roles), "active roles differ")
    original.validate_learning_rates(start, roles, arm)
    names = [name for group in roles.values() for name in group]
    require(len(names) == len(set(names)) and set(names) == set(initial),
            "initial small role keyset differs")
    state = final["trainable_model"]
    require(set(state) == set(initial), "checkpoint keyset differs")
    frozen = start["frozen_names"]
    require(isinstance(frozen, list) and bool(frozen) and
            all(isinstance(n, str) and n for n in frozen) and
            len(frozen) == len(set(frozen)), "duplicate/invalid full frozen list")
    require(not set(frozen).intersection(names), "full frozen/active conflict")
    initial_full = digest_record(start["initial_fingerprint"], "initial full")
    frozen_full = digest_record(start["frozen_fingerprint"], "frozen full")
    require(frozen_audit.get("unchanged") is True and
            frozen_audit.get("before") == frozen_audit.get("after") == frozen_full,
            "full frozen before/after runtime records differ")
    require(start["fresh_optimizer_state_entries"] == 0, "optimizer moments not fresh")
    require(start["trainable_parameter_count"] == sum(initial[n].numel() for n in names),
            "trainable parameter count differs")
    changed = {r: 0 for r in roles}
    for role, group in roles.items():
        for name in group:
            before, after = initial[name], state[name]
            require(isinstance(before, torch.Tensor) and isinstance(after, torch.Tensor) and
                    before.device.type == after.device.type == "cpu" and
                    bool(torch.isfinite(before).all()) and bool(torch.isfinite(after).all()),
                    f"invalid/nonfinite CPU tensor: {name}")
            require(before.shape == after.shape and before.dtype == after.dtype,
                    f"checkpoint tensor schema differs: {name}")
            changed[role] += int(not torch.equal(before, after))
    require(all(changed.values()), "active role final weights did not change")
    return {"changed_active_tensors": changed, "small_tensor_count": len(names),
            "fresh_optimizer_state_entries": 0,
            "initial_full_fingerprint_runtime_record": initial_full,
            "full_frozen_fingerprint_runtime_record": frozen_full,
            "full_frozen_tensor_count_runtime_record": len(frozen),
            "full_base_independently_verified": False,
            "runtime_initial_small_fingerprint_available": False,
            "initial_small_fingerprint_cpu_recomputed": original.tensor_fingerprint(initial, names),
            "final_small_fingerprint_cpu_recomputed": original.tensor_fingerprint(state, names)}


def validate_runtime_pair(starts):
    a, b = (starts[arm] for arm in original.ARMS)
    require(a["initial_fingerprint"] == b["initial_fingerprint"],
            "arm initial full runtime fingerprints differ")
    require(set(a["frozen_names"]) == set(b["frozen_names"]) and
            a["frozen_fingerprint"] == b["frozen_fingerprint"],
            "arm full frozen runtime records differ")


def audit(config_path):
    config_path = Path(config_path)
    config = original.read_json(config_path)
    out = original.resolve(config["output_dir"])
    failure = out / "audit.log"
    require(failure.is_file() and b"ValueError: frozen list differs" in failure.read_bytes(),
            "original scope-mismatch failure log required")
    failure_hash = original.sha256_file(failure)
    starts = {}

    def revised_checkpoint(initial, final, start, frozen, roles, arm):
        result = validate_checkpoint(initial, final, start, frozen, roles, arm)
        starts[arm] = start
        if set(starts) == set(original.ARMS):
            validate_runtime_pair(starts)
        return result

    def publish_metadata(value, **kwargs):
        if isinstance(value, dict) and value.get("schema") == "agrimoe.moe_lr_retention.completion_audit.v1":
            require(set(starts) == set(original.ARMS), "both arm records required")
            require(original.sha256_file(failure) == failure_hash, "source failure log changed")
            value["schema"] = "agrimoe.moe_lr_retention.completion_audit.v2"
            value["revision"] = {
                "reason": "v1 assumed small-checkpoint scope for full-model runtime fingerprints/frozen names",
                "source_auditor": {"path": str(SOURCE), "sha256": original.sha256_file(SOURCE)},
                "source_failure": {"path": str(failure), "sha256": failure_hash,
                                   "error": "ValueError: frozen list differs"},
                "revision_code": {"path": str(Path(__file__).resolve()),
                                  "sha256": original.sha256_file(Path(__file__))},
                "revision_tests": {"path": str(Path(__file__).with_name("audit_v2_tests.py")),
                                   "sha256": original.sha256_file(Path(__file__).with_name("audit_v2_tests.py"))}}
            value["scope_limits"] = [
                "Previously consumed Development; not independent confirmation or Test; promote=false.",
                "Full initial equality and full frozen invariance are sealed runtime records only; no base-model reload/replay or independent full-base verification.",
                "CPU weights_only small checkpoints independently verified for exact keys, shapes, dtypes, finiteness and actual changes in all active roles.",
                "No runtime initial-small fingerprint was recorded; CPU-recomputed small fingerprints do not attest runtime initial-small restoration.",
                "Finite gradients/per-step updates are sealed runtime attestations; no replay."]
        return json.dumps(value, **kwargs)

    previous_checkpoint, previous_json = original.validate_checkpoint, original.json
    original.validate_checkpoint = revised_checkpoint
    # Publication metadata only; no other validation/helper is replaced.
    original.json = SimpleNamespace(loads=json.loads, dumps=publish_metadata)
    try:
        return original.audit(config_path)
    finally:
        original.validate_checkpoint, original.json = previous_checkpoint, previous_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
