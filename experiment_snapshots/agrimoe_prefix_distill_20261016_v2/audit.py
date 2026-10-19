"""CPU-only independent audit for the completed prefix-distillation attempt.

This script only reads the sealed run and the immutable tiny snapshot.  It
never builds a model, performs a forward, uses CUDA, or retries training.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

EXPECTED_BUDGET = {
    "optimizer_updates": 32,
    "backward_calls": 64,
    "training_stage2_sample_forwards": 128,
    "prefix_measurement_stage2_sample_forwards": 8,
    "candidate_teacher_forced_sample_forwards": 192,
    "candidate_prefix_sample_forwards": 24,
    "fresh_generations": 24,
    "stage2_sample_forwards_upper_bound": 184,
    "training_teacher_forced_sample_forwards": 0,
    "old_probe_forwards": 0,
}
AUDIT_KEYS = ("finite", "active_changed", "frozen_invariant", "exact_budget")
CONDITIONS = ("correct", "zero_visual", "wrong_visual")


def read(name: str) -> Any:
    return json.loads((HERE / name).read_text())


def sha(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def load_tiny():
    path = ROOT / "outputs/agrimoe_tiny_prefix_learnability_20261016_v1/run_probe.py"
    spec = importlib.util.spec_from_file_location("audit_frozen_tiny_prefix", path)
    require(spec is not None and spec.loader is not None, "tiny entry point unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def independent_relative_mse(student: torch.Tensor, teacher: torch.Tensor,
                              initial: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Recompute the per-sample masked ratio without calling run_distill."""
    require(student.ndim == 3, "student must be [B,T,F]")
    require(student.shape == teacher.shape == initial.shape, "prefix shape mismatch")
    require(mask.shape == student.shape[:2], "prefix mask shape mismatch")
    require(not teacher.requires_grad and not initial.requires_grad and not mask.requires_grad,
            "reference tensors require gradients")
    require(bool(torch.isfinite(student).all() and torch.isfinite(teacher).all()
                 and torch.isfinite(initial).all() and torch.isfinite(mask).all()),
            "non-finite prefix tensor")
    require(bool(((mask == 0) | (mask == 1)).all()), "non-binary mask")
    weights = mask.to(student.dtype).unsqueeze(-1)
    count = mask.sum(1) * student.shape[-1]
    require(bool((count > 0).all()), "empty sample mask")
    baseline = ((initial - teacher).square() * weights).sum((1, 2)) / count
    require(bool((baseline > 1e-12).all()), "zero baseline")
    return ((student - teacher).square() * weights).sum((1, 2)) / count / baseline


def independent_gate(after: dict[str, Any], prefix_ratio: float,
                     audit: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "prefix_error_halved": prefix_ratio <= 0.5,
        "correct_rank": after["correct"]["crop_accuracy"] >= 0.75,
        "correct_minus_zero": after["correct"]["crop_accuracy"]
        - after["zero_visual"]["crop_accuracy"] >= 0.25,
        "correct_minus_wrong": after["correct"]["crop_accuracy"]
        - after["wrong_visual"]["crop_accuracy"] >= 0.25,
    }
    checks.update({key: audit.get(key) is True for key in AUDIT_KEYS})
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "diagnostic_only": True,
        "promote": False,
    }


def verify_prepare_and_seals(tiny, config: dict[str, Any], prepared: dict[str, Any]) -> None:
    registration = read("registration.json")
    require(prepared["config"] == registration == config, "registration/prepare mismatch")
    require(config["output_dir"] == str(HERE), "output directory binding changed")
    require(config["budget"] == EXPECTED_BUDGET, "fixed budget changed")
    require(config["scope"]["promote"] is False, "promotion scope is enabled")
    require(prepared == read("prepare.json"), "prepare snapshot changed")
    for path, expected in prepared["inputs"].items():
        require(sha(path) == expected, f"prepare input hash changed: {path}")
    # Bindings are the protected code/test/protocol/audit/test-log surface;
    # validate them independently even when they are also present in inputs.
    require(isinstance(config.get("bindings"), dict) and config["bindings"],
            "protected bindings are missing")
    for binding_name, spec in config["bindings"].items():
        require(isinstance(spec, dict) and "path" in spec and "sha256" in spec,
                f"invalid binding: {binding_name}")
        require(sha(spec["path"]) == spec["sha256"],
                f"protected binding changed: {binding_name}")

    seal = read("measurement_seal.json")
    require(seal["sealed_before_summary"] is True, "measurement was not sealed before summary")
    for name, expected in seal["artifacts"].items():
        require(sha(HERE / name) == expected, f"sealed artifact changed: {name}")


def verify_budget_and_history(config: dict[str, Any], actual: dict[str, Any]) -> None:
    require(actual == EXPECTED_BUDGET, "actual budget differs")
    require(EXPECTED_BUDGET["optimizer_updates"] * 2 == EXPECTED_BUDGET["backward_calls"],
            "backward arithmetic differs")
    require(EXPECTED_BUDGET["stage2_sample_forwards_upper_bound"] ==
            sum(EXPECTED_BUDGET[key] for key in (
                "training_stage2_sample_forwards",
                "prefix_measurement_stage2_sample_forwards",
                "candidate_prefix_sample_forwards",
                "fresh_generations",
            )), "stage2 forward upper-bound arithmetic differs")
    require(config["training"]["updates"] == 32, "training update contract differs")
    history = read("history.json")
    require(len(history) == 32, "history is not exactly 32 updates")
    for expected_update, row in enumerate(history, 1):
        require(row["update"] == expected_update, "history update sequence changed")
        require(math.isfinite(float(row["loss"])) and math.isfinite(float(row["grad_norm"])),
                f"non-finite history at update {expected_update}")


def verify_prefixes(tiny, prepared: dict[str, Any], result: dict[str, Any]) -> dict[str, list[float]]:
    bank = torch.load(tiny.HERE / "direct_prefix.pt", map_location="cpu", weights_only=False)
    initial = bank["initial_prefix"].detach().cpu()
    teacher = bank["final_prefix"].detach().cpu()
    mask = bank["mask"].detach().cpu()
    measurements = torch.load(HERE / "prefix_measurements.pt", map_location="cpu", weights_only=False)
    require(set(measurements) == {"before", "after"}, "measurement phases changed")
    recomputed: dict[str, list[float]] = {}
    for phase in ("before", "after"):
        student = measurements[phase]["prefix"].detach().cpu()
        stored_mask = measurements[phase]["mask"].detach().cpu()
        require(torch.equal(stored_mask, mask), f"{phase} mask changed")
        values = independent_relative_mse(student, teacher, initial, stored_mask)
        stored = measurements[phase]["relative_mse"].detach().cpu()
        require(torch.allclose(values, stored, rtol=0.0, atol=1e-6),
                f"{phase} relative MSE mismatch")
        recomputed[phase] = [float(value) for value in values]
    require(torch.allclose(measurements["before"]["prefix"], initial, rtol=1e-5, atol=1e-5),
            "before prefix is not the frozen initial prefix")
    require(result["prefix_relative_mse"] == recomputed, "result MSE summary mismatch")
    return recomputed


def verify_connector(tiny, source: dict[str, Any], paths: dict[str, Any], prior,
                      state_audit: dict[str, Any]) -> None:
    parent_path = prior.cpu.checked(source["banks"]["parent"])
    parent = prior.cpu.load_small_checkpoint(parent_path)["trainable_model"]
    connector = torch.load(HERE / "connector.pt", map_location="cpu", weights_only=False)
    final = connector["trainable_model"]
    active_names = connector["active_names"]
    active = set(active_names)
    require(set(final) == set(parent) and active <= set(parent), "connector state names changed")
    require(not any(name.startswith("language_model.") for name in active),
            "language model parameter became active")
    optimizer_audit = tiny.read(paths["optimizer_audit"])
    require(active == set(optimizer_audit["trainable_names"]["bridge"]),
            "active names differ from protected optimizer bridge list")
    changed = []
    for name, before in parent.items():
        after = final[name]
        require(torch.is_tensor(after) and after.shape == before.shape and after.dtype == before.dtype,
                f"connector tensor mismatch: {name}")
        require(bool(torch.isfinite(after).all()), f"non-finite connector tensor: {name}")
        if not torch.equal(before, after):
            require(name in active, f"frozen tensor changed: {name}")
            changed.append(name)
        elif name in active:
            # Active tensors may be numerically unchanged in principle; the
            # aggregate active fingerprint below must still prove a change.
            pass
    require(changed, "no active connector tensor changed")
    require(state_audit["frozen_before"] == state_audit["frozen_after"],
            "frozen fingerprint changed")
    require(state_audit["active_before"] != state_audit["active_after"],
            "active fingerprint did not change")
    require(state_audit["active_names"] == active_names, "active names audit mismatch")
    require(state_audit["finite"] is True and state_audit["frozen_invariant"] is True
            and state_audit["active_changed"] is True, "state audit flags failed")
    first = state_audit["first_backward"]
    require(first and all(value is True for value in first.values()),
            "first backward audit is not entirely true")
    require(all(torch.equal(parent[name], final[name]) for name in parent if name not in active),
            "frozen parent tensor differs")


def verify_summaries(tiny, prepared: dict[str, Any], prior, result: dict[str, Any]) -> None:
    scores = read("candidate_scores.json")
    generations = read("generations.json")
    records = prepared["selection"]["records"]
    for phase in ("before", "after"):
        recomputed = tiny.summary(scores[phase], generations[phase], records, prior)
        require(recomputed == result[phase], f"{phase} tiny.summary mismatch")
        for condition in CONDITIONS:
            require(len(scores[phase][condition]) == len(records), "candidate row count changed")
            require(len(generations[phase][condition]) == len(records), "generation row count changed")
            require([row["sample_id"] for row in scores[phase][condition]] ==
                    [row["sample_id"] for row in generations[phase][condition]] ==
                    [row["sample_id"] for row in records], f"{phase}/{condition} ordering changed")


def write_reports(result: dict[str, Any], recomputed: dict[str, list[float]], audit: dict[str, Any]) -> None:
    metrics = [
        "# Prefix distillation CPU audit metrics", "",
        "- Status: `AUDIT_PASS`", "- Verification-only model forwards: `0` (training excluded)",
        "- Promotion: `False`", "- Training retry: `False`", "",
        "## Independent masked relative MSE",
        "", "| phase | per-sample values | mean |", "|---|---:|---:|",
    ]
    for phase in ("before", "after"):
        values = recomputed[phase]
        metrics.append(f"| {phase} | {json.dumps(values)} | {sum(values) / len(values):.8g} |")
    metrics += ["", "## Candidate and generation summaries", "",
                "| phase | condition | crop_accuracy | free_em | free_f1 |",
                "|---|---|---:|---:|---:|"]
    for phase in ("before", "after"):
        for condition in ("correct", "zero_visual", "wrong_visual"):
            item = result[phase][condition]
            metrics.append("| %s | %s | %.8g | %.8g | %.8g |" % (
                phase, condition, item["crop_accuracy"], item["free_em"], item["free_f1"]))
    metrics += ["", "## Gate", "", f"- passed: `{result['diagnostic_gate']['passed']}`",
                f"- checks: `{json.dumps(result['diagnostic_gate']['checks'], sort_keys=True)}`",
                "", "## Audit boundaries", "",
                "- This is a four-sample Train audit; it is not a generalization result.",
                "- Prepare inputs and the pre-summary measurement seal were hash-checked.",
                "- Candidate and generation summaries were recomputed through `tiny.summary`.",
                "- Parent/final connector tensors were compared on CPU tensor-by-tensor.",
                "- This audit does not replay training or perform a model forward.", ""]
    (HERE / "METRICS.md").write_text("\n".join(metrics))

    completion = {
        "status": "AUDIT_PASS",
        "verification_model_forwards": 0,
        "promote": False,
        "automatic_retry": False,
        "budget": EXPECTED_BUDGET,
        "prefix_relative_mse": recomputed,
        "gate": result["diagnostic_gate"],
        "state_audit": {key: audit[key] for key in ("finite", "active_changed", "frozen_invariant", "exact_budget")},
        "result_sha256": sha(HERE / "result.json"),
        "measurement_seal_sha256": sha(HERE / "measurement_seal.json"),
    }
    (HERE / "completion_audit.json").write_text(json.dumps(completion, indent=2) + "\n")

    evidence_names = [
        "METRICS.md", "completion_audit.json", "prepare.json", "registration.json",
        "measurement_seal.json", "prefix_measurements.pt", "connector.pt",
        "candidate_scores.json", "generations.json", "history.json", "state_audit.json",
        "actual_budget.json", "result.json", "audit.py",
        "run_distill.py", "test_distill.py", "test_integration.py", "protocol.md",
        "launch.sh", "config.json", "freeze_tests.log", "exit_code.txt",
    ]
    manifest = {
        "status": "SEALED",
        "promote": False,
        "artifacts": [{"path": str((HERE / name).relative_to(ROOT)),
                       "sha256": sha(HERE / name), "bytes": (HERE / name).stat().st_size}
                      for name in evidence_names],
    }
    (HERE / "paper_evidence_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    # Refuse to overwrite audit products: a second audit must not silently
    # replace the evidence produced by the first completed audit.
    for output_name in ("completion_audit.json", "METRICS.md", "paper_evidence_manifest.json"):
        require(not (HERE / output_name).exists(), f"audit output already exists: {output_name}")
    # Importing the tiny probe is the only external entry-point use. It is
    # used for snapshot metadata and summary arithmetic, never for execution.
    tiny = load_tiny()
    config = read("registration.json")
    prepared = read("prepare.json")
    previous = tiny.read(tiny.HERE / "config.json")
    old_prepared, prior, source, _context = tiny.snapshot(previous, tiny.HERE / "config.json")
    require(old_prepared == tiny.read(tiny.HERE / "prepare.json"), "tiny prepare changed")
    require(tiny.read(tiny.HERE / "completion_audit.json")["status"] == "AUDIT_PASS",
            "tiny completion audit missing")
    verify_prepare_and_seals(tiny, config, prepared)
    actual = read("actual_budget.json")
    verify_budget_and_history(config, actual)
    result = read("result.json")
    require(result["status"] == "COMPLETE" and result["promote"] is False,
            "run result is not complete/non-promoting")
    require(result["actual"] == actual, "result.actual differs from actual_budget")
    require(result["scope"] == config["scope"], "result scope differs from config scope")
    require(prepared["selection"] == old_prepared["selection"],
            "prepared selection differs from tiny snapshot")
    require(prepared["candidates"] == old_prepared["candidates"],
            "prepared candidates differ from tiny snapshot")
    recomputed = verify_prefixes(tiny, prepared, result)
    state_audit = read("state_audit.json")
    verify_connector(tiny, source, _context[0], prior, state_audit)
    verify_summaries(tiny, prepared, prior, result)
    independent = independent_gate(result["after"], sum(recomputed["after"]) / len(recomputed["after"]), state_audit)
    require(independent == result["diagnostic_gate"], "gate recomputation mismatch")
    require(independent["promote"] is False and independent["diagnostic_only"] is True,
            "gate safety boundary changed")
    write_reports(result, recomputed, state_audit)
    print(json.dumps({"status": "AUDIT_PASS", "promote": False}, indent=2))


if __name__ == "__main__":
    main()
