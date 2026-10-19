import copy
import importlib.util
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("retention_audit_revision", HERE / "audit_v2.py")
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)


def fixture(arm="joint"):
    roles = {r: [r + ".weight"] for r in ("bridge", "lora", "moe")}
    initial = {ns[0]: torch.ones(2) for ns in roles.values()}
    final = {"arm": arm, "updates": 64,
             "trainable_model": {n: t + 1 for n, t in initial.items()}}
    start = {"arm": arm, "active_names": roles, "frozen_names": ["base.weight", "base.bias"],
             "initial_fingerprint": "a" * 64, "frozen_fingerprint": "b" * 64,
             "group_learning_rates": v2.original.GROUP_LEARNING_RATES[arm],
             "fresh_optimizer_state_entries": 0, "trainable_parameter_count": 6}
    frozen = {"unchanged": True, "before": "b" * 64, "after": "b" * 64}
    return initial, final, start, frozen, roles, arm


@pytest.mark.parametrize("arm", v2.original.ARMS)
def test_full_scope_records_and_independent_small_weights(arm):
    args = fixture(arm)
    report = v2.validate_checkpoint(*args)
    assert report["full_frozen_tensor_count_runtime_record"] == 2
    assert report["full_base_independently_verified"] is False
    assert report["runtime_initial_small_fingerprint_available"] is False
    assert report["changed_active_tensors"] == {r: 1 for r in args[4]}
    assert report["initial_small_fingerprint_cpu_recomputed"] != args[2]["initial_fingerprint"]


@pytest.mark.parametrize("failure", ["duplicate", "conflict", "before", "after", "unchanged",
                                     "initial_digest", "frozen_digest", "keys", "dtype", "shape",
                                     "nonfinite", "unchanged_role", "moments", "lr"])
def test_reject_bad_full_records_and_small_weights(failure):
    args = list(copy.deepcopy(fixture()))
    initial, final, start, frozen, roles, arm = args
    if failure == "duplicate":
        start["frozen_names"].append("base.weight")
    elif failure == "conflict":
        start["frozen_names"].append("moe.weight")
    elif failure in ("before", "after"):
        frozen[failure] = "c" * 64
    elif failure == "unchanged":
        frozen["unchanged"] = False
    elif failure == "initial_digest":
        start["initial_fingerprint"] = "invalid"
    elif failure == "frozen_digest":
        start["frozen_fingerprint"] = "invalid"
    elif failure == "keys":
        final["trainable_model"].pop("moe.weight")
    elif failure == "dtype":
        final["trainable_model"]["moe.weight"] = torch.ones(2, dtype=torch.float64)
    elif failure == "shape":
        final["trainable_model"]["moe.weight"] = torch.ones(3)
    elif failure == "nonfinite":
        final["trainable_model"]["moe.weight"][0] = float("nan")
    elif failure == "unchanged_role":
        final["trainable_model"]["moe.weight"] = initial["moe.weight"].clone()
    elif failure == "moments":
        start["fresh_optimizer_state_entries"] = 1
    else:
        start["group_learning_rates"]["moe"] = 2.5e-5
    with pytest.raises(ValueError):
        v2.validate_checkpoint(*args)


@pytest.mark.parametrize("field", ["initial_fingerprint", "frozen_fingerprint", "frozen_names"])
def test_reject_cross_arm_full_record_difference(field):
    a, b = fixture("joint")[2], fixture("moe_lr_quarter")[2]
    v2.validate_runtime_pair({"joint": a, "moe_lr_quarter": b})
    b = copy.deepcopy(b)
    b[field] = ["other.base"] if field == "frozen_names" else "c" * 64
    with pytest.raises(ValueError):
        v2.validate_runtime_pair({"joint": a, "moe_lr_quarter": b})


def test_original_audit_delegation_and_exclusive_publication(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("fixture_helpers", v2.ROOT / "tests" /
                                               "test_audit_agrimoe_moe_lr_retention_v1.py")
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    config, out = helpers.completed_fixture(tmp_path)
    for arm in v2.original.ARMS:
        start_path = out / arm / "optimizer_start_audit.json"
        start = helpers.audit.read_json(start_path)
        start.update(fixture(arm)[2])
        helpers.write(start_path, start)
        helpers.write(out / arm / "frozen_parameter_audit.json", fixture(arm)[3])
    helpers.write(out / "result.json", {**helpers.audit.read_json(out / "result.json"),
                                       "initial_fingerprint": "a" * 64})
    seal = helpers.audit.read_json(out / "prediction_seal.json")
    for name in seal["artifacts"]:
        seal["artifacts"][name] = helpers.audit.sha256_file(out / name)
    helpers.write(out / "prediction_seal.json", seal)
    result = helpers.audit.read_json(out / "result.json")
    result.update(artifacts=seal["artifacts"],
                  prediction_seal_sha256=helpers.audit.sha256_file(out / "prediction_seal.json"))
    helpers.write(out / "result.json", result)
    import os
    time = (out / "prediction_seal.json").stat().st_mtime_ns
    for path in (out / "parent_scored.json", *(out / a / "scored.json" for a in v2.original.ARMS)):
        os.utime(path, ns=(time, time))
    (out / "audit.log").write_text("ValueError: frozen list differs\n")
    before = {p: v2.original.sha256_file(p) for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU queried"))
    report = v2.audit(config)
    assert report["schema"].endswith("v2") and report["promote"] is False
    assert report["revision"]["source_failure"]["sha256"] == before[out / "audit.log"]
    assert report["joint_vs_parent"] == result["comparisons"]["joint_vs_parent"]
    assert all(v2.original.sha256_file(p) == h for p, h in before.items())
    with pytest.raises(ValueError, match="already exists"):
        v2.audit(config)
