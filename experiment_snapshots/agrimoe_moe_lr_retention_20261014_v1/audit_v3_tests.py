import copy
import importlib.util
import os
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("coverage_revision", HERE / "audit_v3.py")
v3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v3)
_spec = importlib.util.spec_from_file_location("fixture_helpers", v3.v2.ROOT / "tests" /
                                           "test_audit_agrimoe_moe_lr_retention_v1.py")
helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helpers)


def fixture(tmp_path):
    config_path, out = helpers.completed_fixture(tmp_path)
    config = helpers.audit.read_json(config_path)
    prepared = helpers.audit.read_json(out / "prepare.json")
    parent = helpers.audit.read_json(Path(config["parent_registration"]["path"]))
    visual = helpers.audit.read_json(Path(parent["visual_path_registration"]["path"]))
    prior = helpers.audit.read_json(Path(visual["contract_registration"]["path"]))
    old = helpers.audit.read_json(Path(prior["artifacts"]["source_registration"]["path"]))
    manifests = list(config["paper_evidence_manifests"]) + [
        prior["artifacts"]["prior_evidence_manifest"], old["inputs"]["protected_assets_manifest"]]
    entries = []
    for spec in manifests:
        data = helpers.audit.read_json(Path(spec["path"]))
        entries.extend(data.get("artifacts", data.get("assets")))
    # Exactly those entries formerly missed by the runner's flat collector.
    # Keep every manifest itself anchored in the unchanged flat map.
    anchors = {s["path"] for s in manifests}
    for entry in entries:
        if entry["path"] not in anchors:
            prepared["inputs_sha256"].pop(entry["path"], None)
    return config_path, config, prepared, out, manifests


def test_verified_closure_and_flat_map_not_mutated(tmp_path, monkeypatch):
    _, config, prepared, out, manifests = fixture(tmp_path)
    before = copy.deepcopy(prepared)
    original_read = v3.original.read_json
    forbidden = set()
    for spec in manifests:
        data = original_read(Path(spec["path"]))
        forbidden.update(Path(e["path"]) for e in data.get("artifacts", data.get("assets")))
    def guarded(path):
        assert Path(path) not in forbidden, "entry content read instead of bytes hashing"
        return original_read(path)
    monkeypatch.setattr(v3.original, "read_json", guarded)
    closure, report = v3.build_coverage(config, prepared, out)
    assert prepared == before
    assert report["missing_flat_count"] > 0
    assert report["flat_all_entries_covered"] is False
    assert sorted(a["entry_count"] for a in report["manifest_anchors"]) == [9, 20, 32, 56]
    assert set(prepared["inputs_sha256"]) <= set(closure)
    v3.original.require_registered_inputs(closure, {"assets": prepared["protected_assets"]})
    with pytest.raises(ValueError, match="coverage"):
        v3.original.require_registered_inputs(closure, {"path": str(tmp_path / "extra"), "sha256": "a" * 64})


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("failure", ["missing_anchor", "wrong_anchor", "manifest_bytes"])
def test_each_manifest_needs_matching_prepare_byte_anchor(tmp_path, index, failure):
    _, config, prepared, out, manifests = fixture(tmp_path)
    spec = manifests[index]
    if failure == "missing_anchor":
        prepared["inputs_sha256"].pop(spec["path"])
    elif failure == "wrong_anchor":
        prepared["inputs_sha256"][spec["path"]] = "a" * 64
    else:
        Path(spec["path"]).write_text("modified manifest")
    with pytest.raises(ValueError):
        v3.build_coverage(config, prepared, out)


@pytest.mark.parametrize("failure", ["sha_conflict", "entry_bytes", "before", "after", "prepare_assets",
                                     "extra_path_field", "nested_path", "extra_entry", "duplicate", "wrong_size"])
def test_no_unverified_entries_or_protected_record_mismatch(tmp_path, failure):
    _, config, prepared, out, manifests = fixture(tmp_path)
    spec = manifests[0]
    data = helpers.audit.read_json(Path(spec["path"]))
    entry = data["artifacts"][0]
    if failure == "sha_conflict":
        prepared["inputs_sha256"][entry["path"]] = "a" * 64
    elif failure == "entry_bytes":
        Path(entry["path"]).write_text("modified asset")
    elif failure in ("before", "after"):
        name = "protected_assets_before.json" if failure == "before" else "protected_assets_verified.json"
        helpers.write(out / name, [])
    elif failure == "prepare_assets":
        prepared["protected_assets"] = []
    else:
        if failure == "extra_path_field":
            entry["additional_path"] = str(tmp_path / "unregistered")
        elif failure == "nested_path":
            entry["mtime_ns"] = {"path": str(tmp_path / "unregistered"), "sha256": "a" * 64}
        elif failure == "extra_entry":
            data["artifacts"].append(helpers.spec(helpers.write(tmp_path / "extra.json", {})))
        elif failure == "duplicate":
            data["artifacts"][1] = dict(entry)
        else:
            entry["size"] = 987654321
        helpers.write(Path(spec["path"]), data)
        # Even if this new manifest were byte-anchored, structural/count violations fail.
        spec["sha256"] = helpers.audit.sha256_file(Path(spec["path"]))
        prepared["inputs_sha256"][spec["path"]] = spec["sha256"]
    with pytest.raises(ValueError):
        v3.build_coverage(config, prepared, out)


@pytest.mark.parametrize("tamper", [None, "gate", "unregistered_path"])
def test_delegated_full_audit_publication_or_fail_closed(tmp_path, monkeypatch, tamper):
    config_path, config, prepared, out, _ = fixture(tmp_path)
    helpers.write(out / "prepare.json", prepared)
    for arm in v3.original.ARMS:
        path = out / arm / "optimizer_start_audit.json"
        start = helpers.audit.read_json(path)
        start.update(initial_fingerprint="a" * 64, frozen_fingerprint="b" * 64,
                     frozen_names=["base.weight", "base.bias"])
        helpers.write(path, start)
        helpers.write(out / arm / "frozen_parameter_audit.json",
                      {"unchanged": True, "before": "b" * 64, "after": "b" * 64})
    (out / "audit.log").write_text("ValueError: frozen list differs\n")
    seal = helpers.audit.read_json(out / "prediction_seal.json")
    seal["artifacts"] = {name: helpers.audit.sha256_file(out / name) for name in seal["artifacts"]}
    helpers.write(out / "prediction_seal.json", seal)
    result = helpers.audit.read_json(out / "result.json")
    result.update(initial_fingerprint="a" * 64, artifacts=seal["artifacts"],
                  prediction_seal_sha256=helpers.audit.sha256_file(out / "prediction_seal.json"))
    if tamper == "gate":
        result["continue_gate_passed"] = False
    helpers.write(out / "result.json", result)
    time = (out / "prediction_seal.json").stat().st_mtime_ns
    for path in (out / "parent_scored.json", *(out / a / "scored.json" for a in v3.original.ARMS)):
        os.utime(path, ns=(time, time))
    if tamper == "unregistered_path":
        saved = v3.original.require_registered_inputs
        def extra(inputs, *registrations):
            saved(inputs, *registrations, {"path": str(tmp_path / "not_bound"), "sha256": "a" * 64})
        monkeypatch.setattr(v3.original, "require_registered_inputs", extra)
    before = {p: helpers.audit.sha256_file(p) for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU queried"))
    if tamper:
        with pytest.raises(ValueError):
            v3.audit(config_path)
        assert not (out / "completion_audit.json").exists()
    else:
        report = v3.audit(config_path)
        assert report["schema"].endswith("v3") and report["promote"] is False
        assert report["coverage"]["missing_flat_count"] > 0
        assert report["inputs_sha256"] == prepared["inputs_sha256"]
        assert report["revision"]["coverage_revision"]["v2_failure"]["persisted"] is False
        assert report["joint_vs_parent"] == result["comparisons"]["joint_vs_parent"]
        with pytest.raises(ValueError, match="already exists"):
            v3.audit(config_path)
    assert all(helpers.audit.sha256_file(p) == h for p, h in before.items())
