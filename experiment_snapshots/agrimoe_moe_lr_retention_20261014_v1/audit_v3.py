#!/usr/bin/env python3
"""Transitive, prepare-anchored coverage revision; no training or base reload."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("retention_checkpoint_revision", HERE / "audit_v2.py")
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
original = v2.original
require = original.require


def canonical(path):
    return str(original.resolve(path).resolve())


def build_coverage(config, prepared, out):
    """Only four flat-anchored manifests may add direct entries to the closure."""
    flat = prepared["inputs_sha256"]
    require(isinstance(flat, dict) and bool(flat), "prepared flat inputs required")
    closure = {}
    for path, digest in flat.items():
        name = canonical(path)
        require(name not in closure or closure[name] == digest, "flat SHA conflict")
        v2.digest_record(digest, "prepared input")
        closure[name] = digest
    baseline = dict(closure)

    def read_bound(spec):
        name = canonical(spec["path"])
        require(baseline.get(name) == spec["sha256"], "missing/mismatched prepare hash anchor")
        return original.read_json(original.checked(spec))

    parent = read_bound(config["parent_registration"])
    visual = read_bound(parent["visual_path_registration"])
    prior = read_bound(visual["contract_registration"])
    old = read_bound(prior["artifacts"]["source_registration"])
    papers = config.get("paper_evidence_manifests")
    require(isinstance(papers, list) and len(papers) == 2, "two paper manifests required")
    manifests = [("paper", spec, "artifacts", None) for spec in papers]
    manifests += [("prior", prior["artifacts"]["prior_evidence_manifest"], "artifacts", 20),
                  ("protected", old["inputs"]["protected_assets_manifest"], "assets", 9)]
    anchors, paper_counts = [], []
    for kind, spec, key, count in manifests:
        entries = read_bound(spec)[key]
        require(isinstance(entries, list), "invalid manifest entries")
        if kind == "paper":
            paper_counts.append(len(entries))
        else:
            require(len(entries) == count, "manifest entry count differs")
        seen = set()
        for entry in entries:
            # Size/mtime are metadata, never a license to follow nested path specs.
            require(isinstance(entry, dict) and {"path", "sha256"} <= set(entry) and
                    set(entry) <= {"path", "sha256", "size", "mtime_ns"},
                    "unexpected manifest entry/path fields")
            for metadata in ("size", "mtime_ns"):
                if metadata in entry:
                    require(type(entry[metadata]) is int and entry[metadata] >= 0,
                            "invalid manifest metadata/extra path")
            name = canonical(entry["path"])
            require(name not in seen, "duplicate manifest entry path")
            seen.add(name)
            require(not Path(name).is_relative_to(Path(out).resolve()),
                    "manifest entry inside current output")
            require(name not in closure or closure[name] == entry["sha256"],
                    "transitive SHA conflict")
            path = original.checked(entry)  # Direct bytes hash only; never parse entry content.
            if "size" in entry:
                require(entry["size"] == path.stat().st_size, "manifest size differs")
            closure[name] = entry["sha256"]
        anchors.append({"kind": kind, "path": canonical(spec["path"]),
                        "sha256": spec["sha256"], "entry_count": len(entries)})
        if kind == "protected":
            assets = [{"path": e["path"], "sha256": e["sha256"],
                       "size": original.resolve(e["path"]).stat().st_size} for e in entries]
            require(prepared["protected_assets"] == assets, "prepare protected assets differ")
            for filename in ("protected_assets_before.json", "protected_assets_verified.json"):
                require(original.read_json(Path(out) / filename) == assets,
                        "protected before/after records differ")
    require(sorted(paper_counts) == [32, 56], "paper32+56 counts differ")
    missing = sorted(set(closure) - set(baseline))
    return closure, {"mode": "prepare_flat_plus_direct_entries_of_four_prepare_hash_anchored_manifests",
                     "flat_all_entries_covered": not missing,
                     "flat_path_count": len(baseline), "verified_closure_path_count": len(closure),
                     "missing_flat_count": len(missing), "missing_flat_paths": missing,
                     "manifest_anchors": anchors,
                     "transitive_entry_hashes": {p: closure[p] for p in missing},
                     "prepare_mutated": False, "recursive_entry_expansion": False}


def audit(config_path):
    config_path = Path(config_path)
    config = original.read_json(config_path)
    out = original.resolve(config["output_dir"])
    original.preflight(out, config)  # Full seal/COMPLETE/exit prerequisites before metadata traversal.
    prepared = original.read_json(out / "prepare.json")
    closure, coverage = build_coverage(config, prepared, out)
    flat = dict(prepared["inputs_sha256"])
    saved_require, saved_json = original.require_registered_inputs, v2.json

    def transitive_require(inputs, *registrations):
        require(inputs == flat, "prepared input map changed")
        # The original predicate still rejects every extra path and wrong digest.
        return saved_require(closure, *registrations)

    def publication(value, **kwargs):
        if isinstance(value, dict) and value.get("schema") == "agrimoe.moe_lr_retention.completion_audit.v2":
            latest, latest_report = build_coverage(config, prepared, out)
            require(latest == closure and latest_report == coverage, "coverage closure changed")
            value["schema"] = "agrimoe.moe_lr_retention.completion_audit.v3"
            value["coverage"] = coverage
            value["revision"]["coverage_revision"] = {
                "reason": "direct manifest entries are transitively prepare-hash-bound, not all flat-listed",
                "code": {"path": str(HERE / "audit_v3.py"),
                         "sha256": original.sha256_file(HERE / "audit_v3.py")},
                "tests": {"path": str(HERE / "audit_v3_tests.py"),
                          "sha256": original.sha256_file(HERE / "audit_v3_tests.py")},
                "v2_failure": {"persisted": False, "log_path": None,
                               "error": "ValueError: input registration coverage differs",
                               "source": "prior v2 trial command output; not persisted to a log"}}
            value["scope_limits"].append(
                "Coverage is transitive through four prepare-byte-hash-anchored manifests; missing flat entries are explicitly reported, not retroactively added to prepare.")
        return json.dumps(value, **kwargs)

    original.require_registered_inputs = transitive_require
    v2.json = SimpleNamespace(loads=json.loads, dumps=publication)
    try:
        return v2.audit(config_path)
    finally:
        original.require_registered_inputs, v2.json = saved_require, saved_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
