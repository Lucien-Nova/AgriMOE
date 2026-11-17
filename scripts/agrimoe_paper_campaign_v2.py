"""Explicit recovery of the paper queue, reusing only the sealed valid v1 baseline."""

from __future__ import annotations

import sys
from pathlib import Path

from scripts import agrimoe_paper_campaign_v1 as shared

TRIAL = "agrimoe_paper_final_20261118_v2"
BUDGET = {**shared.BUDGET, "total_gpu_seconds": shared.BUDGET["total_gpu_seconds"] - 361}
INHERITANCE = {
    "run": (
        "/home/remote/lichen/code/AgriMoE/.worktrees/paper-final-20261117/outputs/"
        "agrimoe_paper_final_20261117_v1"
    ),
    "registration_sha256": "318ce9bbabbbde797402b4f3d295aa3f2c8248c73d9abb6c87ac986d3f2453f1",
    "source_tree_sha256": "e53e083a01237235ce0fcd2d0a6fd9a8c30742ddfb957cce06dc2a84a2a39a7a",
    "baseline_seal_sha256": "97319c568a5fcde1504bda6e663b407deeda3cbc3fababf7da50337e2367fecb",
    "baseline_receipt_sha256": "000b8b6c392ccdc1e6f5aba58edbdab80187a115de9b5429d88bb4f25ea4a1cd",
    "source_audit_sha256": "82ad65778ee425576fe30bdaf6107b3e61bdb8b44bd6888a27d4a98624b663a9",
    "failure_report": {
        "path": (
            "/home/remote/lichen/code/AgriMoE/.worktrees/paper-final-20261117/"
            "experiment_results/agrimoe_paper_final_20261117_v1_failure.json"
        ),
        "sha256": "d380a6dfd7bc5df131b298f0e084ab6418fadc684399b1158be7d8502b703616",
    },
    "discarded_worker_seconds_upper_bound": 361,
    "discarded_generation_requests_upper_bound": 1,
    "discarded_lm_forwards_upper_bound": 96,
}


def validate(c, ready=False):
    from scripts.agrimoe_plant_visual_probe_v2 import exact

    root = shared.validate(c, ready, protocol=sys.modules[__name__])
    exact(c["baseline_inheritance"], INHERITANCE, "Pinned v1 baseline provenance")
    exact(c["efficiency_gate"], True, "Real timing gate before remaining Test jobs")
    failure = shared.d.read(shared.d.checked(shared.ROOT, INHERITANCE["failure_report"]))
    shared.d.require(
        failure["status"] == "FAILED_AFTER_VALID_BASELINE"
        and failure["baseline_audit"]["requests"] == 2283
        and failure["valid_final_performance_metrics"] is False,
        "Retained original failure required",
    )
    return root


def source_baseline(c):
    from scripts.train_agrimoe_lora_scale_v1 import verify_seal

    d = shared.d
    spec = c["baseline_inheritance"]
    run = Path(spec["run"])
    out = run / "dev_correct"
    d.require(
        d.digest(run / "registration.json") == spec["registration_sha256"]
        and d.read(run / "provenance.json")["source_tree_sha256"] == spec["source_tree_sha256"],
        "Original registration/source identity",
    )
    d.require(
        d.digest(out / "measurement_seal.json") == spec["baseline_seal_sha256"]
        and d.digest(out / "receipt.json") == spec["baseline_receipt_sha256"]
        and d.digest(out / "audit.json") == spec["source_audit_sha256"],
        "Original completed baseline hashes",
    )
    verify_seal(
        out, "measurement_seal.json", {"setup.json", "private_predictions.jsonl", "runtime.json"}
    )
    receipt = d.read(out / "receipt.json")
    audit = d.read(out / "audit.json")
    d.require(
        receipt["exit_code"] == 0
        and receipt["config_sha256"] == spec["registration_sha256"]
        and receipt["measurement_seal_sha256"] == spec["baseline_seal_sha256"]
        and audit["status"] == "JOB_EVIDENCE_AUDIT_PASS"
        and audit["requests"] == 2283,
        "Real original exit0 and complete baseline audit",
    )
    return out, receipt


def verify_inheritance(c, path, out, receipt):
    d = shared.d
    original, source_receipt = source_baseline(c)
    binding = d.read(out / "inheritance.json")
    d.require(
        receipt == source_receipt
        and d.digest(out / "receipt.json") == c["baseline_inheritance"]["baseline_receipt_sha256"],
        "Inherited receipt must remain original;never forge new execution",
    )
    d.require(
        binding["kind"] == "INHERITED_COMPLETED_MEASUREMENT"
        and binding["current_registration_sha256"] == d.digest(path)
        and binding["current_source_tree_sha256"] == c["source_tree_sha256"]
        and binding["source"] == c["baseline_inheritance"]
        and binding["new_model_requests"] == 0,
        "Explicit inherited/current registration binding",
    )
    for name in (
        "setup.json",
        "private_predictions.jsonl",
        "runtime.json",
        "measurement_seal.json",
    ):
        d.require(
            d.digest(out / name) == d.digest(original / name), "Inherited measurement differs"
        )


def inherit_baseline(c, path, root, job):
    d = shared.d
    source, receipt = source_baseline(c)
    d.require(
        job["id"] == "dev_correct" and job["indices"] == list(range(2283)),
        "Only complete registered Development replay can be inherited",
    )
    out = root / "dev_correct"
    out.mkdir()
    for name in (
        "setup.json",
        "private_predictions.jsonl",
        "runtime.json",
        "measurement_seal.json",
        "receipt.json",
    ):
        with (out / name).open("xb") as stream:
            stream.write((source / name).read_bytes())
    shared.durable_json(
        out / "inheritance.json",
        {
            "kind": "INHERITED_COMPLETED_MEASUREMENT",
            "source": c["baseline_inheritance"],
            "current_registration_sha256": d.digest(path),
            "current_source_tree_sha256": c["source_tree_sha256"],
            "new_model_requests": 0,
            "elapsed_seconds_scope": "original v1 worker,charged once in cumulative budget",
            "original_receipt_preserved": True,
        },
    )
    verify_inheritance(c, path, out, receipt)
    audit = shared.audit_job(c, root, job, receipt)
    d.require(
        audit == d.read(source / "audit.json"), "Independent inherited full replay audit differs"
    )
    shared.durable_json(out / "audit.json", audit)
    shared.durable_json(root / "baseline_barrier.json", audit)
    return receipt


if __name__ == "__main__":
    shared.main()
