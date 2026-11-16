"""Matched original-distribution LoRA continuation with species-only CE emphasis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scripts import agrimoe_plant_name_sampling_v1 as prior
from scripts import compare_agrimoe_short_decode_v1 as d

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "agrimoe.plant_species_loss.v1"
TRIAL = "agrimoe_plant_species_loss_20261116_gpu56_v1"
ORDER_SEED = prior.ORDER_SEED
EXPOSURES = prior.EXPOSURES
UPDATES = prior.UPDATES
GPU_UUIDS = {
    "control": "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82",
    "candidate": "GPU-fea86bbe-0cbb-b012-7030-805976d5eb9a",
}
EXECUTION = {"mode": "parallel_arms", "order": ["control", "candidate"]}
BUDGET = {**prior.BUDGET, "controller_seconds": 43200, "max_concurrent_jobs": 2}
SAMPLING = {
    **prior.SAMPLING,
    "candidate_species": prior.SAMPLING["control_species"],
    "species_coupling": "identical control sample indices in both arms; no class weights",
}
LOSS_WEIGHTING = {
    "scope": "training CE only; auxiliary unchanged; evaluation unweighted",
    "control_raw_weight": 1.0,
    "candidate_species_raw_weight": 1.5,
    "candidate_other_raw_weight": 1.0,
    "normalization": "fixed mean raw weight over complete candidate schedule",
    "species_exposures": 2375,
    "exposures": EXPOSURES,
    "candidate_mean_raw_weight": 1.0 + 0.5 * 2375 / EXPOSURES,
}
GATES = {
    **prior.GATES,
    "species_primary_not_lower_than_parent": True,
    "plant_primary_not_lower_than_parent": True,
    "plant_pure_token_f1_not_lower_than_control": True,
}
# This run must follow the completed negative result, not consume a pending training job.
REJECTED_RESULT_SHA = "e29e8842d306da63adcf4764c70e2c53233e93859db5ef44fd1fb5ed966835f5"


def validate(c, ready=False):
    result = prior.validate(c, ready, protocol=sys.modules[__name__])
    audit = d.read(d.checked(ROOT, c["name_sampling_audit"]))
    d.require(
        c["name_sampling_audit"]["sha256"] == REJECTED_RESULT_SHA
        and audit["experiment_id"] == prior.TRIAL
        and audit["status"] == "CPU_AUDIT_PASS"
        and audit["registered_checks_pass"] is False,
        "Completed rejected sampling recipe required",
    )
    return result


def matched_plans(records, name_keys):
    # Reuse the original-distribution arm, never the rejected name-frequency arm.
    control = prior.matched_plans(records, name_keys)["control"]
    count = sum(
        (records[i]["source"], records[i]["task"]) == ("plantexpertvqa", 1)
        for batch in control
        for i in batch
    )
    d.require(count == LOSS_WEIGHTING["species_exposures"], "Fixed species exposure normalization")
    return {"control": control, "candidate": [list(b) for b in control]}


def ce_weight(arm, source, task, contract):
    d.require(
        contract == LOSS_WEIGHTING and arm in ("control", "candidate"),
        "Fixed training loss contract and arm",
    )
    if arm == "control":
        return 1.0
    d.require(
        source in ("cddm", "plantexpertvqa") and type(task) is int,
        "Actual source/task required for loss weighting",
    )
    raw = 1.5 if (source, task) == ("plantexpertvqa", 1) else 1.0
    return raw / contract["candidate_mean_raw_weight"]


def prepare(c, out):
    return prior.prepare(c, out, protocol=sys.modules[__name__])


def prepared(c):
    return prior.prepared(c, protocol=sys.modules[__name__])


def checks(metrics):
    gates = prior.checks(metrics)
    baseline, control, candidate = (metrics[a] for a in ("baseline", "control", "candidate"))
    gates["retention"] = {
        "species_primary_ge_parent": candidate["primary"]["dataset_task"]["plantexpertvqa::1"]
        >= baseline["primary"]["dataset_task"]["plantexpertvqa::1"],
        "plant_primary_ge_parent": candidate["primary"]["dataset"]["plantexpertvqa"]
        >= baseline["primary"]["dataset"]["plantexpertvqa"],
        "plant_pure_token_f1_ge_control": candidate["by_dataset"]["plantexpertvqa"]["micro"][
            "token_f1"
        ]
        >= control["by_dataset"]["plantexpertvqa"]["micro"]["token_f1"],
    }
    return gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepare-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(d.read(args.config), args.prepare_dir)
    print("CPU_DATA_CONTRACT_PASS; zero model calls", flush=True)


if __name__ == "__main__":
    main()
