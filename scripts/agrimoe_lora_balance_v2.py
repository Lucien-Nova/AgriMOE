"""Versioned 25:75 CDDM/Plant LoRA trial on clean GPUs5/6."""

from __future__ import annotations

import sys
from pathlib import Path

from scripts import agrimoe_lora_balance_v1 as prior

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "agrimoe.lora_balance_run.v2"
TRIAL = "agrimoe_lora_dataset_balance_20261108_gpu56_v2"
GPU_UUIDS = {
    "control": "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82",
    "candidate": "GPU-fea86bbe-0cbb-b012-7030-805976d5eb9a",
}
SAMPLING = {
    "control": {"cddm": 11999, "plantexpertvqa": 80000},
    "candidate": {"cddm": 23000, "plantexpertvqa": 68999},
    "pool": prior.SAMPLING["pool"],
    "control_order": prior.SAMPLING["control_order"],
    "candidate_order": (
        "one CDDM then three Plant; largest-remainder task quotas; cyclic task pools"
    ),
    "candidate_full_batch": {"cddm": 8, "plantexpertvqa": 24},
    "candidate_last_batch": {"cddm": 8, "plantexpertvqa": 23},
}
GATES = prior.GATES
source_config = prior.source_config
prior_data = prior.prior_data
checks = prior.checks


def validate(c, ready=False):
    out = prior.validate(c, ready, protocol=sys.modules[__name__])
    audit = prior.d.read(prior.d.checked(ROOT, c["prior_balance_audit"]))
    prior.d.require(
        audit["status"] == "CPU_AUDIT_PASS"
        and audit["experiment_id"] == prior.TRIAL
        and audit["config_sha256"]
        == "1787b474035a35603a2f4ad6f406ea1a08a94a4c72df7e2ee74f8e6da00a2fe3",
        "Completed 50:50 evidence required",
    )
    return out


def matched_plans(records, control):
    sequences = prior.control_sequences(records, control)
    streams = {
        s: prior.resample(records, sequences[s], n) for s, n in SAMPLING["candidate"].items()
    }
    order = []
    for i, cddm in enumerate(streams["cddm"]):
        order.append(cddm)
        order.extend(streams["plantexpertvqa"][3 * i : 3 * (i + 1)])
    candidate = [order[i : i + 32] for i in range(0, len(order), 32)]
    return {"control": control, "candidate": candidate}


def prepare(c, out):
    return prior.prepare(c, out, protocol=sys.modules[__name__])


def prepared(c):
    return prior.prepared(c, protocol=sys.modules[__name__])


if __name__ == "__main__":
    prior.main(protocol=sys.modules[__name__])
