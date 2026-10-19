#!/usr/bin/env python3
"""User-authorized resource amendment; retain frozen scientific registrations and checkpoints."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from scripts.prepare_w35_candidate_head_pilot import digest
from scripts import run_w35_native_dense_fallback_gpu5 as resources

ROOT = Path(__file__).resolve().parents[1]
GPU2 = "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0"


def process_identity(pid):
    folder = Path(f"/proc/{pid}")
    stat = (folder / "stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": pid, "uid": folder.stat().st_uid, "start_ticks": stat[19]}


def check_resources(config, *, resident=False):
    resources.require_offline_environment()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU2:
        raise PermissionError("Physical GPU2 required")
    resources.GPU5_UUID = GPU2
    uuid, free, pids = resources._gpu_query()
    if uuid != GPU2:
        raise PermissionError("GPU UUID differs")
    approved = {spec["pid"]: spec for spec in config["approved_processes"]}
    foreign = [p for p in pids if p != os.getpid()]
    for pid in foreign:
        if pid not in approved or process_identity(pid) != approved[pid]:
            raise RuntimeError(f"Unregistered GPU2 co-tenant PID {pid}")
    floor = config["resident_min_free_mib"] if resident else config["load_min_free_mib"]
    if free < floor:
        raise RuntimeError(f"GPU2 free {free} MiB below shared floor {floor}")
    return {
        "gpu_uuid": uuid,
        "free_mib": free,
        "co_tenant_pids": foreign,
        "memory_fraction": config["memory_fraction"],
    }


def load_registration(path, sha):
    if digest(path) != sha:
        raise ValueError("Shared resource registration changed")
    c = json.loads(path.read_text())
    if (
        c.get("status") != "USER_AUTHORIZED_GPU2_SHARED_EXECUTION"
        or c.get("gpu_uuid") != GPU2
        or c.get("user_authorized_sharing") is not True
        or c.get("memory_fraction") != 0.4
        or c.get("load_min_free_mib") != 24000
        or c.get("resident_min_free_mib") != 6000
    ):
        raise PermissionError("Explicit bounded shared resource registration required")
    for spec in c["implementation"]:
        if digest(ROOT / spec["path"]) != spec["sha256"]:
            raise ValueError("Shared entry dependency changed")
    for name in ["confirmation", "warmup"]:
        spec = c[name]
        if digest(ROOT / spec["path"]) != spec["sha256"]:
            raise ValueError("Frozen scientific registration changed")
    return c


@contextmanager
def amended_confirmation(c, receipt):
    from scripts import resume_native_dense_gpu2_confirmation as target

    before = target.transport.resource_gate
    score_before = target.core.confirmation_result

    def score(*args):
        result = score_before(*args)
        result["shared_resource_amendment"] = receipt
        return result

    target.transport.resource_gate = lambda config, resident=False: check_resources(
        c, resident=resident
    )
    target.core.confirmation_result = score
    try:
        yield target
    finally:
        target.transport.resource_gate = before
        target.core.confirmation_result = score_before


@contextmanager
def amended_warmup(c, receipt):
    from scripts import tune_agrimoe_adaptation_warmup_dev as train

    before = train.gpu_processes
    writer = train.write_json
    lease_before = train.exclusive_gpu

    def processes(uuid):
        if uuid != GPU2:
            raise PermissionError("Warmup device differs")
        check_resources(c, resident=os.getpid() in before(uuid))
        return before(uuid) - {p["pid"] for p in c["approved_processes"]}

    def write(path, value):
        if path.name in {"lineage.json", "comparison.json", "summary.json"}:
            value = {**value, "shared_resource_amendment": receipt}
        writer(path, value)
        if path.name == "registration.json":
            writer(path.parent / "resource_amendment.json", receipt)

    @contextmanager
    def lease(uuid):
        with lease_before(uuid):
            import torch

            torch.cuda.set_per_process_memory_fraction(c["memory_fraction"])
            yield

    train.gpu_processes = processes
    train.write_json = write
    train.exclusive_gpu = lease
    try:
        yield train
    finally:
        train.gpu_processes = before
        train.write_json = writer
        train.exclusive_gpu = lease_before


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument(
        "--phase", choices=["pipeline", "confirmation", "warmup", "check"], default="pipeline"
    )
    a = p.parse_args()
    c = load_registration(a.config, a.sha256)
    receipt = {
        "registration_path": str(a.config.resolve()),
        "registration_sha256": a.sha256,
        "user_authorized_sharing": True,
        "gpu_uuid": GPU2,
        "memory_fraction": 0.4,
        "scientific_protocol_unchanged": True,
        "original_exclusive_resource_policy_superseded": True,
    }
    if a.phase == "pipeline":
        check_resources(c)
        for phase in ["confirmation", "warmup"]:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "scripts.run_gpu2_shared_agrimoe",
                    "--config",
                    str(a.config.resolve()),
                    "--sha256",
                    a.sha256,
                    "--phase",
                    phase,
                ],
                cwd=ROOT,
                check=True,
            )
            if phase == "confirmation":
                s = c["confirmation"]
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "scripts.assemble_agrimoe_paper_evidence",
                        "--config",
                        s["path"],
                        "--config-sha256",
                        s["sha256"],
                        "--output",
                        "outputs/agrimoe_paper_evidence_20261010_v1",
                    ],
                    cwd=ROOT,
                    check=True,
                )
        return
    if a.phase == "check":
        print(json.dumps(check_resources(c)), flush=True)
        return
    if a.phase == "confirmation":
        with amended_confirmation(c, receipt) as target:
            s = c["confirmation"]
            sys.argv = ["confirmation", "--config", s["path"], "--sha256", s["sha256"]]
            target.main()
    else:
        check_resources(c)
        with amended_warmup(c, receipt) as train:
            s = c["warmup"]
            config = json.loads((ROOT / s["path"]).read_text())
            train.main(
                [
                    "--mode",
                    "run",
                    "--config",
                    s["path"],
                    "--config-sha256",
                    s["sha256"],
                    "--output-dir",
                    config["output_dir"],
                    "--gpu-uuid",
                    GPU2,
                    "--authorize-gpu-uuid",
                    GPU2,
                ]
            )


if __name__ == "__main__":
    main()
