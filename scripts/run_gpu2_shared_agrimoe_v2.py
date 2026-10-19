#!/usr/bin/env python3
"""Warmup-only shared-resource revision: same-owner restarts and normalized CUDA UUID."""
from __future__ import annotations
import os
import sys
from contextlib import contextmanager
from scripts import run_gpu2_shared_agrimoe as base
from scripts import tune_agrimoe_adaptation_warmup_dev_v2 as compatibility


def check_resources(config, *, resident=False):
    base.resources.require_offline_environment()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != base.GPU2:
        raise PermissionError("Physical GPU2 required")
    base.resources.GPU5_UUID = base.GPU2
    gpu, free, pids = base.resources._gpu_query()
    if gpu != base.GPU2:
        raise PermissionError("GPU UUID differs")
    foreign = [p for p in pids if p != os.getpid()]
    for pid in foreign:
        if base.process_identity(pid)["uid"] not in config["approved_owner_uids"]:
            raise RuntimeError(f"GPU2 has unregistered resource owner: PID {pid}")
    minimum = config["resident_min_free_mib"] if resident else config["load_min_free_mib"]
    if free < minimum:
        raise RuntimeError(f"GPU2 free {free} MiB below shared floor {minimum}")
    return {
        "gpu_uuid": gpu,
        "free_mib": free,
        "co_tenant_pids": foreign,
        "memory_fraction": config["memory_fraction"],
    }


@contextmanager
def amended_warmup(config, receipt):
    train = compatibility.original
    before, writer, lease_before = train.gpu_processes, train.write_json, train.exclusive_gpu

    def processes(device_uuid):
        if device_uuid != base.GPU2:
            raise PermissionError("Warmup device differs")
        observed = before(device_uuid)
        check_resources(config, resident=os.getpid() in observed)
        return {
            pid
            for pid in observed
            if pid == os.getpid()
            or base.process_identity(pid)["uid"] not in config["approved_owner_uids"]
        }

    def write(path, value):
        if path.name in {"lineage.json", "comparison.json", "summary.json"}:
            value = {**value, "shared_resource_amendment": receipt}
        writer(path, value)
        if path.name == "registration.json":
            writer(path.parent / "resource_amendment.json", receipt)

    @contextmanager
    def lease(device_uuid):
        with lease_before(device_uuid):
            train.torch.cuda.set_per_process_memory_fraction(config["memory_fraction"])
            yield

    train.gpu_processes, train.write_json, train.exclusive_gpu = processes, write, lease
    try:
        yield train
    finally:
        train.gpu_processes, train.write_json, train.exclusive_gpu = before, writer, lease_before


if __name__ == "__main__":
    if "--phase" in sys.argv:
        value = sys.argv[sys.argv.index("--phase") + 1]
        if value not in {"warmup", "check"}:
            raise PermissionError("Completed confirmation cannot be rerun")
    else:
        sys.argv += ["--phase", "warmup"]
    base.check_resources = check_resources
    base.amended_warmup = amended_warmup
    base.main()
