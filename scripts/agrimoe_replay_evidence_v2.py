"""Durable phase evidence and exact replay diagnostics; never assigns model scores."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path

from scripts import compare_agrimoe_short_decode_v1 as d

STAGES = (
    "setup",
    "baseline_generation",
    "control_training",
    "control_generation",
    "candidate_training",
    "candidate_generation",
)


def durable_json(path, payload):
    # Exclusive creation keeps failed and completed evidence immutable.
    with Path(path).open("x") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(Path(path).parent)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def persist_stage(out, stage, documents, checkpoints=None):
    import torch

    d.require(stage in STAGES and bool(documents), "Known nonempty evidence stage")
    directory = Path(out) / "stages" / stage
    directory.parent.mkdir(exist_ok=True)
    directory.mkdir()
    checkpoints = checkpoints or {}
    d.require(not set(documents) & set(checkpoints), "Distinct stage artifact names")
    for name in (*documents, *checkpoints):
        d.require(
            Path(name).name == name and name not in (".", "..", "stage_seal.json"),
            "Local stage artifact name required",
        )
    for name, value in documents.items():
        durable_json(directory / name, value)
    for name, value in checkpoints.items():
        with (directory / name).open("xb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
    seal = {name: d.digest(directory / name) for name in (*documents, *checkpoints)}
    durable_json(directory / "stage_seal.json", seal)
    sync_directory(directory)
    sync_directory(directory.parent)
    sync_directory(out)
    return seal


def verify_stage(out, stage):
    d.require(stage in STAGES, "Known evidence stage")
    directory = Path(out) / "stages" / stage
    seal = d.read(directory / "stage_seal.json")
    d.require(
        bool(seal)
        and all(
            Path(n).name == n
            and n not in (".", "..", "stage_seal.json")
            and d.digest(directory / n) == h
            for n, h in seal.items()
        ),
        "Stage seal mismatch",
    )
    return seal


def complete_stages(out):
    out = Path(out)
    for stage in STAGES:
        verify_stage(out, stage)
    durable_json(
        out / "stages_manifest.json",
        {stage: d.digest(out / "stages" / stage / "stage_seal.json") for stage in STAGES},
    )
    sync_directory(out)


def verify_stages(out):
    out = Path(out)
    manifest = d.read(out / "stages_manifest.json")
    d.require(set(manifest) == set(STAGES), "All completed evidence stages required")
    for stage in STAGES:
        d.require(
            manifest[stage] == d.digest(out / "stages" / stage / "stage_seal.json"),
            "Stage manifest mismatch",
        )
        verify_stage(out, stage)


def execution_snapshot():
    import numpy as np
    import torch

    initialized = torch.cuda.is_initialized()
    rng = hashlib.sha256()
    rng.update(repr(random.getstate()).encode())
    ns = np.random.get_state()
    rng.update(ns[0].encode() + ns[1].tobytes() + repr(ns[2:]).encode())
    rng.update(torch.get_rng_state().numpy().tobytes())
    if initialized:
        for state in torch.cuda.get_rng_state_all():
            rng.update(state.cpu().numpy().tobytes())
    config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    return {
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_initialized": initialized,
        "rng_sha256": rng.hexdigest(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cuda_flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
        "cuda_mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "cuda_math_sdp": torch.backends.cuda.math_sdp_enabled(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cpu_threads": torch.get_num_threads(),
        "cublas_workspace_config": config
        if config in (None, ":4096:8", ":16:8")
        else "UNRECOGNIZED",
    }


def exact_tree(left, right):
    import torch

    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (
            isinstance(left, torch.Tensor)
            and isinstance(right, torch.Tensor)
            and left.dtype == right.dtype
            and left.shape == right.shape
            and torch.equal(left.detach().cpu(), right.detach().cpu())
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(exact_tree(v, right[k]) for k, v in left.items())
    if isinstance(left, (tuple, list)) and type(left) is type(right):
        return len(left) == len(right) and all(exact_tree(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def replay_diagnostics(rows, bank, expected):
    import torch

    wanted_rows, wanted = expected["predictions"], expected["bank"]
    identities = [r["sample_id"] for r in rows]
    expected_ids = [r["sample_id"] for r in wanted_rows]
    aligned = identities == expected_ids and len(set(identities)) == len(identities)
    topology = set(bank) == set(wanted) and all(
        v.shape == wanted[n].shape and v.dtype == wanted[n].dtype for n, v in bank.items()
    )
    finite = topology and all(
        bool(torch.isfinite(v).all()) and bool(torch.isfinite(wanted[n]).all())
        for n, v in bank.items()
    )
    mismatches = sum(r != e for r, e in zip(rows, wanted_rows)) if aligned else None
    changed_tensors = changed_elements = 0
    peak = square = reference_square = 0.0
    if finite:
        for name, value in bank.items():
            other = wanted[name]
            if not torch.equal(value, other):
                delta = value.detach().cpu().double() - other.detach().cpu().double()
                changed_tensors += 1
                changed_elements += int((value.detach().cpu() != other.detach().cpu()).sum())
                peak = max(peak, float(delta.abs().max()))
                square += float(delta.square().sum())
            reference_square += float(other.detach().cpu().double().square().sum())
    result = {
        "prediction_rows": len(rows),
        "expected_prediction_rows": len(wanted_rows),
        "prediction_identity_match": aligned,
        "different_prediction_rows": mismatches,
        "predictions_exact": aligned and rows == wanted_rows,
        "bank_topology_match": topology,
        "bank_finite": finite,
        "different_weight_tensors": changed_tensors if finite else None,
        "different_weight_elements": changed_elements if finite else None,
        "max_abs_weight_delta": peak if finite else None,
        "l2_weight_delta": math.sqrt(square) if finite else None,
        "relative_l2_weight_delta": math.sqrt(square / reference_square)
        if finite and reference_square > 0
        else None,
        "weights_exact": finite and changed_tensors == 0,
    }
    result["passed"] = result["predictions_exact"] and result["weights_exact"]
    return result


def check_replay(out, rows, bank, expected):
    # Both stages are durable before a comparison can abort the worker.
    verify_stage(out, "control_training")
    verify_stage(out, "control_generation")
    report = replay_diagnostics(rows, bank, expected)
    durable_json(Path(out) / "control_replay_diagnostics.json", report)
    d.require(report["passed"], "Historical LoRA control replay differs; diagnostics persisted")
    return report
