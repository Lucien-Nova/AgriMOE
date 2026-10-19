"""GPU5 blind outputs for the single audited accumulation-32 3/8 delta."""

from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path

import torch

from scripts import evaluate_w35_accum32_horizon128_outputs as engine
from scripts import evaluate_w35_accum32_horizon128_outputs_gpu5_v2 as source_gpu5
from scripts import w35_accum32_horizon128_three_eighths_outputs as contract
from scripts.evaluate_w35_label_blind_development import checked, sha256
from scripts.w35_frozen_runtime import ROOT


SOURCE_CONFIG = ROOT / "configs/formal_comparisons/stage3/w35_accum32_horizon128_outputs_gpu5_v2.json"
SOURCE_CONFIG_SHA = "9c3a55d7d1a7a2aa29ab54c46b599d7ee4277d54a8a0083a7911f50fb333420f"
HALF_ROOT = ROOT / "outputs/w35_accum32_horizon128_three_eighths_delta_20260911_v1"
OUTPUT = "outputs/w35_accum32_horizon128_three_eighths_outputs_gpu5_20260911_v1"
LOGDIR = "logs/w35_accum32_horizon128_three_eighths_outputs_gpu5_20260911_v1"
SCRIPT = "scripts/evaluate_w35_accum32_horizon128_three_eighths_outputs_gpu5_v1.py"
TEST = "tests/test_w35_accum32_horizon128_three_eighths_output_runner.py"
IMPLEMENTATION = (
    SCRIPT,
    TEST,
    "scripts/w35_accum32_horizon128_three_eighths_outputs.py",
    "tests/test_w35_accum32_horizon128_three_eighths_outputs.py",
    "scripts/materialize_w35_accum32_horizon128_three_eighths_v1.py",
    "tests/test_w35_accum32_horizon128_three_eighths_v1.py",
    "scripts/materialize_w35_accum32_horizon128_half_delta_v2.py",
    "tests/test_w35_accum32_horizon128_half_delta_v2.py",
    "scripts/materialize_w35_accum32_horizon128_half_delta_v1.py",
    "tests/test_w35_accum32_horizon128_half_delta_v1.py",
)
FIXED = {
    **engine.FIXED,
    "status": "W35_ACCUM32_HORIZON128_THREE_EIGHTHS_DELTA_OUTPUTS_REGISTERED",
    "gpu_uuid": source_gpu5.GPU_UUID,
    "output": OUTPUT,
    "logdir": LOGDIR,
    "gpu_lock": LOGDIR + "/run.lock",
    "output_review_policy": contract.OUTPUT_REVIEW_POLICY,
}

_base_fixed = deepcopy(engine.FIXED)
_base_implementation = tuple(engine.IMPLEMENTATION)
_base_registration_template = engine.registration_template
_base_load_registration = engine.load_registration
_base_replay_deltas = engine.replay_deltas
_base_contract = engine.contract
_source_registration = None


def binding(path: str | Path) -> dict[str, str]:
    path = (ROOT / path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def registration_template() -> dict:
    source = json.loads(SOURCE_CONFIG.read_text())
    proposal_entry = binding(HALF_ROOT / "output_proposal.json")
    proposal = json.loads(Path(proposal_entry["path"]).read_text())
    implementation = [binding(path) for path in IMPLEMENTATION]
    seen = {entry["path"] for entry in implementation}
    implementation.extend(entry for entry in source["implementation"] if entry["path"] not in seen)
    return {
        **source,
        **FIXED,
        "case_count": 2,
        "sample_request_budget": 664,
        "cases": proposal["cases"],
        "proposal": proposal_entry,
        "half_checkpoint": binding(HALF_ROOT / "three_eighths_delta.pt"),
        "half_diagnostic": binding(HALF_ROOT / "diagnostic.json"),
        "half_completion": binding(HALF_ROOT / "completion.json"),
        "source_output_config": binding(SOURCE_CONFIG),
        "source_output_result": binding(
            "outputs/w35_accum32_horizon128_monitor_outputs_gpu5_20260911_v2/result.json"
        ),
        "source_output_analysis": binding(
            "outputs/w35_accum32_horizon128_monitor_outputs_gpu5_20260911_v2/analysis.json"
        ),
        "source_output_completion": binding(
            "outputs/w35_accum32_horizon128_monitor_outputs_gpu5_20260911_v2/completion.json"
        ),
        "implementation": implementation,
    }


def load_source_registration(mode: str):
    saved = {
        "fixed": engine.FIXED,
        "implementation": engine.IMPLEMENTATION,
        "template": engine.registration_template,
        "contract": engine.contract,
        "require_exited": engine.require_exited,
        "source_loader": engine.source.load_registration,
        "ensure_gpu": engine.training_runner.ensure_gpu,
    }
    try:
        engine.FIXED = source_gpu5.relocated_fixed(_base_fixed)
        engine.IMPLEMENTATION = source_gpu5.relocated_implementation(_base_implementation)
        engine.registration_template = _base_registration_template
        engine.contract = _base_contract
        engine.require_exited = source_gpu5.prior.require_historical_training_exited
        engine.source.load_registration = source_gpu5.load_historical_public_registration
        engine.training_runner.ensure_gpu = source_gpu5.prior.ensure_gpu5
        return _base_load_registration(SOURCE_CONFIG, SOURCE_CONFIG_SHA, mode)
    finally:
        engine.FIXED = saved["fixed"]
        engine.IMPLEMENTATION = saved["implementation"]
        engine.registration_template = saved["template"]
        engine.contract = saved["contract"]
        engine.require_exited = saved["require_exited"]
        engine.source.load_registration = saved["source_loader"]
        engine.training_runner.ensure_gpu = saved["ensure_gpu"]


def load_registration(path: Path, digest: str, mode: str):
    global _source_registration
    if mode not in ("cpu", "gpu"):
        raise ValueError("Unknown mode")
    expected_visibility = "" if mode == "cpu" else FIXED["gpu_uuid"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected_visibility:
        raise PermissionError("Wrong CPU/GPU visibility")
    config = json.loads(checked({"path": str(path), "sha256": digest}).read_text())
    expected = registration_template()
    if config != expected:
        raise ValueError("Unknown or changed 3/8-delta output registration")
    _source_registration = load_source_registration(mode)
    for key in (
        "half_checkpoint",
        "half_diagnostic",
        "half_completion",
        "source_output_result",
        "source_output_analysis",
        "source_output_completion",
    ):
        checked(config[key])
    half = json.loads(checked(config["half_completion"]).read_text())
    proposal = json.loads(checked(config["proposal"]).read_text())
    if (
        half.get("status") != "ACCUM32_HORIZON128_THREE_EIGHTHS_DELTA_MATERIALIZED"
        or half.get("delta_scale") != 0.375
        or half.get("artifacts", {}).get("checkpoint") != config["half_checkpoint"]
        or half.get("artifacts", {}).get("proposal") != config["proposal"]
    ):
        raise ValueError("3/8-delta publication binding differs")
    aliases = contract.validate_cases(
        proposal, _source_registration.audit, _source_registration.training
    )
    return engine.Registration(
        path.resolve(),
        digest,
        config,
        _source_registration.train,
        _source_registration.training,
        _source_registration.audit,
        proposal,
        _source_registration.manifest,
        _source_registration.bound,
        aliases,
    )


def replay_three_eighths_delta(reg, parent, torch_module, w29):
    if _source_registration is None:
        raise RuntimeError("Source registration was not loaded")
    saved_contract = engine.contract
    try:
        engine.contract = _base_contract
        source_states, step0, audits = _base_replay_deltas(
            _source_registration, parent, torch_module, w29
        )
    finally:
        engine.contract = saved_contract
    full = source_states[contract.SOURCE_CASE]
    payload = torch_module.load(
        checked(reg.config["half_checkpoint"]), map_location="cpu", weights_only=False
    )
    state = payload.get("model_state", {})
    if (
        payload.get("delta_scale") != 0.375
        or payload.get("arm") != contract.ARM
        or payload.get("source_optimizer_updates") != 4
        or payload.get("source_sample_exposures") != 128
        or state.keys() != step0.keys()
        or terminal_identity(state) != reg.cases[1]["weight_identity"]
    ):
        raise ValueError("3/8-delta checkpoint identity differs")
    for name in state:
        expected = torch_module.lerp(step0[name], full[name], 0.375)
        if not torch_module.equal(state[name], expected):
            raise ValueError(f"3/8-delta tensor does not replay: {name}")
    audits = deepcopy(audits)
    audits["three_eighths_delta"] = {
        "tensor_count": len(state),
        "state_sha256": terminal_identity(state),
        "delta_scale": 0.375,
        "exact_interpolation_replay": True,
    }
    return {contract.CASE: state}, step0, audits


def terminal_identity(state) -> str:
    return engine.terminal.state_digest(state)


def activate() -> None:
    engine.FIXED = FIXED
    engine.IMPLEMENTATION = tuple(entry for entry in IMPLEMENTATION)
    engine.registration_template = registration_template
    engine.load_registration = load_registration
    engine.replay_deltas = replay_three_eighths_delta
    engine.contract = contract
    engine.require_exited = source_gpu5.prior.require_historical_training_exited
    engine.training_runner.ensure_gpu = source_gpu5.prior.ensure_gpu5


def main(argv=None) -> None:
    activate()
    engine.main(argv)


if __name__ == "__main__":
    main()
