"""Batch-4 generation retry for the preregistered AgriMoE Development router."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import weakref
from dataclasses import replace
from pathlib import Path
from typing import Any

from scripts import evaluate_w35_answer_mode_residual_selector_development_v1 as serial
from scripts.evaluate_w35_label_blind_development import append_row, checked, sha256, write_json
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge
from scripts.w35_runtime_integrity import release_legacy_model_reference

EXPECTED_STATUS = "AGRIMOE_ANSWER_MODE_RESIDUAL_DEVELOPMENT_BATCH4_REGISTERED"
SOURCE_DEVELOPMENT_SHA = "b6a734a3ad76c57738ed61f735294e255b255b40cadf2c8006f9cd3384584520"
CPU_STATUS = "AGRIMOE_ANSWER_MODE_RESIDUAL_DEVELOPMENT_BATCH4_CPU_PREFLIGHT_PASS"
RESULT_STATUS = "AGRIMOE_ANSWER_MODE_RESIDUAL_DEVELOPMENT_BATCH4_COMPLETED"
GENERATION_BATCH_SIZE = 4
STRUCTURED_BATCH_SIZE = 1
REPLAY_COUNT = 32


def validate_amendment(config: dict[str, Any]) -> None:
    fixed = {
        "schema_version": 1,
        "status": EXPECTED_STATUS,
        "scope": "Development engineering retry; same model/router/gates, batch-4 generation only",
        "external_model_name": "AgriMoE",
        "generation_batch_size": GENERATION_BATCH_SIZE,
        "structured_batch_size": STRUCTURED_BATCH_SIZE,
        "replay_count": REPLAY_COUNT,
        "replay_policy": "all_32_raw_rows_byte_semantically_exact_before_full_inference",
        "scientific_change": False,
        "parameter_updates": 0,
        "test_forwards": 0,
        "formal_test_authorized": False,
        "automatic_promotion": False,
        "gpu_uuid": serial.source_runner.FIXED["gpu_uuid"],
    }
    for key, value in fixed.items():
        if config.get(key) != value:
            raise ValueError(f"Batch-4 amendment differs: {key}")
    if config.get("source_development_config", {}).get("sha256") != SOURCE_DEVELOPMENT_SHA:
        raise ValueError("Wrong serial Development registration")
    process = config.get("source_process", {})
    if (
        set(process) != {"pid", "start_ticks", "action"}
        or not isinstance(process["pid"], int)
        or not isinstance(process["start_ticks"], int)
        or process["action"] != "must_exit_before_batch4_gpu"
    ):
        raise ValueError("Serial process identity must be fixed")


def process_is_same(identity: dict[str, Any]) -> bool:
    path = Path(f"/proc/{identity['pid']}/stat")
    try:
        fields = path.read_text().split()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False
    return len(fields) > 21 and int(fields[21]) == identity["start_ticks"]


def read_amendment(path: Path, digest: str, mode: str) -> dict[str, Any]:
    expected_visibility = "" if mode == "cpu" else serial.source_runner.FIXED["gpu_uuid"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected_visibility:
        raise PermissionError("Wrong CPU/GPU visibility for batch-4 retry")
    if sha256(path) != digest:
        raise ValueError("Batch-4 registration SHA-256 mismatch")
    config = json.loads(path.read_text())
    validate_amendment(config)
    for entry in config["implementation"]:
        checked(entry)
    checked(config["source_development_config"])
    checked(config["source_cpu_audit"])
    checked(config["serial_replay_raw"])
    if mode == "gpu" and process_is_same(config["source_process"]):
        raise RuntimeError("Serial Development process is still active; never run both engines")
    return config


def project_config(amendment: dict[str, Any], digest: str, mode: str) -> dict[str, Any]:
    source_path = checked(amendment["source_development_config"])
    source = serial.read_config(source_path, SOURCE_DEVELOPMENT_SHA, mode)
    projected = copy.deepcopy(source)
    projected.update(
        output=amendment["output"],
        gpu_lock=amendment["gpu_lock"],
        config_sha256=digest,
    )
    return projected


def blind_generation_batch(samples: list[Any], collator: Any):
    """Collate public generation samples while stripping every annotation concept."""

    from agrimoe.data import AgriculturalSemantics, VisionLanguageBatch

    if not samples or any(sample.answer_mode != "generation" for sample in samples):
        raise ValueError("Batch engine accepts only nonempty generation chunks")
    stages = []
    for sample in samples:
        stage = sample.stage2
        semantics = AgriculturalSemantics(
            task_id=stage.semantics.task_id,
            task_description=stage.semantics.task_description,
        )
        stages.append(replace(stage, semantics=semantics))
    batch = VisionLanguageBatch(
        stage2=collator(stages),
        questions=tuple(sample.question for sample in samples),
        answers=tuple("" for _ in samples),
        answer_modes=tuple(sample.answer_mode for sample in samples),
        options=tuple(tuple(sample.options) for sample in samples),
        valid_letters=tuple(tuple(sample.valid_letters) for sample in samples),
    )
    if (
        any(batch.answers)
        or bool(batch.stage2.concept_mask.any())
        or bool(batch.stage2.concept_targets.any())
    ):
        raise ValueError("Reference or annotation concept crossed batch inference")
    return batch


def fixed_chunks(length: int, batch_size: int = GENERATION_BATCH_SIZE) -> list[range]:
    if length <= 0 or batch_size <= 0:
        raise ValueError("Positive route length and batch size required")
    return [range(start, min(start + batch_size, length)) for start in range(0, length, batch_size)]


def predict_generation_chunk(
    model: Any,
    positions: list[int],
    prepared: dict[str, Any],
    device: Any,
    torch: Any,
    registration: Any,
) -> list[dict[str, Any]]:
    plans = [prepared["plans"][index] for index in positions]
    if any(
        plan["answer_mode"] != "generation"
        or plan["candidates"]["aligned_native"]
        or plan["max_new_tokens"] != 96
        for plan in plans
    ):
        raise ValueError("Batch generation plan differs from the serial contract")
    batch = blind_generation_batch(
        [prepared["public_samples"][index] for index in positions], prepared["collator"]
    )
    serial.source_runner.training_runner.ensure_gpu(registration.config, starting=False)
    with torch.inference_mode():
        predictions = model.generate(batch.to(device), max_new_tokens=96)
    if len(predictions) != len(positions) or any(
        not isinstance(value, str) for value in predictions
    ):
        raise RuntimeError("Batch generation output count/type differs")
    rows = []
    for plan, prediction in zip(plans, predictions):
        row = {
            **serial.raw_identity(plan),
            "prediction": prediction,
            "candidates": [],
            "candidate_scores": None,
            "decoder_variant": "aligned_native",
        }
        serial.validate_raw_row(row, plan, serial.source_runner.source)
        rows.append(row)
    return rows


def replay_batch4(
    model: Any,
    prepared: dict[str, Any],
    registered_rows: list[dict[str, Any]],
    device: Any,
    torch: Any,
    registration: Any,
) -> list[dict[str, Any]]:
    parent_positions = prepared["positions"]["parent"][:REPLAY_COUNT]
    rows = []
    for chunk in fixed_chunks(REPLAY_COUNT):
        positions = [parent_positions[index] for index in chunk]
        rows.extend(
            predict_generation_chunk(model, positions, prepared, device, torch, registration)
        )
    if rows != registered_rows:
        mismatches = [
            index
            for index, (observed, expected) in enumerate(zip(rows, registered_rows))
            if observed != expected
        ]
        raise RuntimeError(
            "Batch-4 replay differs from serial outputs at rows " + repr(mismatches[:8])
        )
    return rows


def _append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        append_row(path, row)


def continue_parent_batches(
    model: Any,
    prepared: dict[str, Any],
    path: Path,
    device: Any,
    torch: Any,
    registration: Any,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    positions = prepared["positions"]["parent"]
    rows = serial.load_route_progress(
        path, positions, prepared["plans"], serial.source_runner.source
    )
    if len(rows) < REPLAY_COUNT:
        raise ValueError("Exact replay prefix must be materialized before continuation")
    chunks = fixed_chunks(len(positions))
    for chunk in chunks:
        start, stop = chunk.start, chunk.stop
        if len(rows) >= stop:
            continue
        indices = [positions[index] for index in chunk]
        generated = predict_generation_chunk(
            model, indices, prepared, device, torch, registration
        )
        overlap = max(0, len(rows) - start)
        if rows[start : start + overlap] != generated[:overlap]:
            raise RuntimeError("Partial batch replay differs after resume")
        _append_rows(path, generated[overlap:])
        rows.extend(generated[overlap:])
        if len(rows) // 25 != (start + overlap) // 25 or len(rows) == len(positions):
            serial._status(
                ROOT / config["output"],
                config["config_sha256"],
                "BATCH4_LABEL_BLIND_DEVELOPMENT_INFERENCE",
                route="parent",
                completed=len(rows),
                target=len(positions),
                generation_batch_size=GENERATION_BATCH_SIZE,
            )
    return rows


def run_residual_serial(
    model: Any,
    prepared: dict[str, Any],
    path: Path,
    device: Any,
    torch: Any,
    registration: Any,
    config: dict[str, Any],
    visual: Any,
) -> list[dict[str, Any]]:
    positions = prepared["positions"]["residual"]
    rows = serial.load_route_progress(
        path, positions, prepared["plans"], serial.source_runner.source
    )
    checked_visual = serial.source_runner.ResourceCheckedVisual(visual, registration.config)
    for local in range(len(rows), len(positions)):
        index = positions[local]
        plan = prepared["plans"][index]
        batch = serial.blind_monitor_batch(
            prepared["public_samples"][index], prepared["collator"]
        )
        if any(batch.answers) or bool(batch.stage2.concept_mask.any()):
            raise RuntimeError("Reference/concepts crossed residual inference")
        with torch.inference_mode():
            prediction, _ = checked_visual.predict_aligned_native(
                model,
                batch.to(device),
                plan,
                score_context=lambda: torch.autocast("cuda", dtype=torch.bfloat16),
            )
        row = {**serial.raw_identity(plan), **prediction}
        serial.validate_raw_row(row, plan, serial.source_runner.source)
        append_row(path, row)
        rows.append(row)
        if len(rows) % 25 == 0 or len(rows) == len(positions):
            serial._status(
                ROOT / config["output"],
                config["config_sha256"],
                "SERIAL_STRUCTURED_DEVELOPMENT_INFERENCE",
                route="residual",
                completed=len(rows),
                target=len(positions),
                structured_batch_size=STRUCTURED_BATCH_SIZE,
            )
    return rows


def finalize(
    config: dict[str, Any],
    prepared: dict[str, Any],
    route_rows: dict[str, list[dict[str, Any]]],
    common: Any,
    cpu_sha256: str,
) -> None:
    output = ROOT / config["output"]
    raw = serial.compose_routes(
        route_rows["parent"],
        route_rows["residual"],
        prepared["plans"],
        serial.source_runner.source,
    )
    barrier = serial.create_output_barrier(
        output,
        raw,
        prepared["plans"],
        serial.source_runner.source,
        config["config_sha256"],
    )
    references = [sample.answer for sample in prepared["development_samples"]]
    scored = [{**row, "reference": reference} for row, reference in zip(raw, references)]
    scored_path = output / "selector_scored.jsonl"
    if scored_path.exists():
        saved = [json.loads(line) for line in scored_path.read_text().splitlines() if line]
        if saved != scored:
            raise ValueError("Batch-4 scored outputs differ on resume")
    else:
        _append_rows(scored_path, scored)
    metrics = common.grouped_metrics(scored)
    w28 = json.loads(checked(config["w28_control"]).read_text())
    frozen = json.loads(checked(config["frozen_selector_control"]).read_text())
    if (
        w28.get("status") != "W28_CROSS_FITTED_PRIOR_CALIBRATION_COMPLETED"
        or frozen.get("status") != "W36_W35_LOSS_SELECTOR_DEVELOPMENT_COMPLETED"
        or frozen.get("development_gate_passed") is not True
    ):
        raise ValueError("Frozen Development controls are incomplete")
    w28_primary = w28["metrics"]["cross_fitted_group_prior_v28"]["primary"]
    frozen_primary = frozen["metrics"]["w36_w35_loss_selector"]["primary"]
    checks = serial.development_gate_checks(
        metrics["primary"], w28_primary, sample_count=len(scored)
    )
    gate_passed = all(checks.values())
    selection = serial.final_selection_checks(metrics["primary"], frozen_primary, gate_passed)
    selected = all(selection.values())
    result = {
        "schema_version": 1,
        "status": RESULT_STATUS,
        "external_model_name": "AgriMoE",
        "scope": "Complete Development only; no Test or parameter updates",
        "sample_count": serial.SAMPLE_COUNT,
        "engine": {
            "generation_batch_size": GENERATION_BATCH_SIZE,
            "structured_batch_size": STRUCTURED_BATCH_SIZE,
            "serial_replay_count": REPLAY_COUNT,
            "serial_replay_exact": True,
            "generation_engine_calls": math.ceil(
                len(prepared["positions"]["parent"]) / GENERATION_BATCH_SIZE
            ),
        },
        "routing": {
            "input": "predeclared_answer_mode_from_public_prompt_contract",
            "generation_delta_scale": 0.0,
            "non_generation_delta_scale": 1.0,
            "route_counts": prepared["development_cpu"]["route_counts"],
            "reference_used_for_routing": False,
        },
        "metrics": metrics,
        "gate_checks": checks,
        "development_gate_passed": gate_passed,
        "frozen_selector_primary": frozen_primary,
        "final_selection_checks": selection,
        "selected_for_finalization": selected,
        "retained_candidate": (
            "answer_mode_residual_router" if selected else "frozen_w36_w35_loss_selector"
        ),
        "public_output_barrier": barrier,
        "parameter_updates": 0,
        "test_forwards": 0,
        "formal_test_authorized": False,
        "automatic_promotion": False,
    }
    write_json(output / "result.json", result)
    artifacts = {
        str(path.relative_to(output)): sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name not in {"state.json", "completion.json"}
    }
    write_json(
        output / "completion.json",
        {
            "status": RESULT_STATUS,
            "config_sha256": config["config_sha256"],
            "cpu_audit_sha256": cpu_sha256,
            "result_sha256": sha256(output / "result.json"),
            "artifacts_sha256": artifacts,
            "sample_count": serial.SAMPLE_COUNT,
            "parameter_updates": 0,
            "test_forwards": 0,
            "formal_test_authorized": False,
        },
    )
    serial._status(
        output,
        config["config_sha256"],
        "COMPLETED_REQUIRES_REVIEW",
        development_gate_passed=gate_passed,
        selected_for_finalization=selected,
    )


def run_gpu(
    amendment: dict[str, Any],
    config: dict[str, Any],
    registration: Any,
    prepared: dict[str, Any],
    cpu_sha256: str,
    *,
    resume: bool,
    torch: Any,
    np: Any,
    w29: Any,
    w35: Any,
    visual: Any,
    common: Any,
) -> None:
    output = ROOT / config["output"]
    if (
        sha256(output / "cpu_audit.json") != cpu_sha256
        or json.loads((output / "cpu_audit.json").read_text())
        != prepared["development_cpu"]
    ):
        raise ValueError("Batch-4 CPU audit did not replay")
    identity = {
        **serial._identity(config, cpu_sha256),
        "batch4_amendment": amendment["registration"],
        "serial_replay_raw": amendment["serial_replay_raw"],
    }
    run = output / "gpu"
    if resume:
        if not run.is_dir() or json.loads((output / "identity.json").read_text()) != identity:
            raise ValueError("Batch-4 resume identity mismatch")
        if (output / "completion.json").exists():
            raise FileExistsError("Completed batch-4 evaluation cannot resume")
    else:
        if run.exists() or (output / "identity.json").exists():
            raise FileExistsError("Fresh batch-4 GPU output required")
        run.mkdir()
        write_json(output / "identity.json", identity)
    serial.source_runner.training_runner.ensure_gpu(registration.config, starting=True)
    model = None
    try:
        torch.cuda.set_per_process_memory_fraction(
            registration.config["cuda_memory_fraction"], device=0
        )
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        context = prepared["context"]
        device = torch.device("cuda:0")
        serial._status(output, config["config_sha256"], "LOADING_FROZEN_AGRIMOE_BATCH4")
        model, model_audit = w35.build_frozen_w35(
            context["training_protocol"],
            context["training_audit"],
            prepared["parent"],
            context["original"]["artifacts"]["w35_training_protocol"]["sha256"],
            device,
        )
        parent_state = torch.load(
            checked(prepared["parent"]), map_location="cpu", weights_only=True
        )["model_state"]
        serial.source_runner.initialize_fp32_roles(
            model,
            prepared["step0"],
            torch,
            lambda name: w29.parameter_role(name, top_decoder_layers=set()),
        )
        serial.source_runner.source.assert_loaded_state(model, parent_state, torch)
        del parent_state
        persistent = serial.source_runner.training_runner.persistent_buffer_snapshot(model)
        write_json(run / "model_audit.json", model_audit)
        candidate_name = next(name for name in prepared["states"])

        parent_path = run / "parent_generation_raw.jsonl"
        parent_guard = serial.source_runner.switch_state(model, prepared["step0"], torch)
        if not (run / "batch4_replay.json").exists():
            if parent_path.exists():
                raise ValueError("Parent progress exists before batch-4 replay publication")
            registered = serial.load_route_progress(
                checked(amendment["serial_replay_raw"]),
                prepared["positions"]["parent"][:REPLAY_COUNT],
                prepared["plans"],
                serial.source_runner.source,
            )
            if len(registered) != REPLAY_COUNT:
                raise ValueError("Complete 32-row serial replay input required")
            replayed = replay_batch4(
                model, prepared, registered, device, torch, registration
            )
            replay_path = run / "batch4_replay_raw.jsonl"
            _append_rows(replay_path, replayed)
            replay_audit = {
                "status": "BATCH4_REPLAY_EXACT_PASS",
                "sample_count": REPLAY_COUNT,
                "generation_batch_size": GENERATION_BATCH_SIZE,
                "registered_serial_sha256": amendment["serial_replay_raw"]["sha256"],
                "replayed_sha256": sha256(replay_path),
                "all_rows_exact": True,
                "reference_used": False,
                "parameter_updates": 0,
                "test_forwards": 0,
            }
            write_json(run / "batch4_replay.json", replay_audit)
            _append_rows(parent_path, replayed)
        else:
            replay_audit = json.loads((run / "batch4_replay.json").read_text())
            if (
                replay_audit.get("status") != "BATCH4_REPLAY_EXACT_PASS"
                or replay_audit.get("all_rows_exact") is not True
                or replay_audit.get("registered_serial_sha256")
                != amendment["serial_replay_raw"]["sha256"]
            ):
                raise ValueError("Saved batch-4 replay audit differs")
        route_rows = {
            "parent": continue_parent_batches(
                model,
                prepared,
                parent_path,
                device,
                torch,
                registration,
                config,
            )
        }
        serial.source_runner.role.assert_value_guard(model, parent_guard, torch)
        serial.source_runner.training_runner.assert_persistent_buffers_unchanged(
            model, persistent, torch
        )

        residual_guard = serial.source_runner.switch_state(
            model, prepared["states"][candidate_name], torch
        )
        route_rows["residual"] = run_residual_serial(
            model,
            prepared,
            run / "residual_non_generation_raw.jsonl",
            device,
            torch,
            registration,
            config,
            visual,
        )
        serial.source_runner.role.assert_value_guard(model, residual_guard, torch)
        serial.source_runner.training_runner.assert_persistent_buffers_unchanged(
            model, persistent, torch
        )

        model_ref = weakref.ref(model)
        release_legacy_model_reference(model)
        del model
        model = None
        gc.collect()
        torch.cuda.empty_cache()
        if model_ref() is not None:
            raise RuntimeError("Batch-4 AgriMoE model retained after inference")
        finalize(config, prepared, route_rows, common, cpu_sha256)
    except BaseException as error:
        serial._status(
            output,
            config["config_sha256"],
            "FAILED_RESTARTABLE",
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        if model is not None:
            release_legacy_model_reference(model)
            del model
            gc.collect()
            torch.cuda.empty_cache()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--cpu-audit-sha256")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if bool(args.cpu_audit_sha256) != (args.mode == "gpu"):
        parser.error("Only GPU mode requires --cpu-audit-sha256")
    if args.resume and args.mode != "gpu":
        parser.error("Only GPU mode can resume")
    amendment = read_amendment(args.config.resolve(), args.sha256, args.mode)
    amendment["registration"] = {"path": str(args.config.resolve()), "sha256": args.sha256}
    config = project_config(amendment, args.sha256, args.mode)
    registration = serial.source_runner.load_registration(
        checked(config["source_output_config"]), serial.SOURCE_CONFIG_SHA, args.mode
    )
    install_registered_bridge(checked(registration.config["runtime_snapshot"]))

    import numpy as np
    import torch

    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import train_uft_r2s_w29_unified_batch1 as w29
    from scripts import w35_visual_dependence as visual

    source_prepared = serial.source_runner.prepare(registration, torch, w29)
    prepared = serial.prepare_development(config, registration, source_prepared, torch)
    replay = serial.load_route_progress(
        checked(amendment["serial_replay_raw"]),
        prepared["positions"]["parent"][:REPLAY_COUNT],
        prepared["plans"],
        serial.source_runner.source,
    )
    if len(replay) != REPLAY_COUNT:
        raise ValueError("Registered serial replay prefix is incomplete")
    prepared["development_cpu"] = {
        **prepared["development_cpu"],
        "status": CPU_STATUS,
        "batch4_engine": {
            "generation_batch_size": GENERATION_BATCH_SIZE,
            "structured_batch_size": STRUCTURED_BATCH_SIZE,
            "replay_count": REPLAY_COUNT,
            "replay_raw": amendment["serial_replay_raw"],
            "generation_batch_call_budget": math.ceil(
                len(prepared["positions"]["parent"]) / GENERATION_BATCH_SIZE
            ),
            "serial_process_must_exit_before_gpu": amendment["source_process"],
        },
    }
    output = ROOT / config["output"]
    with serial.run_lock(config):
        if args.mode == "cpu":
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / "cpu_audit.json", prepared["development_cpu"])
            print(
                json.dumps(
                    {
                        "status": CPU_STATUS,
                        "config_sha256": args.sha256,
                        "cpu_audit_sha256": sha256(output / "cpu_audit.json"),
                        "sample_count": serial.SAMPLE_COUNT,
                        "model_forwards": 0,
                        "parameter_updates": 0,
                        "test_forwards": 0,
                    },
                    indent=2,
                ),
                flush=True,
            )
        else:
            run_gpu(
                amendment,
                config,
                registration,
                prepared,
                args.cpu_audit_sha256,
                resume=args.resume,
                torch=torch,
                np=np,
                w29=w29,
                w35=w35,
                visual=visual,
                common=common,
            )


if __name__ == "__main__":
    main()
