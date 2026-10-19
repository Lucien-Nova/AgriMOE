"""Evaluate the preregistered AgriMoE answer-mode residual router on Development."""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import random
import weakref
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from scripts.evaluate_w35_label_blind_development import append_row, checked, sha256, write_json
from scripts.w35_complete_monitor_audit import blind_monitor_batch, public_monitor_plan
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge
from scripts.w35_runtime_integrity import release_legacy_model_reference

source_runner = import_module(
    "scripts.evaluate_w35_accum32_horizon128_"
    "generation4_choice1_consistency_gpu5_outputs_v1"
)

EXPECTED_STATUS = "AGRIMOE_ANSWER_MODE_RESIDUAL_DEVELOPMENT_PREREGISTERED"
RESULT_STATUS = "AGRIMOE_ANSWER_MODE_RESIDUAL_DEVELOPMENT_COMPLETED"
SOURCE_CONFIG_SHA = "51a663bbd6f5234aa2a12043c0a1eb8a7d7e0be97ee1a4c0f4b5a484096e178a"
SELECTOR_STATUS = "W35_ANSWER_MODE_RESIDUAL_SELECTOR_MONITOR_COMPLETED"
SAMPLE_COUNT = 4867
GATES = {
    "minimum_macro_dataset_task": 0.42,
    "minimum_generation_token_f1": 0.4174573135829538,
    "minimum_short_task_correct": 0.3894736842105263,
    "maximum_any_answer_mode_drop_vs_w28": 0.02,
    "maximum_any_dataset_drop_vs_w28": 0.03,
}
FINAL_SELECTION = {
    "baseline": "frozen_w36_w35_loss_selector",
    "macro_dataset_task": "strictly_greater",
    "generation_token_f1": "not_lower",
    "short_task_correct": "not_lower",
    "candidate_must_pass_absolute_development_gate": True,
    "automatic_test_authorization": False,
}
PREDICTION_FIELDS = {"prediction", "candidates", "candidate_scores", "decoder_variant"}
ANSWER_MODES = {"generation", "short", "choice", "numeric", "numeric_range"}


def route_source(answer_mode: str) -> str:
    if answer_mode not in ANSWER_MODES:
        raise ValueError(f"Unsupported answer mode: {answer_mode}")
    return "parent" if answer_mode == "generation" else "residual"


def validate_config(config: dict[str, Any]) -> None:
    fixed = {
        "schema_version": 1,
        "status": EXPECTED_STATUS,
        "scope": "Complete 4,867-row Development; no Test or parameter updates",
        "external_model_name": "AgriMoE",
        "sample_count": SAMPLE_COUNT,
        "batch_size": 1,
        "routing_input": "predeclared_answer_mode_from_public_prompt_contract",
        "generation_delta_scale": 0.0,
        "non_generation_delta_scale": 1.0,
        "decoder_variant": "aligned_native",
        "reference_passed_to_model": False,
        "input_concepts": "unavailable",
        "parameter_updates": 0,
        "test_forwards": 0,
        "formal_test_authorized": False,
        "automatic_promotion": False,
        "gpu_uuid": source_runner.FIXED["gpu_uuid"],
        "development_high_level_request_budget": SAMPLE_COUNT,
        "gates": GATES,
        "final_selection_policy": FINAL_SELECTION,
    }
    for key, value in fixed.items():
        if config.get(key) != value:
            raise ValueError(f"Development registration differs: {key}")
    if config.get("source_output_config", {}).get("sha256") != SOURCE_CONFIG_SHA:
        raise ValueError("Wrong audited source output registration")
    if not isinstance(config.get("seed"), int) or isinstance(config["seed"], bool):
        raise ValueError("A fixed integer seed is required")


def read_config(path: Path, digest: str, mode: str) -> dict[str, Any]:
    expected_visibility = "" if mode == "cpu" else source_runner.FIXED["gpu_uuid"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected_visibility:
        raise PermissionError("Wrong CPU/GPU visibility for Development")
    if sha256(path) != digest:
        raise ValueError("Development registration SHA-256 mismatch")
    config = json.loads(path.read_text())
    validate_config(config)
    for entry in config["implementation"]:
        checked(entry)
    selector_config = json.loads(checked(config["selector_config"]).read_text())
    selector_analysis = json.loads(checked(config["selector_analysis"]).read_text())
    selector_completion = json.loads(checked(config["selector_completion"]).read_text())
    if (
        selector_config.get("status")
        != "W35_ANSWER_MODE_RESIDUAL_SELECTOR_MONITOR_REGISTERED"
        or selector_analysis.get("status") != SELECTOR_STATUS
        or selector_completion.get("status") != SELECTOR_STATUS
        or selector_completion.get("artifacts_sha256", {}).get("analysis.json")
        != config["selector_analysis"]["sha256"]
        or selector_analysis.get("eligible_for_separate_development_registration") is not True
        or selector_analysis.get("screen", {}).get("output_screen_pass") is not True
    ):
        raise ValueError("Complete passing Train-monitor selector is required")
    for key in ("model_forwards", "parameter_updates", "development_forwards", "test_forwards"):
        if selector_analysis.get(key) != 0:
            raise ValueError("Selector materialization crossed its registered boundary")
    source_completion = json.loads(checked(config["source_output_completion"]).read_text())
    source_config = json.loads(checked(config["source_output_config"]).read_text())
    if (
        source_completion.get("status") != "COMPLETED"
        or source_completion.get("config_sha256") != SOURCE_CONFIG_SHA
    ):
        raise ValueError("Source model output audit is incomplete")
    parent = checked(config["parent_checkpoint"])
    residual = checked(config["residual_delta"])
    cases = source_config.get("cases", [])
    if (
        len(cases) != 2
        or cases[0].get("checkpoint")
        != {"path": str(parent), "sha256": config["parent_checkpoint"]["sha256"]}
        or cases[1].get("checkpoint")
        != {"path": str(residual), "sha256": config["residual_delta"]["sha256"]}
        or selector_analysis.get("selector", {}).get("base_checkpoint")
        != config["parent_checkpoint"]
        or selector_analysis.get("selector", {}).get("residual_adapter")
        != config["residual_delta"]
    ):
        raise ValueError("Development model package differs from the audited selector")
    # Development controls are only SHA-checked here. Their metrics are read after
    # the complete raw-output barrier, never by the router or model.
    checked(config["w28_control"])
    checked(config["frozen_selector_control"])
    return config


def route_positions(plans: list[dict[str, Any]]) -> dict[str, list[int]]:
    positions = {"parent": [], "residual": []}
    for index, plan in enumerate(plans):
        positions[route_source(str(plan["answer_mode"]))].append(index)
    if not positions["parent"] or not positions["residual"]:
        raise ValueError("Both Development routes must be nonempty")
    return positions


def raw_identity(plan: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in plan.items() if key not in {"question", "candidates"}}


def validate_raw_row(row: dict[str, Any], plan: dict[str, Any], source: Any) -> None:
    identity = raw_identity(plan)
    if (
        set(row) != set(identity) | PREDICTION_FIELDS
        or any(row.get(key) != value for key, value in identity.items())
        or "reference" in row
        or "answer" in row
    ):
        raise ValueError("Reference-free Development output schema or identity differs")
    source.validate_prediction(row, plan)


def load_route_progress(
    path: Path,
    positions: list[int],
    plans: list[dict[str, Any]],
    source: Any,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if len(rows) > len(positions):
        raise ValueError("Development progress contains too many rows")
    for row, index in zip(rows, positions):
        validate_raw_row(row, plans[index], source)
    return rows


def compose_routes(
    parent: list[dict[str, Any]],
    residual: list[dict[str, Any]],
    plans: list[dict[str, Any]],
    source: Any,
) -> list[dict[str, Any]]:
    positions = route_positions(plans)
    if len(parent) != len(positions["parent"]) or len(residual) != len(positions["residual"]):
        raise ValueError("Both complete Development route outputs are required")
    indexed = {
        **{position: row for position, row in zip(positions["parent"], parent)},
        **{position: row for position, row in zip(positions["residual"], residual)},
    }
    if set(indexed) != set(range(len(plans))):
        raise ValueError("Development router lost or duplicated a sample")
    rows = [indexed[index] for index in range(len(plans))]
    for row, plan in zip(rows, plans):
        validate_raw_row(row, plan, source)
    if len(rows) != SAMPLE_COUNT or len({row["sample_id"] for row in rows}) != SAMPLE_COUNT:
        raise ValueError("Complete unique 4,867-row Development output required")
    return rows


def development_gate_checks(
    primary: dict[str, Any],
    w28_primary: dict[str, Any],
    *,
    sample_count: int,
) -> dict[str, bool]:
    modes = primary.get("answer_mode", {})
    datasets = primary.get("dataset", {})
    control_modes = w28_primary.get("answer_mode", {})
    control_datasets = w28_primary.get("dataset", {})
    return {
        "complete_development_count": sample_count == SAMPLE_COUNT,
        "minimum_macro_dataset_task": primary.get("macro_dataset_task", -1)
        >= GATES["minimum_macro_dataset_task"],
        "minimum_generation_token_f1": modes.get("generation", -1)
        >= GATES["minimum_generation_token_f1"],
        "minimum_short_task_correct": modes.get("short", -1)
        >= GATES["minimum_short_task_correct"],
        "maximum_any_answer_mode_drop_vs_w28": set(modes) == set(control_modes)
        and all(
            modes[name]
            >= control_modes[name] - GATES["maximum_any_answer_mode_drop_vs_w28"]
            for name in control_modes
        ),
        "maximum_any_dataset_drop_vs_w28": set(datasets) == set(control_datasets)
        and all(
            datasets[name]
            >= control_datasets[name] - GATES["maximum_any_dataset_drop_vs_w28"]
            for name in control_datasets
        ),
        "fixed_answer_mode_router": True,
        "reference_free_model_inputs": True,
        "test_and_update_boundary_preserved": True,
    }


def final_selection_checks(
    primary: dict[str, Any], frozen_primary: dict[str, Any], gate_passed: bool
) -> dict[str, bool]:
    return {
        "absolute_development_gate_passed": gate_passed,
        "macro_dataset_task_strictly_better": primary["macro_dataset_task"]
        > frozen_primary["macro_dataset_task"],
        "generation_token_f1_not_lower": primary["answer_mode"]["generation"]
        >= frozen_primary["answer_mode"]["generation"],
        "short_task_correct_not_lower": primary["answer_mode"]["short"]
        >= frozen_primary["answer_mode"]["short"],
    }


def _public_sample(sample: Any, contract: Any) -> Any:
    return SimpleNamespace(
        stage2=sample.stage2,
        question=contract.question,
        answer_mode=contract.answer_mode,
        options=tuple(contract.options),
        valid_letters=tuple(contract.valid_letters),
    )


def prepare_development(config: dict[str, Any], registration: Any, prepared: dict, torch: Any):
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common

    context = prepared["context"]
    training_audit = context["training_audit"]
    w24_protocol = json.loads(
        Path(training_audit["parents"]["w24_protocol"]["path"]).read_text()
    )
    spectral_audit = common.verify_spectral_sources(
        Path(training_audit["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, loader_audit = common.load_development_data(
        w24_protocol, spectral_audit
    )
    contracts, source_audit = common.resolve_contracts(
        samples,
        metadata,
        Path(training_audit["training_inputs"]["resolved_records_index"]["path"]),
    )
    if not len(samples) == len(metadata) == len(contracts) == SAMPLE_COUNT:
        raise ValueError("Complete Development cohort count changed")
    dictionary = {
        key: {
            "canonical": tuple(value["canonical"] for value in values),
            "aligned": tuple(value["train_fit_surface"] for value in values),
        }
        for key, values in registration.bound["source_audit"][
            "train_fit_surface_dictionary"
        ].items()
    }
    public_samples, plans = [], []
    for sample, item, answer_contract in zip(samples, metadata, contracts):
        public = _public_sample(sample, answer_contract)
        public_metadata = {
            **item,
            "task_category": answer_contract.task_category,
            "answer_mode": answer_contract.answer_mode,
        }
        plan = public_monitor_plan(public, public_metadata, dictionary)
        if (
            "reference" in plan
            or "answer" in plan
            or plan["sample_id"] != sample.stage2.sample_id
        ):
            raise ValueError("Development public plan crossed the reference boundary")
        batch = blind_monitor_batch(public, prepared["collator"])
        if (
            batch.answers != ("",)
            or bool(batch.stage2.concept_mask.any())
            or bool(batch.stage2.concept_targets.any())
            or batch.stage2.sample_ids != (plan["sample_id"],)
        ):
            raise ValueError("Development preflight batch is not label blind")
        public_samples.append(public)
        plans.append(plan)
    positions = route_positions(plans)
    mode_counts = dict(sorted(Counter(plan["answer_mode"] for plan in plans).items()))
    dataset_counts = dict(sorted(Counter(plan["dataset"] for plan in plans).items()))
    call_counts = {
        "generation_calls": sum(not plan["candidates"]["aligned_native"] for plan in plans),
        "candidate_score_calls": sum(
            bool(plan["candidates"]["aligned_native"]) for plan in plans
        ),
    }
    cpu = {
        "status": "AGRIMOE_ANSWER_MODE_RESIDUAL_DEVELOPMENT_CPU_PREFLIGHT_PASS",
        "config_sha256": config["config_sha256"],
        "sample_count": SAMPLE_COUNT,
        "route_counts": {name: len(values) for name, values in positions.items()},
        "mode_counts": mode_counts,
        "dataset_counts": dataset_counts,
        "dataset_task_count": len(
            {(plan["dataset"], plan["task_category"]) for plan in plans}
        ),
        "high_level_call_budget": call_counts,
        "public_plan_sha256": source_runner.source.json_digest(plans),
        "loader": loader_audit,
        "sources": source_audit,
        "source_model_cpu_audit": prepared["cpu"],
        "reference_passed_to_model": False,
        "concept_targets_zero": True,
        "concept_mask_zero": True,
        "model_forwards": 0,
        "parameter_updates": 0,
        "test_forwards": 0,
        "cuda_initialized": bool(torch.cuda.is_initialized()),
    }
    if cpu["dataset_task_count"] != 24 or cpu["cuda_initialized"]:
        raise ValueError("Development coverage or CPU/CUDA boundary changed")
    return {
        **prepared,
        "development_samples": samples,
        "public_samples": public_samples,
        "plans": plans,
        "positions": positions,
        "development_cpu": cpu,
    }


def _identity(config: dict[str, Any], cpu_sha256: str) -> dict[str, Any]:
    return {
        "config_sha256": config["config_sha256"],
        "cpu_audit_sha256": cpu_sha256,
        "external_model_name": "AgriMoE",
        "source_output_config": config["source_output_config"],
        "selector_completion": config["selector_completion"],
        "routing": {
            "generation_delta_scale": 0.0,
            "non_generation_delta_scale": 1.0,
            "input": "predeclared_answer_mode_from_public_prompt_contract",
        },
    }


def validate_full_raw(rows: list[dict[str, Any]], plans: list[dict[str, Any]], source: Any):
    if len(rows) != SAMPLE_COUNT or len(plans) != SAMPLE_COUNT:
        raise ValueError("Complete Development raw output is required")
    for row, plan in zip(rows, plans):
        validate_raw_row(row, plan, source)
    if len({row["sample_id"] for row in rows}) != SAMPLE_COUNT:
        raise ValueError("Development raw outputs are not unique")


def create_output_barrier(
    output: Path,
    rows: list[dict[str, Any]],
    plans: list[dict[str, Any]],
    source: Any,
    config_sha256: str,
) -> dict[str, Any]:
    validate_full_raw(rows, plans, source)
    path = output / "selector_raw.jsonl"
    if path.exists():
        saved = [json.loads(line) for line in path.read_text().splitlines() if line]
        if saved != rows:
            raise ValueError("Saved Development raw output differs")
    else:
        for row in rows:
            append_row(path, row)
    barrier = {
        "status": "ALL_4867_OUTPUTS_SAVED_BEFORE_REFERENCE_SCORING",
        "config_sha256": config_sha256,
        "sample_count": SAMPLE_COUNT,
        "selector_raw_sha256": sha256(path),
        "reference_used_for_routing": False,
        "parameter_updates": 0,
        "test_forwards": 0,
    }
    barrier_path = output / "public_output_barrier.json"
    if barrier_path.exists() and json.loads(barrier_path.read_text()) != barrier:
        raise ValueError("Development output barrier differs")
    write_json(barrier_path, barrier)
    return barrier


def _status(output: Path, config_sha256: str, phase: str, **values: Any) -> None:
    payload = {
        "phase": phase,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "config_sha256": config_sha256,
        "parameter_updates": 0,
        "test_forwards": 0,
        **values,
    }
    write_json(output / "state.json", payload)
    print(json.dumps(payload), flush=True)


@contextmanager
def run_lock(config: dict[str, Any]):
    lock = ROOT / config["gpu_lock"]
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run_gpu(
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
    cpu_path = output / "cpu_audit.json"
    if sha256(cpu_path) != cpu_sha256 or json.loads(cpu_path.read_text()) != prepared[
        "development_cpu"
    ]:
        raise ValueError("Development CPU audit did not replay")
    identity = _identity(config, cpu_sha256)
    identity_path = output / "identity.json"
    run = output / "gpu"
    if resume:
        if not run.is_dir() or json.loads(identity_path.read_text()) != identity:
            raise ValueError("Development resume identity mismatch")
        if (output / "completion.json").exists():
            raise FileExistsError("Completed Development evaluation cannot be resumed")
    else:
        if run.exists() or identity_path.exists():
            raise FileExistsError("Fresh Development GPU output required")
        run.mkdir()
        write_json(identity_path, identity)

    source_runner.training_runner.ensure_gpu(registration.config, starting=True)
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
        _status(output, config["config_sha256"], "LOADING_FROZEN_AGRIMOE")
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
        source_runner.initialize_fp32_roles(
            model,
            prepared["step0"],
            torch,
            lambda name: w29.parameter_role(name, top_decoder_layers=set()),
        )
        source_runner.source.assert_loaded_state(model, parent_state, torch)
        del parent_state
        persistent = source_runner.training_runner.persistent_buffer_snapshot(model)
        write_json(run / "model_audit.json", model_audit)
        checked_visual = source_runner.ResourceCheckedVisual(visual, registration.config)
        candidate_name = next(name for name in prepared["states"])
        route_states = {
            "parent": prepared["step0"],
            "residual": prepared["states"][candidate_name],
        }
        route_files = {
            "parent": run / "parent_generation_raw.jsonl",
            "residual": run / "residual_non_generation_raw.jsonl",
        }
        route_rows: dict[str, list[dict[str, Any]]] = {}
        for route in ("parent", "residual"):
            positions = prepared["positions"][route]
            rows = load_route_progress(
                route_files[route], positions, prepared["plans"], source_runner.source
            )
            route_rows[route] = rows
            _status(
                output,
                config["config_sha256"],
                "LABEL_BLIND_DEVELOPMENT_INFERENCE",
                route=route,
                completed=len(rows),
                target=len(positions),
            )
            guard = source_runner.switch_state(model, route_states[route], torch)
            for local in range(len(rows), len(positions)):
                index = positions[local]
                plan = prepared["plans"][index]
                public_sample = prepared["public_samples"][index]
                batch = blind_monitor_batch(public_sample, prepared["collator"])
                if any(batch.answers) or bool(batch.stage2.concept_mask.any()):
                    raise RuntimeError("Reference/concepts crossed Development inference")
                with torch.inference_mode():
                    prediction, _ = checked_visual.predict_aligned_native(
                        model,
                        batch.to(device),
                        plan,
                        score_context=lambda: torch.autocast("cuda", dtype=torch.bfloat16),
                    )
                row = {**raw_identity(plan), **prediction}
                validate_raw_row(row, plan, source_runner.source)
                append_row(route_files[route], row)
                rows.append(row)
                if len(rows) % 25 == 0 or len(rows) == len(positions):
                    _status(
                        output,
                        config["config_sha256"],
                        "LABEL_BLIND_DEVELOPMENT_INFERENCE",
                        route=route,
                        completed=len(rows),
                        target=len(positions),
                    )
            source_runner.role.assert_value_guard(model, guard, torch)
            source_runner.training_runner.assert_persistent_buffers_unchanged(
                model, persistent, torch
            )
            write_json(
                run / f"{route}_value_guard.json",
                {
                    "route": route,
                    "sample_count": len(rows),
                    "parameters_unchanged": True,
                    "persistent_buffers_unchanged": True,
                },
            )

        raw_rows = compose_routes(
            route_rows["parent"],
            route_rows["residual"],
            prepared["plans"],
            source_runner.source,
        )
        barrier = create_output_barrier(
            output,
            raw_rows,
            prepared["plans"],
            source_runner.source,
            config["config_sha256"],
        )
        _status(output, config["config_sha256"], "RAW_OUTPUT_BARRIER_COMPLETED")

        model_ref = weakref.ref(model)
        release_legacy_model_reference(model)
        del model
        model = None
        gc.collect()
        torch.cuda.empty_cache()
        if model_ref() is not None:
            raise RuntimeError("AgriMoE model retained after inference")

        # This is the first point at which references and Development controls
        # are consumed. Routing and all 4,867 predictions are already immutable.
        references = [sample.answer for sample in prepared["development_samples"]]
        scored = [{**row, "reference": reference} for row, reference in zip(raw_rows, references)]
        scored_path = output / "selector_scored.jsonl"
        if scored_path.exists():
            saved = [json.loads(line) for line in scored_path.read_text().splitlines() if line]
            if saved != scored:
                raise ValueError("Development scored outputs differ on resume")
        else:
            for row in scored:
                append_row(scored_path, row)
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
        checks = development_gate_checks(
            metrics["primary"], w28_primary, sample_count=len(scored)
        )
        gate_passed = all(checks.values())
        selection_checks = final_selection_checks(
            metrics["primary"], frozen_primary, gate_passed
        )
        selected_for_finalization = all(selection_checks.values())
        result = {
            "schema_version": 1,
            "status": RESULT_STATUS,
            "external_model_name": "AgriMoE",
            "scope": "Complete Development only; no Test or parameter updates",
            "sample_count": SAMPLE_COUNT,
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
            "final_selection_checks": selection_checks,
            "selected_for_finalization": selected_for_finalization,
            "retained_candidate": (
                "answer_mode_residual_router"
                if selected_for_finalization
                else "frozen_w36_w35_loss_selector"
            ),
            "public_output_barrier": barrier,
            "model_package": {
                "parent_checkpoint": config["parent_checkpoint"],
                "residual_delta": config["residual_delta"],
                "source_output_config": config["source_output_config"],
            },
            "high_level_requests": SAMPLE_COUNT,
            "internal_model_forwards": "not instrumented",
            "parameter_updates": 0,
            "test_forwards": 0,
            "formal_test_authorized": False,
            "automatic_promotion": False,
        }
        write_json(output / "result.json", result)
        artifacts = {
            str(path.relative_to(output)): sha256(path)
            for path in sorted(output.rglob("*"))
            if path.is_file()
            and path.name not in {"state.json", "completion.json"}
        }
        write_json(
            output / "completion.json",
            {
                "status": RESULT_STATUS,
                "config_sha256": config["config_sha256"],
                "cpu_audit_sha256": cpu_sha256,
                "result_sha256": sha256(output / "result.json"),
                "artifacts_sha256": artifacts,
                "sample_count": SAMPLE_COUNT,
                "development_high_level_requests": SAMPLE_COUNT,
                "parameter_updates": 0,
                "test_forwards": 0,
                "formal_test_authorized": False,
            },
        )
        _status(
            output,
            config["config_sha256"],
            "COMPLETED_REQUIRES_REVIEW",
            development_gate_passed=gate_passed,
            selected_for_finalization=selected_for_finalization,
        )
    except BaseException as error:
        _status(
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
    config = read_config(args.config.resolve(), args.sha256, args.mode)
    config["config_sha256"] = args.sha256
    registration = source_runner.load_registration(
        checked(config["source_output_config"]), SOURCE_CONFIG_SHA, args.mode
    )
    install_registered_bridge(checked(registration.config["runtime_snapshot"]))

    import numpy as np
    import torch

    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import train_uft_r2s_w29_unified_batch1 as w29
    from scripts import w35_visual_dependence as visual

    source_prepared = source_runner.prepare(registration, torch, w29)
    prepared = prepare_development(config, registration, source_prepared, torch)
    output = ROOT / config["output"]
    with run_lock(config):
        if args.mode == "cpu":
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / "cpu_audit.json", prepared["development_cpu"])
            print(
                json.dumps(
                    {
                        "status": prepared["development_cpu"]["status"],
                        "config_sha256": args.sha256,
                        "cpu_audit_sha256": sha256(output / "cpu_audit.json"),
                        "sample_count": SAMPLE_COUNT,
                        "model_forwards": 0,
                        "parameter_updates": 0,
                        "test_forwards": 0,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                flush=True,
            )
        else:
            run_gpu(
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
