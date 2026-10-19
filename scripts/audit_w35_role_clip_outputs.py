"""CPU-only terminal replay of the registered 8 x 332 role-clip output report."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

from scripts import audit_w35_role_clip_terminal as evidence
from scripts import evaluate_w35_role_clip_outputs as runner

ROOT = runner.ROOT
CONFIG = ROOT / "configs/formal_comparisons/stage3/w35_role_clip_outputs_gpu2_v1.json"
CONFIG_SHA = "0224fa1b0ea7d9166add137946cab892e2cf350215a4bd1055fa9129cbe675e3"
CPU_SHA = "dc5a6e9e43e52fe50c9bcaf63bcdc548ba9a751e521a6f7852621abea5e3087d"
OUTPUT = ROOT / "outputs/w35_role_clip_output_terminal_audit_20260910_v1"
LAUNCH = ROOT / runner.LOGDIR / "gpu_launch.json"
PID, START = 4147507, "356178215"
IMPLEMENTATION = (Path(__file__).resolve(), ROOT / "tests/test_w35_role_clip_output_terminal.py")
ZERO = {"new_model_forwards": 0, **runner.ZERO}
require = evidence.require
fields = evidence.fields


def registration_template():
    return {
        "status": "ROLE_CLIP_OUTPUT_TERMINAL_AUDIT_REGISTERED",
        "scope": "Train-only",
        "output_config": runner.binding(CONFIG),
        "gpu_launch": runner.binding(LAUNCH),
        "cpu_audit": runner.binding(ROOT / runner.OUTPUT / "cpu_audit.json"),
        "implementation": [runner.binding(p) for p in IMPLEMENTATION],
        "output": str(OUTPUT),
        "automatic_promotion": False,
        "automatic_training": False,
        **ZERO,
    }


def load_registration(path, digest, inputs):
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only audit requires empty visibility"
    )
    config = inputs.bound_json({"path": str(path), "sha256": digest})
    require(config == registration_template(), "Terminal audit registration differs")
    require(config["output_config"]["sha256"] == CONFIG_SHA, "Wrong output configuration")
    require(config["cpu_audit"]["sha256"] == CPU_SHA, "Wrong original CPU preflight")
    for key in ("output_config", "gpu_launch", "cpu_audit"):
        inputs.bind(config[key])
    for entry in config["implementation"]:
        inputs.bind(entry)
    launch = inputs.bound_json(config["gpu_launch"])
    fields(
        launch,
        {
            "pid": PID,
            "start_ticks": START,
            "config_sha256": CONFIG_SHA,
            "cpu_audit_sha256": CPU_SHA,
        },
        "Output process identity",
    )
    return config


def wait_for_terminal(wait):
    while evidence.process_running(PID, START):
        if not wait:
            raise RuntimeError("Output process still running; terminal reads forbidden")
        print(
            json.dumps(
                {"status": "WAITING_ON_BOUND_OUTPUT_PROCESS", "pid": PID, "start_ticks": START}
            ),
            flush=True,
        )
        time.sleep(60)


def terminal_files(inputs, out, cases):
    state = inputs.json(out / "state.json")
    fields(
        state,
        {"phase": "COMPLETED_REQUIRES_REVIEW", "config_sha256": CONFIG_SHA, **runner.ZERO},
        "Successful terminal state",
    )
    completion = inputs.json(out / "completion.json")
    fields(
        completion,
        {
            "status": "COMPLETED",
            "config_sha256": CONFIG_SHA,
            "cpu_audit_sha256": CPU_SHA,
            "sample_requests": 2656,
            **runner.ZERO,
        },
        "Output completion",
    )
    names = {c["name"] for c in cases}
    require(len(names) == len(cases) == 8 and "parent" in names, "All eight cases required")
    expected = {
        "cpu_audit.json",
        "result.json",
        "analysis.json",
        "report.md",
        "public_output_barrier.json",
        "gpu/resource_launch.json",
        "gpu/model_identity.json",
    }
    expected.update(
        f"gpu/{name}_{kind}"
        for name in names
        for kind in ("raw.jsonl", "scored.jsonl", "value_guard.json")
    )
    hashes = completion["artifacts_sha256"]
    require(set(hashes) == expected, "Exact terminal artifact coverage required")
    require(
        {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}
        == expected | {"state.json", "completion.json"},
        "Unexpected output files",
    )
    for name, digest in hashes.items():
        path = (out / name).resolve()
        require(out.resolve() in path.parents, "Artifact escaped source output")
        inputs.bind({"path": str(path), "sha256": digest})
    require(hashes["cpu_audit.json"] == CPU_SHA, "Original CPU audit changed")
    barrier = inputs.json(out / "public_output_barrier.json")
    fields(
        barrier,
        {
            "status": "ALL_CASES_SAVED_BEFORE_REFERENCE_SCORING",
            "config_sha256": CONFIG_SHA,
            "cases": cases,
            "sample_count": 332,
            "artifacts_sha256": {k: v for k, v in hashes.items() if k.endswith("_raw.jsonl")},
            **runner.ZERO,
        },
        "Complete reference-free output barrier",
    )
    return inputs.json(out / "result.json")


def validate_rows(raw, scored, prepared):
    runner.validate_raw(raw, prepared["plans"])
    require(len(scored) == len(raw) == 332, "Incomplete scored output")
    references = [r["sample"].answer for r in prepared["records"]]
    require(
        scored == [{**row, "reference": ref} for row, ref in zip(raw, references)],
        "Scored rows changed public output or original reference",
    )


def validate_accounting(result, cases, aliases):
    fields(
        result,
        {
            "status": "ROLE_CLIP_COMPLETE_MONITOR_OUTPUTS_COMPLETED",
            "config_sha256": CONFIG_SHA,
            "cpu_audit_sha256": CPU_SHA,
            "cases": cases,
            "aliases": aliases,
            "sample_count": 332,
            "sample_requests": 2656,
            "high_level_calls": {"generation_calls": 1912, "candidate_score_calls": 744},
            "internal_autoregressive_calls": "not instrumented",
            "model_collected": True,
            "automatic_promotion": False,
            "automatic_training": False,
            **runner.ZERO,
        },
        "Complete output accounting",
    )
    names = {c["name"] for c in cases}
    require(set(result["case_audits"]) == set(result["metrics"]) == names, "Case coverage differs")
    for name in names:
        fields(
            result["case_audits"][name],
            {
                "sample_count": 332,
                "high_level_calls": {"generation_calls": 239, "candidate_score_calls": 93},
                "parameters_unchanged": True,
                "buffers_unchanged": True,
                "baseline_replayed_exactly": name == "parent",
                "new_prediction_requests": 332,
                "inherited_predictions": 0,
                "frozen_value_object_controller_guard": True,
            },
            "Per-case accounting",
        )


def validate_guards(guards, prepared, torch):
    """Recheck saved evidence, not a reconstruction of unsaved runtime events."""
    parent = guards["parent"]
    for name, guard in guards.items():
        runner.require_controller(guard)
        for key in ("parameters", "persistent_buffer_sha256", "router_flags"):
            require(guard[key] == parent[key], f"Saved frozen evidence differs: {key}")
        params = guard["parameters"]
        require(all(p["requires_grad"] is False for p in params.values()), "Unfrozen parameter")
        require(set(guard["frozen_value_sha256"]) == set(params), "Missing frozen value evidence")
        state = prepared["step0"] if name == "parent" else prepared["states"][name]
        for param, value in guard["frozen_value_sha256"].items():
            expected = (
                runner.role.tensor_digest(state[param], torch)
                if param in state
                else (parent["frozen_value_sha256"][param])
            )
            require(value == expected, "Saved parameter hash differs from selected weight")


def audit(inputs, config):
    require(not evidence.process_running(PID, START), "Output process must be terminal")
    reg = runner.load_registration(CONFIG, CONFIG_SHA, "cpu")
    out = ROOT / runner.OUTPUT
    result = terminal_files(inputs, out, reg.cases)
    validate_accounting(result, reg.cases, reg.aliases)
    runner.install_registered_bridge(runner.checked(reg.config["runtime_snapshot"]))
    import torch

    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import train_uft_r2s_w29_unified_batch1 as w29

    prepared = runner.prepare(reg, torch, w29)
    require(prepared["cpu"] == inputs.bound_json(config["cpu_audit"]), "CPU preflight differs")
    model = inputs.json(out / "gpu/model_identity.json")
    fields(
        model,
        {"parent": prepared["parent"], "step0_exact": True, "config_sha256": CONFIG_SHA},
        "Frozen parent identity",
    )
    metrics, guards = {}, {}
    for case in reg.cases:
        name = case["name"]
        raw, scored = (inputs.lines(out / f"gpu/{name}_{kind}.jsonl") for kind in ("raw", "scored"))
        validate_rows(raw, scored, prepared)
        if name == "parent":
            for row, baseline, plan in zip(raw, prepared["parent_baseline"], prepared["plans"]):
                runner.source.assert_baseline_prediction(row, baseline, plan)
        metrics[name] = common.grouped_metrics(scored)
        guards[name] = inputs.json(out / f"gpu/{name}_value_guard.json")
    validate_guards(guards, prepared, torch)
    require(metrics == result["metrics"], "Original grouped scoring did not reproduce")
    baseline = runner.source.read_bound(reg.config["parent_metrics_result"])
    require(
        metrics["parent"] == baseline["cases"]["parent"]["metrics"]["aligned_native"],
        "Original parent metrics did not replay",
    )
    analysis = runner.contract.analyze_cases(metrics, reg.proposal, reg.audit, reg.training)
    require(analysis == inputs.json(out / "analysis.json"), "Candidate/paired analysis differs")
    report = runner.render_report(analysis, result["high_level_calls"])
    require(report == inputs.read(out / "report.md").decode(), "Published report differs")
    require(runner.load_registration(CONFIG, CONFIG_SHA, "cpu") == reg, "Input chain changed")
    require(not torch.cuda.is_initialized(), "CPU audit initialized CUDA")
    return {
        "status": "ROLE_CLIP_COMPLETE_OUTPUT_TERMINAL_AUDIT_PASS",
        "scope": "Train-only",
        "source_config_sha256": CONFIG_SHA,
        "source_result_sha256": runner.sha256(out / "result.json"),
        "sample_count": 332,
        "case_count": 8,
        "prediction_count": 2656,
        "scoring_and_analysis_reproduced": True,
        "candidates_for_development_registration": analysis[
            "candidates_for_development_registration"
        ],
        "automatic_promotion": False,
        "automatic_training": False,
        **ZERO,
        "limitations": [
            "Historical Train-monitor is not independent Development or Test acceptance.",
            "Saved guards cannot reconstruct unsaved intermediate runtime events.",
            "API counters are checked; bottom-level forwards were not instrumented.",
            "Barrier hashes prove complete raw artifacts, not independent temporal attestation.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    inputs = evidence.Inputs()
    config = load_registration(args.registration, args.sha256, inputs)
    with (ROOT / runner.LOGDIR / "terminal_audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not OUTPUT.exists(), "Never replace terminal audit output")
        wait_for_terminal(args.wait)
        result = audit(inputs, config)
        result["registration_sha256"] = args.sha256
        inputs.recheck()
        OUTPUT.mkdir(exist_ok=False)
        runner.write_json(OUTPUT / "audit.json", result)
        runner.write_json(
            OUTPUT / "input_artifacts.json", {"artifacts": list(inputs.artifacts.values())}
        )
        with (OUTPUT / "report.md").open("x") as handle:
            handle.write(
                "# AgriMoE 裁剪输出终态复核\n\n"
                "8组×332条原始输出、统一评分及候选资格复算一致。仅Train-monitor，不是最终验收。\n\n"
                "待另行登记Development的候选："
                + json.dumps(result["candidates_for_development_registration"], ensure_ascii=False)
                + "\n\n"
                + "\n".join("- " + s for s in result["limitations"])
                + "\n"
            )
        print(result["status"], flush=True)


if __name__ == "__main__":
    main()
