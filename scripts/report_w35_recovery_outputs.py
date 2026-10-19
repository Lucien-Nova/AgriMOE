"""CPU-only v6 recovery report; wait for the bound GPU process, never restart it."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

from scripts import evaluate_w35_equal_exposure_outputs_v6 as recovery
from scripts import queue_w35_equal_exposure_outputs as processes
from scripts import report_w35_equal_exposure_outputs as legacy
from scripts import w35_recovery_terminal as terminal

execution = recovery.v2
runner = recovery.v1
ROOT = recovery.ROOT
INPUTS = recovery.NEW_LOGDIR / "recovery_report_inputs.json"
EXECUTION = ROOT / "configs/formal_comparisons/stage3/w35_equal_exposure_outputs_gpu2_v6.json"
EXECUTION_SHA = "8dad06e658e7abb724d00cbeedfaed45c8d12bf1fbefb81223ad1bc5cf12c011"
IMPLEMENTATION = (
    Path(__file__).resolve(),
    ROOT / "tests/test_w35_recovery_report.py",
    Path(terminal.__file__).resolve(),
    Path(legacy.__file__).resolve(),
    Path(processes.__file__).resolve(),
    ROOT / "scripts/w35_equal_exposure_report.py",
)
FIXED = {
    "status": "V6_RECOVERY_CPU_REPORT_REGISTERED",
    "cohort": "historical_train_monitor_not_development_or_test",
    "new_model_forwards": 0,
    "automatic_training": False,
    "automatic_promotion": False,
    "automatic_restart": False,
    "stops_other_processes": False,
    "poll_seconds": 60,
    "maximum_wait_seconds": 86400,
    **runner.ZERO_WORK,
}


def running(inputs: dict) -> bool:
    launch = inputs["gpu_launch"]
    return processes.training_still_running(processes.process_identity(launch["pid"]), launch)


def load_registration(path: Path, digest: str):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("Recovery reporting requires empty CUDA_VISIBLE_DEVICES")
    config = runner.source.read_bound({"path": str(path), "sha256": digest})
    if set(config) != set(FIXED) | {"inputs", "implementation"}:
        raise ValueError("Unknown or missing recovery report fields")
    runner.source.require_fields(config, FIXED, "Recovery report scope")
    entries = config["implementation"]
    if len(entries) != len(IMPLEMENTATION) or {e["path"] for e in entries} != {
        str(p) for p in IMPLEMENTATION
    }:
        raise ValueError("Bind exact recovery reporter implementation")
    runner.source.check_implementation(config)
    if runner.checked(config["inputs"]).resolve() != INPUTS:
        raise ValueError("Wrong recovery input manifest")
    inputs = runner.source.read_bound(config["inputs"])
    runner.source.require_fields(
        inputs,
        {
            "status": "RECOVERY_REPORT_INPUTS_BOUND_NOT_EXECUTED",
            "execution": {"path": str(EXECUTION), "sha256": EXECUTION_SHA},
            "quality_scores_read": False,
            "report_executed": False,
        },
        "Original recovery inputs",
    )
    runner.source.check_implementation(inputs)
    run = execution.load_registration(EXECUTION, EXECUTION_SHA, "cpu")
    launch = inputs["gpu_launch"]
    runner.source.require_fields(
        launch,
        {
            "pid": 2147182,
            "start_ticks": "348873376",
            "command": [
                "/home/remote/anaconda3/envs/GFM/bin/python",
                "-u",
                "scripts/evaluate_w35_equal_exposure_outputs_v6.py",
                "--config",
                str(EXECUTION.relative_to(ROOT)),
                "--sha256",
                EXECUTION_SHA,
                "--mode",
                "gpu",
            ],
        },
        "Exact v6 GPU process",
    )
    if set(inputs["reuse_sources"]) != set(recovery.COMPLETE_CASES):
        raise ValueError("Recovery source set changed")
    for name, entry in inputs["reuse_sources"].items():
        if runner.checked(entry).resolve() != recovery.OLD_OUTPUT / "gpu" / f"{name}_raw.jsonl":
            raise ValueError("Wrong historical reuse source")
    if runner.checked(inputs["cpu_audit"]).resolve() != recovery.NEW_LOGDIR / "v2_cpu_audit.json":
        raise ValueError("Wrong v6 CPU audit")
    cpu = runner.source.read_bound(inputs["cpu_audit"])
    runner.source.require_fields(cpu["preflight"], execution.BOUNDARY, "Full CPU boundary")
    if cpu != execution.cpu_binding(run, cpu["preflight"]):
        raise ValueError("Recovery CPU provenance changed")
    return config, inputs, run, cpu


def read_terminal(inputs, run, cpu):
    if running(inputs):
        raise RuntimeError("GPU process still running; no terminal scores read")
    binding = json.loads((recovery.NEW_LOGDIR / "v2_completion.json").read_text())
    if binding != execution.completion_binding(run):
        raise ValueError("Recovery completion provenance changed")
    result, scored = terminal.read_terminal_artifacts(
        recovery.NEW_OUTPUT,
        run.cases,
        execution.SOURCE_SHA,
        reuse_sources=inputs["reuse_sources"],
        gpu_pid=inputs["gpu_launch"]["pid"],
        gpu_start_ticks=inputs["gpu_launch"]["start_ticks"],
    )
    if result["common_exposures"] != run.training["common_exposures"]:
        raise ValueError("Common exposure identity changed")
    for rows in scored.values():
        if (
            runner.source.json_digest([r["sample_id"] for r in rows])
            != cpu["preflight"]["sample_ids_sha256"]
        ):
            raise ValueError("Scored sample order differs from CPU boundary")
    return result, scored


def render_report(metrics, run, analysis, result_sha, report_sha):
    body = legacy.render_report(metrics, run.cases, run.training, analysis, run.digest, result_sha)
    old = "每case239次generation API+93次candidate-score API；底层自回归forward未计量。"
    if body.count(old) != 1:
        raise ValueError("Legacy accounting paragraph changed; review before reporting")
    body = body.replace(
        old,
        "本轮6个完整历史案例复用，新增generation/candidate-score调用均为0；"
        "其余5个案例各239次generation API和93次candidate-score API，"
        "合计1195次generation与465次candidate-score调用。底层自回归forward未计量。",
    )
    return (
        "# v6 恢复评测终态核验\n\n"
        f"- 报告注册SHA：`{report_sha}`。\n"
        f"- 实际v6执行SHA：`{run.digest}`。\n"
        f"- 兼容工件源协议SHA：`{execution.SOURCE_SHA}`。\n"
        "- GPU进程退出、11案例完整输出屏障、历史复用来源及原评分复算后才生成报告。\n"
        "- 仅为Train-monitor诊断；不代表完整Development通过或最终模型冻结。\n\n"
    ) + body


def require_empty_report(out: Path):
    if any((out / n).exists() for n in ("analysis.json", "report.md", "report_completion.json")):
        raise FileExistsError("Never overwrite any previous terminal report")


def report(path: Path, digest: str):
    config, inputs, run, cpu = load_registration(path, digest)
    out = recovery.NEW_OUTPUT
    with execution.stage_lock(run), (recovery.NEW_LOGDIR / "report.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_empty_report(out)
        result, scored = read_terminal(inputs, run, cpu)
        runner.install_registered_bridge(runner.checked(run.bound["frozen"]["runtime_snapshot"]))
        from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
        from scripts.w35_equal_exposure_report import analyze_cases

        metrics = {name: common.grouped_metrics(rows) for name, rows in scored.items()}
        expected = runner.source.read_bound(run.config["parent_metrics_result"])["cases"]["parent"][
            "metrics"
        ]["aligned_native"]
        if metrics != result["metrics"] or metrics["parent"] != expected:
            raise ValueError("Original scorer or full parent metrics did not reproduce")
        analysis = analyze_cases(metrics, run.cases, run.training)
        provenance = {
            "report_config_sha256": digest,
            "execution_config_sha256": run.digest,
            "artifact_source_config_sha256": execution.SOURCE_SHA,
            "source_result_sha256": legacy.sha256(out / "result.json"),
            "recovery_inputs_sha256": config["inputs"]["sha256"],
            "new_model_forwards": 0,
            **runner.ZERO_WORK,
        }
        analysis.update(
            {
                **provenance,
                "status": "LOCAL_CPU_TERMINAL_AUDIT_PASS",
                "training_cleanup_observations": json.loads((out / "cpu_audit.json").read_text())[
                    "training_cleanup_observations"
                ],
            }
        )
        markdown = render_report(metrics, run, analysis, provenance["source_result_sha256"], digest)
        if load_registration(path, digest) != (config, inputs, run, cpu):
            raise ValueError("Report registration changed during scoring")
        read_terminal(inputs, run, cpu)
        require_empty_report(out)
        runner.write_json(out / "analysis.json", analysis)
        (out / "report.md").write_text(markdown)
        runner.write_json(
            out / "report_completion.json",
            {
                **provenance,
                "status": "LOCAL_CPU_TERMINAL_REPORT_COMPLETED",
                "analysis_sha256": legacy.sha256(out / "analysis.json"),
                "report_sha256": legacy.sha256(out / "report.md"),
                "v2_completion_sha256": legacy.sha256(recovery.NEW_LOGDIR / "v2_completion.json"),
                "automatic_training": False,
                "automatic_promotion": False,
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    config, inputs, _, _ = load_registration(args.config, args.sha256)
    start = time.monotonic()
    while running(inputs):
        if not args.wait:
            raise RuntimeError("GPU still running; use --wait without reading scores")
        if time.monotonic() - start >= config["maximum_wait_seconds"]:
            raise TimeoutError("Wait expired; no process stopped or restarted")
        print(
            json.dumps(
                {"status": "WAITING_FOR_EXACT_GPU_EXIT", "pid": inputs["gpu_launch"]["pid"]}
            ),
            flush=True,
        )
        time.sleep(config["poll_seconds"])
    report(args.config, args.sha256)
    print("LOCAL_CPU_TERMINAL_REPORT_COMPLETED", flush=True)


if __name__ == "__main__":
    main()
