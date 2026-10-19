"""CPU-only, source-bound terminal reporting after the exact v2 GPU process exits."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from scripts import evaluate_w35_equal_exposure_outputs_v2 as execution
from scripts import queue_w35_equal_exposure_outputs as process_checks
from scripts import report_w35_equal_exposure_outputs as legacy

ROOT = execution.ROOT
REGISTRATION = ROOT / "configs/formal_comparisons/stage3/w35_equal_exposure_report_gpu2_v2.json"
EXECUTION = {
    "path": str(ROOT / "configs/formal_comparisons/stage3/w35_equal_exposure_outputs_gpu2_v2.json"),
    "sha256": "37f46c0911b5eb573235bc2123d974edc8cf8cdc4f1f9fa91cf94e7680ec4a44",
}
FIXED = {
    "status": "EQUAL_EXPOSURE_V2_CPU_REPORT_REGISTERED",
    "sample_count": 332,
    "case_count": 11,
    "sample_request_budget": 3652,
    "new_model_forwards": 0,
    "automatic_training": False,
    "automatic_promotion": False,
    "automatic_retry": False,
    "stops_other_processes": False,
    "poll_seconds": 30,
    "maximum_wait_seconds": 259200,
    "cohort": "complete_historical_train_monitor_not_development_or_test",
    "scorer_change": "none",
    **execution.v1.ZERO_WORK,
}
IMPLEMENTATION = (
    Path(__file__).resolve(),
    ROOT / "tests/test_w35_equal_exposure_report_v2.py",
    ROOT / "scripts/queue_w35_equal_exposure_outputs.py",
    ROOT / "scripts/report_w35_equal_exposure_outputs.py",
    ROOT / "scripts/w35_equal_exposure_report.py",
)


@dataclass(frozen=True)
class Registration:
    path: Path
    digest: str
    config: dict
    run: execution.Registration
    launch: dict
    cpu: dict


def load_registration(path: Path, digest: str) -> Registration:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("The report and coordinator must remain CPU-only")
    if path.resolve() != REGISTRATION:
        raise ValueError("Wrong registered v2 CPU reporter path")
    config = execution.v1.source.read_bound({"path": str(path), "sha256": digest})
    if set(config) != set(FIXED) | {"execution", "implementation", "gpu_launch", "cpu_audit"}:
        raise ValueError("Unknown or missing report scope fields")
    execution.v1.source.require_fields(config, FIXED, "Fixed v2 CPU report")
    execution.v1.source.require_fields(config, {"execution": EXECUTION}, "V2 execution source")
    entries = config["implementation"]
    if (
        type(entries) is not list
        or len(entries) != len(IMPLEMENTATION)
        or any(set(e) != {"path", "sha256"} for e in entries)
        or {e["path"] for e in entries} != {str(p) for p in IMPLEMENTATION}
    ):
        raise ValueError("Bind exactly this reporter/tests and the reused helpers")
    execution.v1.source.check_implementation(config)
    run = execution.load_registration(Path(EXECUTION["path"]), EXECUTION["sha256"], "cpu")
    logdir = ROOT / run.config["logdir"]
    for key, name in (("gpu_launch", "gpu_launch.json"), ("cpu_audit", "v2_cpu_audit.json")):
        if execution.v1.checked(config[key]).resolve() != logdir / name:
            raise ValueError("Reporter must bind this exact v2 run's launch and CPU audit")
    launch = execution.v1.source.read_bound(config["gpu_launch"])
    expected_command = [
        "/home/remote/anaconda3/envs/GFM/bin/python",
        "-u",
        "scripts/evaluate_w35_equal_exposure_outputs_v2.py",
        "--config",
        EXECUTION["path"],
        "--sha256",
        EXECUTION["sha256"],
        "--mode",
        "gpu",
    ]
    execution.v1.source.require_fields(
        launch,
        {
            "pid": 3295392,
            "start_ticks": "339128876",
            "command": expected_command,
            "v2_config_sha256": EXECUTION["sha256"],
            "artifact_source_config_sha256": execution.SOURCE_SHA,
            "cuda_visible_devices": run.config["gpu_uuid"],
        },
        "Exact current GPU process",
    )
    cpu = execution.v1.source.read_bound(config["cpu_audit"])
    execution.v1.source.require_fields(cpu["preflight"], execution.BOUNDARY, "Full CPU boundary")
    if cpu != execution.cpu_binding(run, cpu["preflight"]):
        raise ValueError("V2 CPU provenance or compatibility CPU audit changed")
    return Registration(path.resolve(), digest, config, run, launch, cpu)


def running(reg: Registration) -> bool:
    return process_checks.training_still_running(
        process_checks.process_identity(reg.launch["pid"]), reg.launch
    )


def identity(reg: Registration) -> dict:
    return {
        "report_config_sha256": reg.digest,
        "execution_config_sha256": reg.run.digest,
        "artifact_source_config_sha256": execution.SOURCE_SHA,
        "v2_cpu_audit_sha256": reg.config["cpu_audit"]["sha256"],
        "gpu_launch_sha256": reg.config["gpu_launch"]["sha256"],
    }


def preflight_value(reg: Registration) -> dict:
    return {
        "status": "V2_TERMINAL_REPORT_CPU_PREFLIGHT_PASS",
        **identity(reg),
        "sample_count": 332,
        "case_count": 11,
        "new_model_forwards": 0,
        "reads_incomplete_prediction_or_metric_files": False,
        **execution.v1.ZERO_WORK,
    }


def verify_preflight(reg: Registration) -> None:
    path = ROOT / reg.run.config["logdir"] / "report_preflight.json"
    if json.loads(path.read_text()) != preflight_value(reg):
        raise ValueError("Report source preflight differs")


def terminal(reg: Registration) -> tuple[dict, dict]:
    # A completion JSON is not sufficient while the registered model process is live.
    if running(reg):
        raise RuntimeError("Registered GPU process is still running; do not read terminal metrics")
    out, logdir = ROOT / reg.run.config["output"], ROOT / reg.run.config["logdir"]
    bound = json.loads((logdir / "v2_completion.json").read_text())
    if bound != execution.completion_binding(reg.run):
        raise ValueError("V2 completion provenance differs")
    execution.v1.source.require_fields(
        json.loads((out / "state.json").read_text()),
        {
            "phase": "COMPLETED_REQUIRES_FULL_GATE_REVIEW",
            "config_sha256": execution.SOURCE_SHA,
            **execution.v1.ZERO_WORK,
        },
        "Legacy loop terminal state",
    )
    result, scored = legacy.read_terminal_artifacts(out, reg.run.cases, execution.SOURCE_SHA)
    if result["common_exposures"] != reg.run.training["common_exposures"]:
        raise ValueError("Common exposure identity changed")
    for rows in scored.values():
        digest = execution.v1.source.json_digest([row["sample_id"] for row in rows])
        if digest != reg.cpu["preflight"]["sample_ids_sha256"]:
            raise ValueError("Scored cohort/order differs from the real v2 CPU boundary")
    return result, scored


def compute_analysis(reg: Registration, result: dict, scored: dict) -> tuple[dict, dict]:
    execution.v1.install_registered_bridge(
        execution.v1.checked(reg.run.bound["frozen"]["runtime_snapshot"])
    )
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts.w35_equal_exposure_report import analyze_cases

    metrics = {name: common.grouped_metrics(rows) for name, rows in scored.items()}
    expected = execution.v1.source.read_bound(reg.run.config["parent_metrics_result"])["cases"][
        "parent"
    ]["metrics"]["aligned_native"]
    if metrics != result["metrics"] or metrics["parent"] != expected:
        raise ValueError("Original scorer or complete parent metrics did not reproduce")
    return metrics, analyze_cases(metrics, reg.run.cases, reg.run.training)


def render_report(reg: Registration, metrics: dict, analysis: dict, result_sha: str) -> str:
    provenance = (
        "# v2 终态身份核验\n\n"
        f"- 实际输出执行配置 SHA：`{reg.run.digest}`。\n"
        f"- 本 CPU 报告配置 SHA：`{reg.digest}`。\n"
        f"- 兼容产物保留的源协议 SHA：`{execution.SOURCE_SHA}`；不能误报为原v1执行。\n"
        "- v2 CPU边界、完整输出屏障、终态工件与原评分均复核；GPU进程退出后才生成本报告。\n"
        "- 以下全部指标来自历史Train-monitor，不是完整Development或最终模型验收。\n\n"
    )
    return provenance + legacy.render_report(
        metrics, reg.run.cases, reg.run.training, analysis, reg.run.digest, result_sha
    )


def report(reg: Registration) -> None:
    verify_preflight(reg)
    out, logdir = ROOT / reg.run.config["output"], ROOT / reg.run.config["logdir"]
    with execution.stage_lock(reg.run):
        with (logdir / "report.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if any(
                (out / n).exists() for n in ("analysis.json", "report.md", "report_completion.json")
            ):
                raise FileExistsError("Never overwrite a terminal report")
            result, scored = terminal(reg)
            metrics, analysis = compute_analysis(reg, result, scored)
            result_sha = legacy.sha256(out / "result.json")
            analysis.update(
                {
                    "status": "LOCAL_CPU_TERMINAL_AUDIT_PASS",
                    **identity(reg),
                    "config_sha256": reg.run.digest,
                    "source_result_sha256": result_sha,
                    "new_model_forwards": 0,
                    **execution.v1.ZERO_WORK,
                    "training_cleanup_observations": json.loads(
                        (out / "cpu_audit.json").read_text()
                    )["training_cleanup_observations"],
                }
            )
            if load_registration(reg.path, reg.digest) != reg:
                raise ValueError("Registered provenance changed during CPU scoring")
            terminal(reg)
            markdown = render_report(reg, metrics, analysis, result_sha)
            legacy.write_json(out / "analysis.json", analysis)
            (out / "report.md").write_text(markdown)
            legacy.write_json(
                out / "report_completion.json",
                {
                    "status": "LOCAL_CPU_TERMINAL_REPORT_COMPLETED",
                    **identity(reg),
                    "source_result_sha256": result_sha,
                    "v2_completion_sha256": legacy.sha256(logdir / "v2_completion.json"),
                    "analysis_sha256": legacy.sha256(out / "analysis.json"),
                    "report_sha256": legacy.sha256(out / "report.md"),
                    "new_model_forwards": 0,
                    "automatic_training": False,
                    "automatic_promotion": False,
                    **execution.v1.ZERO_WORK,
                },
            )


def wait_for_exit(reg: Registration, status, *, monotonic=time.monotonic, sleep=time.sleep) -> None:
    start = monotonic()
    while running(reg):
        if monotonic() - start >= reg.config["maximum_wait_seconds"]:
            raise TimeoutError("GPU wait deadline exceeded; no process stopped or restarted")
        status("WAITING_FOR_EXACT_GPU_EXIT", gpu_pid=reg.launch["pid"])
        sleep(reg.config["poll_seconds"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("check", "wait", "report"), required=True)
    args = parser.parse_args()
    reg = load_registration(args.config, args.sha256)
    logdir = ROOT / reg.run.config["logdir"]
    with (logdir / "report_coordinator.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "check":
            path = logdir / "report_preflight.json"
            if path.exists():
                raise FileExistsError("Never replace report preflight evidence")
            legacy.write_json(path, preflight_value(reg))
            print(json.dumps(preflight_value(reg)), flush=True)
            return
        verify_preflight(reg)
        state_path = logdir / "report_wait_state.json"
        if state_path.exists():
            raise FileExistsError("A report attempt already exists; no automatic retry")

        def status(phase: str, **extra):
            value = {
                "phase": phase,
                **identity(reg),
                **execution.v1.ZERO_WORK,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                **extra,
            }
            legacy.write_json(state_path, value)
            print(json.dumps(value), flush=True)

        try:
            if args.mode == "wait":
                wait_for_exit(reg, status)
            status("VERIFYING_COMPLETE_V2_OUTPUTS")
            report(reg)
            status("CPU_TERMINAL_REPORT_COMPLETED")
        except Exception as error:
            status("FAILED_NO_AUTOMATIC_RETRY", error_type=type(error).__name__, error=str(error))
            raise


if __name__ == "__main__":
    main()
