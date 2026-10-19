"""CPU-only repair of the completed v7 report's missing cleanup metadata."""

from __future__ import annotations

import fcntl
import json
import os
from collections import Counter

from scripts import evaluate_w35_equal_exposure_outputs_v7 as run
from scripts import report_w35_equal_exposure_outputs as legacy
from scripts.w35_equal_exposure_report import analyze_cases
from scripts.w35_recovery_terminal import require_process_exited

SHA = "a1a60f670b31f81d5c85415c3d0126a0f19e43758624d3e1acbd5ddd2c9c39e3"


def enrich(analysis, cpu):
    cleanup = cpu["training_cleanup_observations"]
    for value in cleanup.values():
        run.v1.validate_training_cleanup(value)
    return {
        **analysis,
        "training_cleanup_observations": cleanup,
        "status": "LOCAL_CPU_TERMINAL_AUDIT_PASS",
        "new_model_forwards": 0,
        **run.v1.ZERO_WORK,
    }


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("CPU-only report repair")
    launch = json.loads((run.LOG / "gpu_launch.json").read_text())
    require_process_exited(launch["pid"], launch["start_ticks"])
    run.configure()
    reg = run.v2.load_registration(
        run.ROOT / "configs/formal_comparisons/stage3/w35_equal_exposure_outputs_gpu2_v7.json",
        SHA,
        "cpu",
    )
    with (run.LOG / "cpu_report_repair.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(
            (run.OUT / n).exists() for n in ("analysis.json", "report.md", "report_completion.json")
        ):
            raise FileExistsError("Never replace completed report artifacts")
        completion = json.loads((run.OUT / "completion.json").read_text())
        run.v1.source.require_fields(
            completion,
            {
                "status": "COMPLETED",
                "sample_count": 332,
                "cases": reg.cases,
                "config_sha256": run.v2.SOURCE_SHA,
                **run.v1.ZERO_WORK,
            },
            "Complete inference",
        )
        binding = json.loads((run.LOG / "v2_completion.json").read_text())
        if binding != run.v2.completion_binding(reg):
            raise ValueError("v7 completion binding differs")
        for name, sha in completion["artifacts_sha256"].items():
            path = (run.OUT / name).resolve()
            if run.OUT not in path.parents:
                raise ValueError("Artifact escaped output")
            run.v1.checked({"path": str(path), "sha256": sha})
        result = json.loads((run.OUT / "result.json").read_text())
        cpu = json.loads((run.OUT / "cpu_audit.json").read_text())
        manifest = run.v1.source.read_bound(run.PREFIX)
        run.v1.install_registered_bridge(run.v1.checked(reg.bound["frozen"]["runtime_snapshot"]))
        from scripts import evaluate_uft_r2s_w24_development_answer_modes as common

        metrics, counts = {}, Counter()
        cohort = None
        for case in reg.cases:
            name = case["name"]
            raw = [
                json.loads(x)
                for x in (run.OUT / "gpu" / f"{name}_raw.jsonl").read_text().splitlines()
            ]
            scored = [
                json.loads(x)
                for x in (run.OUT / "gpu" / f"{name}_scored.jsonl").read_text().splitlines()
            ]
            entry = manifest["prefixes"][name]
            inherited = [json.loads(x) for x in run.v1.checked(entry).read_text().splitlines()]
            if raw[: entry["count"]] != inherited or len(raw) != 332 or len(scored) != 332:
                raise ValueError("Complete source prefix or full output coverage differs")
            if any("reference" in r or "answer" in r for r in raw):
                raise ValueError("Reference crossed raw boundary")
            if [{k: v for k, v in r.items() if k != "reference"} for r in scored] != raw:
                raise ValueError("Scored output differs from raw")
            current = [(r["sample_id"], r["reference"]) for r in scored]
            if len(set(r["sample_id"] for r in raw)) != 332 or (
                cohort is not None and current != cohort
            ):
                raise ValueError("Paired cohort/order changed")
            cohort = current
            expected = Counter(generation_calls=0, candidate_score_calls=0)
            for row in raw[entry["count"] :]:
                expected["candidate_score_calls" if row["candidates"] else "generation_calls"] += 1
            audit = result["case_audits"][name]
            run.v1.source.require_fields(
                audit,
                {
                    "sample_count": 332,
                    "inherited_predictions": entry["count"],
                    "new_prediction_requests": 332 - entry["count"],
                    "high_level_calls": dict(expected),
                    "parameters_unchanged": True,
                    "buffers_unchanged": True,
                },
                "Prefix call accounting",
            )
            counts.update(expected)
            metrics[name] = common.grouped_metrics(scored)
        if sum(counts.values()) != 212 or metrics != result["metrics"]:
            raise ValueError("New-work budget or original scoring did not reproduce")
        analysis = enrich(analyze_cases(metrics, reg.cases, reg.training), cpu)
        analysis["source_result_sha256"] = run.v1.sha256(run.OUT / "result.json")
        body = legacy.render_report(
            metrics, reg.cases, reg.training, analysis, SHA, analysis["source_result_sha256"]
        )
        old = "每case239次generation API+93次candidate-score API；底层自回归forward未计量。"
        if body.count(old) != 1:
            raise ValueError("Original accounting text changed")
        body = body.replace(
            old,
            "本轮继承3440条输出，新增212条预测请求；"
            f"API调用：{dict(counts)}；底层自回归forward未计量。",
        )
        run.v1.write_json(run.OUT / "analysis.json", analysis)
        with (run.OUT / "report.md").open("x") as stream:
            stream.write(body)
        run.v1.write_json(
            run.OUT / "report_completion.json",
            {
                "status": "COMPLETED",
                "repair": "missing_training_cleanup_metadata_only",
                "source_result_sha256": analysis["source_result_sha256"],
                "report_sha256": run.v1.sha256(run.OUT / "report.md"),
                "implementation_sha256": run.v1.sha256(__import__("pathlib").Path(__file__)),
                "new_model_forwards": 0,
                **run.v1.ZERO_WORK,
            },
        )
        print("Report repaired; candidates:", analysis["candidates_for_development_registration"])


if __name__ == "__main__":
    main()
