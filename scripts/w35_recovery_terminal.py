"""Terminal-only verification for raw-output recovery; unchanged metric/scored-row checks.

The artifact verification below follows report_w35_equal_exposure_outputs, but accounts
for six reused cases as zero *new* calls rather than inventing historical model forwards.
No incomplete predictions or quality scores should be read through this entry point.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts import evaluate_w35_equal_exposure_outputs as runner
from scripts.evaluate_w35_label_blind_development import checked

REUSED_CASES = (
    "parent",
    "accumulation_4_exposure_0064",
    "accumulation_32_exposure_0064",
    "accumulation_4_exposure_0128",
    "accumulation_32_exposure_0128",
    "accumulation_4_exposure_0192",
)


def require_process_exited(pid: int, start_ticks: str) -> None:
    if type(pid) is not int or pid <= 0 or not start_ticks.isdigit():
        raise ValueError("Bound process identity required")
    try:
        value = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return
    fields = value[value.rindex(")") + 2 :].split()
    if fields[19] == start_ticks and fields[0] not in ("Z", "X"):
        raise RuntimeError("GPU process still running; terminal reads forbidden")


def verify_case_accounting(name: str, audit: dict, reuse_sources: dict) -> None:
    expected = {
        "sample_count": 332,
        "parameters_unchanged": True,
        "buffers_unchanged": True,
    }
    if name in reuse_sources:
        expected.update(
            {
                "high_level_calls": {"generation_calls": 0, "candidate_score_calls": 0},
                "reused_complete_raw": True,
            }
        )
    else:
        if audit.get("reused_complete_raw"):
            raise ValueError("Unregistered reused case")
        expected.update(
            {
                "high_level_calls": {"generation_calls": 239, "candidate_score_calls": 93},
                "baseline_replayed_exactly": name == "parent",
            }
        )
    runner.source.require_fields(audit, expected, "Recovery case accounting")


def read_terminal_artifacts(
    out: Path,
    cases: list[dict],
    digest: str,
    *,
    reuse_sources: dict,
    gpu_pid: int,
    gpu_start_ticks: str,
) -> tuple[dict, dict]:
    require_process_exited(gpu_pid, gpu_start_ticks)
    if set(reuse_sources) != set(REUSED_CASES) or len(cases) != 11:
        raise ValueError("Exact six reuse sources and eleven cases required")
    runner.source.require_fields(
        json.loads((out / "state.json").read_text()),
        {
            "phase": "COMPLETED_REQUIRES_FULL_GATE_REVIEW",
            "config_sha256": digest,
            **runner.ZERO_WORK,
        },
        "Recovery successful terminal state",
    )
    completion = json.loads((out / "completion.json").read_text())
    runner.source.require_fields(
        completion,
        {
            "status": "COMPLETED",
            "config_sha256": digest,
            "sample_count": 332,
            "cases": cases,
            **runner.ZERO_WORK,
        },
        "Complete output termination",
    )
    required = {
        "cpu_audit.json",
        "result.json",
        "public_output_barrier.json",
        "gpu/resource_launch.json",
        "gpu/model_identity.json",
    }
    required.update(
        f"gpu/{case['name']}_{kind}.jsonl" for case in cases for kind in ("raw", "scored")
    )
    hashes = completion["artifacts_sha256"]
    if set(hashes) != required:
        raise ValueError("Terminal artifact coverage differs")
    for name, expected in hashes.items():
        path = (out / name).resolve()
        if out.resolve() not in path.parents:
            raise ValueError("Terminal artifact escaped the output directory")
        checked({"path": str(path), "sha256": expected})
    result = json.loads((out / "result.json").read_text())
    runner.source.require_fields(
        result,
        {
            "status": "EQUAL_EXPOSURE_COMPLETE_MONITOR_OUTPUTS_COMPLETED",
            "config_sha256": digest,
            "sample_count": 332,
            "cases": cases,
            "sample_requests": 332 * len(cases),
            "model_collected": True,
            "automatic_promotion": False,
            **runner.ZERO_WORK,
        },
        "Complete fixed-case inference",
    )
    names = [c["name"] for c in cases]
    if set(result["metrics"]) != set(names) or set(result["case_audits"]) != set(names):
        raise ValueError("Every registered case must have full metrics and guards")
    barrier = json.loads((out / "public_output_barrier.json").read_text())
    runner.source.require_fields(
        barrier,
        {
            "status": "ALL_COMMON_CASES_SAVED_BEFORE_REFERENCE_SCORING",
            "config_sha256": digest,
            "sample_count": 332,
            "cases": cases,
            "artifacts_sha256": {
                f"gpu/{name}_raw.jsonl": hashes[f"gpu/{name}_raw.jsonl"] for name in names
            },
            **runner.ZERO_WORK,
        },
        "All-case public output barrier",
    )
    scored, identity = {}, None
    for name in names:
        verify_case_accounting(name, result["case_audits"][name], reuse_sources)
        raw = [
            json.loads(line)
            for line in (out / "gpu" / f"{name}_raw.jsonl").read_text().splitlines()
        ]
        rows = [
            json.loads(line)
            for line in (out / "gpu" / f"{name}_scored.jsonl").read_text().splitlines()
        ]
        if name in reuse_sources:
            source_path = checked(reuse_sources[name])
            if out.resolve() in source_path.resolve().parents:
                raise ValueError("Reuse source must be historical, not the current output")
            source_rows = [json.loads(line) for line in source_path.read_text().splitlines()]
            if raw != source_rows:
                raise ValueError("Reused raw rows differ from bound historical source")
        ids = [r["sample_id"] for r in raw]
        if (
            len(raw) != 332
            or len(set(ids)) != 332
            or len(rows) != 332
            or any("reference" in r or "answer" in r for r in raw)
            or any("reference" not in r for r in rows)
            or [{k: v for k, v in r.items() if k != "reference"} for r in rows] != raw
        ):
            raise ValueError("Full reference-free raw/scored identity did not replay")
        current = [
            {k: r[k] for k in ("sample_id", "dataset", "task_category", "answer_mode", "reference")}
            for r in rows
        ]
        if identity is None:
            identity = current
        elif current != identity:
            raise ValueError("Paired cohort or reference changed between cases")
        scored[name] = rows
    return result, scored
