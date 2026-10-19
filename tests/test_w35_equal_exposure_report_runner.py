import json

import pytest

from scripts import report_w35_equal_exposure_outputs as report


def terminal(tmp_path, fault=None):
    cases = [
        {"name": name}
        for name in ("parent", "accumulation_4_exposure_0064", "accumulation_32_exposure_0064")
    ]
    (tmp_path / "gpu").mkdir()
    raw = [
        {
            "sample_id": str(i),
            "dataset": "D",
            "task_category": "T",
            "answer_mode": "short",
            "prediction": "x",
        }
        for i in range(332)
    ]
    audits = {}
    for case in cases:
        name = case["name"]
        rows = [{**row, "reference": "r"} for row in raw]
        public = list(raw)
        if name == cases[-1]["name"]:
            if fault == "missing_row":
                public.pop()
            elif fault == "duplicate":
                public[1] = public[0]
            elif fault == "label_in_raw":
                public[0] = {**public[0], "reference": "r"}
            elif fault == "reference_changed":
                rows[0]["reference"] = "changed"
            elif fault == "scored_changed":
                rows[0]["prediction"] = "changed"
            elif fault == "reorder":
                public.reverse()
                rows.reverse()
        for kind, values in (("raw", public), ("scored", rows)):
            (tmp_path / "gpu" / f"{name}_{kind}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in values)
            )
        audits[name] = {
            "sample_count": 332,
            "parameters_unchanged": True,
            "buffers_unchanged": fault != "mutated_model",
            "high_level_calls": {"generation_calls": 239, "candidate_score_calls": 93},
            "baseline_replayed_exactly": name == "parent",
        }
    for name in ("cpu_audit.json", "gpu/resource_launch.json", "gpu/model_identity.json"):
        report.write_json(tmp_path / name, {})
    digest = "a" * 64
    result = {
        "status": "EQUAL_EXPOSURE_COMPLETE_MONITOR_OUTPUTS_COMPLETED",
        "config_sha256": digest,
        "sample_count": 332,
        "cases": cases,
        "sample_requests": 332 * len(cases),
        "model_collected": True,
        "automatic_promotion": False,
        **report.runner.ZERO_WORK,
        "case_audits": audits,
        "metrics": {c["name"]: {} for c in cases},
    }
    report.write_json(tmp_path / "result.json", result)
    barrier = {
        "status": "ALL_COMMON_CASES_SAVED_BEFORE_REFERENCE_SCORING",
        "config_sha256": digest,
        "sample_count": 332,
        "cases": cases,
        "artifacts_sha256": {
            f"gpu/{c['name']}_raw.jsonl": report.sha256(tmp_path / "gpu" / f"{c['name']}_raw.jsonl")
            for c in cases
        },
        **report.runner.ZERO_WORK,
    }
    if fault == "barrier_hash":
        barrier["artifacts_sha256"]["gpu/parent_raw.jsonl"] = "b" * 64
    report.write_json(tmp_path / "public_output_barrier.json", barrier)
    hashes = {
        str(p.relative_to(tmp_path)): report.sha256(p) for p in tmp_path.rglob("*") if p.is_file()
    }
    if fault == "missing_artifact":
        del hashes["gpu/model_identity.json"]
    report.write_json(
        tmp_path / "completion.json",
        {
            "status": "COMPLETED",
            "config_sha256": digest,
            "sample_count": 332,
            "cases": cases,
            "artifacts_sha256": hashes,
            **report.runner.ZERO_WORK,
        },
    )
    return cases, digest


def test_full_terminal_artifacts_preserve_all_references_and_raw_values(tmp_path):
    cases, digest = terminal(tmp_path)
    result, scored = report.read_terminal_artifacts(tmp_path, cases, digest)
    assert result["sample_requests"] == 996
    assert list(scored) == [c["name"] for c in cases]
    assert all(len(rows) == 332 for rows in scored.values())


@pytest.mark.parametrize(
    "fault",
    [
        "missing_row",
        "duplicate",
        "label_in_raw",
        "reference_changed",
        "scored_changed",
        "reorder",
        "mutated_model",
        "barrier_hash",
        "missing_artifact",
    ],
)
def test_unsafe_or_incomplete_terminal_report_is_rejected(tmp_path, fault):
    cases, digest = terminal(tmp_path, fault)
    with pytest.raises(ValueError):
        report.read_terminal_artifacts(tmp_path, cases, digest)


def test_post_completion_file_change_fails_before_scoring(tmp_path):
    cases, digest = terminal(tmp_path)
    with (tmp_path / "gpu/parent_raw.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError):
        report.read_terminal_artifacts(tmp_path, cases, digest)


def test_markdown_reports_all_groups_counts_screens_and_final_scope():
    names = ["parent", "accumulation_4_exposure_0064", "accumulation_32_exposure_0064"]
    modes = ["generation", "short", "choice", "numeric", "numeric_range"]
    rows = [{"answer_mode": modes[i % 5], "task_correct": 0} for i in range(332)]
    primary = {
        "macro_dataset_task": 0.2,
        "micro": 0.2,
        "answer_mode": dict.fromkeys(modes, 0.2),
        "dataset": {"D": 0.2},
        "dataset_task": {f"D::T{i}": 0.2 for i in range(22)},
    }
    metrics = {name: {"primary": primary, "overall": {"per_sample": rows}} for name in names}
    cases = [{"name": name} for name in names]
    training = {
        "common_exposures": [64],
        "arms": {
            arm: {
                "sample_exposures": 64,
                "optimizer_updates": step,
                "best_exposures": 64,
                "stop_reason": "synthetic",
            }
            for arm, step in (("accumulation_4", 16), ("accumulation_32", 2))
        },
    }
    analysis = {
        "cases": {
            name: {
                "screen": {
                    "criteria": {"macro_strictly_better": False},
                    "output_screen_pass": False,
                },
                "ce_selected_eligible": name != "parent",
                "candidate_ready_for_development_registration": False,
            }
            for name in names
        },
        "candidates_for_development_registration": [],
        "training_cleanup_observations": {
            "accumulation_4": {
                "model_collected": True,
                "cuda_allocated_bytes": 17,
                "cuda_reserved_bytes": 153,
            }
        },
    }
    markdown = report.render_report(metrics, cases, training, analysis, "a" * 64, "b" * 64)
    for name in names:
        assert name in markdown
    assert "64曝光：accum32 − accum4" in markdown
    assert "D::T21" in markdown
    assert "0/66" in markdown and "0/67" in markdown
    assert "macro_strictly_better" in markdown
    assert "**可考虑另行登记Development的候选：** 无" in markdown
    assert "4867条/24组" in markdown and "4683条" in markdown
    assert "W28" in markdown and "不是最终模型晋升" in markdown
    assert "| accumulation_4 | True | 17 | 153 |" in markdown
