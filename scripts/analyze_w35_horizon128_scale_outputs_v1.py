"""Offline paired diagnosis for the frozen W35 horizon-128 delta screens.

This script consumes already-scored historical Train-monitor artifacts.  It
does not load a model, run inference, rescore references, or select a new
checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
STRUCTURED_MODES = ("choice", "numeric", "numeric_range", "short")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    require(rows and all(isinstance(row, dict) for row in rows), f"Invalid JSONL: {path}")
    ids = [row.get("sample_id") for row in rows]
    require(all(isinstance(value, str) and value for value in ids), "Missing sample identity")
    require(len(ids) == len(set(ids)), f"Duplicate sample identity: {path}")
    return rows


def word_tokens(value: str) -> list[str]:
    return WORD_RE.findall(value)


def surface_relation(parent: str, candidate: str) -> dict:
    require(isinstance(parent, str) and isinstance(candidate, str), "Predictions must be strings")
    changed = parent != candidate
    case_only = changed and parent.casefold() == candidate.casefold()
    punctuation_or_case_only = changed and [v.casefold() for v in word_tokens(parent)] == [
        v.casefold() for v in word_tokens(candidate)
    ]
    prefix_boundary_compatible = changed and (
        parent.startswith(candidate) or candidate.startswith(parent)
    )
    return {
        "changed": changed,
        "case_only": case_only,
        "punctuation_or_case_only": punctuation_or_case_only,
        "prefix_boundary_compatible": prefix_boundary_compatible,
        "parent_word_count": len(word_tokens(parent)),
        "candidate_word_count": len(word_tokens(candidate)),
    }


def _rows_by_id(rows: list[dict]) -> dict[str, dict]:
    return {row["sample_id"]: row for row in rows}


def _metric_rows(result: dict, case: str) -> list[dict]:
    try:
        rows = result["metrics"][case]["overall"]["per_sample"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Missing per-sample metrics for {case}") from error
    require(isinstance(rows, list), f"Invalid per-sample metrics for {case}")
    return rows


def load_run(root: Path, expected_count: int = 332) -> dict:
    result_path, analysis_path = root / "result.json", root / "analysis.json"
    completion_path = root / "completion.json"
    result, analysis, completion = map(read_json, (result_path, analysis_path, completion_path))
    cases = [item["name"] for item in result.get("cases", [])]
    require(len(cases) == 2 and cases[0] == "parent", f"Unexpected cases in {root}")
    candidate = cases[1]
    require(result.get("sample_count") == expected_count, f"Unexpected sample count in {root}")
    require(result.get("sample_requests") == 2 * expected_count, f"Unexpected request count in {root}")
    for key in ("parameter_updates", "development_forwards", "test_forwards"):
        require(result.get(key) == 0 and completion.get(key) == 0, f"Nonzero {key} in {root}")

    raw = {}
    metrics = {}
    for case in cases:
        raw_path = root / "gpu" / f"{case}_raw.jsonl"
        raw[case] = read_jsonl(raw_path)
        metrics[case] = _metric_rows(result, case)
        require(len(raw[case]) == expected_count, f"Raw count differs for {case}")
        require(len(metrics[case]) == expected_count, f"Metric count differs for {case}")
        raw_ids = [row["sample_id"] for row in raw[case]]
        metric_ids = [row["sample_id"] for row in metrics[case]]
        require(raw_ids == metric_ids, f"Raw/metric order differs for {case}")
    require(
        [row["sample_id"] for row in raw["parent"]]
        == [row["sample_id"] for row in raw[candidate]],
        f"Parent/candidate order differs in {root}",
    )
    return {
        "root": str(root),
        "candidate": candidate,
        "result": result,
        "analysis": analysis,
        "raw": raw,
        "metrics": metrics,
        "input_sha256": {
            "result.json": sha256(result_path),
            "analysis.json": sha256(analysis_path),
            "completion.json": sha256(completion_path),
        },
    }


def validate_shared_parent(runs: dict[str, dict]) -> None:
    labels = list(runs)
    first = runs[labels[0]]
    first_raw = first["raw"]["parent"]
    first_metrics = first["metrics"]["parent"]
    for label in labels[1:]:
        run = runs[label]
        require(run["raw"]["parent"] == first_raw, f"Parent raw output differs: {label}")
        require(run["metrics"]["parent"] == first_metrics, f"Parent metrics differ: {label}")


def diagnose_run(run: dict) -> dict:
    candidate = run["candidate"]
    parent_raw = _rows_by_id(run["raw"]["parent"])
    candidate_raw = _rows_by_id(run["raw"][candidate])
    parent_metrics = _rows_by_id(run["metrics"]["parent"])
    candidate_metrics = _rows_by_id(run["metrics"][candidate])

    generation_ids = [
        row["sample_id"] for row in run["raw"]["parent"] if row["answer_mode"] == "generation"
    ]
    relations = [
        surface_relation(parent_raw[sid]["prediction"], candidate_raw[sid]["prediction"])
        for sid in generation_ids
    ]
    deltas = [
        candidate_metrics[sid]["token_f1"] - parent_metrics[sid]["token_f1"]
        for sid in generation_ids
    ]
    tolerance = 1e-15
    generation = {
        "samples": len(generation_ids),
        "changed": sum(item["changed"] for item in relations),
        "unchanged": sum(not item["changed"] for item in relations),
        "case_only": sum(item["case_only"] for item in relations),
        "punctuation_or_case_only": sum(item["punctuation_or_case_only"] for item in relations),
        "prefix_boundary_compatible": sum(item["prefix_boundary_compatible"] for item in relations),
        "content_changed_lower_bound": sum(
            item["changed"] and not item["punctuation_or_case_only"] for item in relations
        ),
        "token_f1_better": sum(value > tolerance for value in deltas),
        "token_f1_equal": sum(abs(value) <= tolerance for value in deltas),
        "token_f1_worse": sum(value < -tolerance for value in deltas),
        "token_f1_sum_delta": math.fsum(deltas),
        "token_f1_mean_delta": math.fsum(deltas) / len(deltas),
        "word_count_mean_delta": math.fsum(
            item["candidate_word_count"] - item["parent_word_count"] for item in relations
        )
        / len(relations),
        "word_count_min_delta": min(
            item["candidate_word_count"] - item["parent_word_count"] for item in relations
        ),
        "word_count_max_delta": max(
            item["candidate_word_count"] - item["parent_word_count"] for item in relations
        ),
        "eos_limitation": (
            "Decoded strings do not expose EOS log-probability. Prefix relations are only a boundary "
            "proxy; causal attribution to EOS requires the separately preserved token-score diagnostic."
        ),
    }

    structured = {}
    for mode in STRUCTURED_MODES:
        ids = [
            row["sample_id"] for row in run["raw"]["parent"] if row["answer_mode"] == mode
        ]
        flips = [sid for sid in ids if parent_raw[sid]["prediction"] != candidate_raw[sid]["prediction"]]
        gains = [
            sid
            for sid in ids
            if not bool(parent_metrics[sid]["task_correct"])
            and bool(candidate_metrics[sid]["task_correct"])
        ]
        losses = [
            sid
            for sid in ids
            if bool(parent_metrics[sid]["task_correct"])
            and not bool(candidate_metrics[sid]["task_correct"])
        ]
        structured[mode] = {
            "samples": len(ids),
            "prediction_flips": len(flips),
            "incorrect_to_correct": len(gains),
            "correct_to_incorrect": len(losses),
            "net_correct": len(gains) - len(losses),
            "gain_sample_ids": gains,
            "loss_sample_ids": losses,
        }

    case_analysis = run["analysis"]["cases"][candidate]
    return {
        "candidate": candidate,
        "input_sha256": run["input_sha256"],
        "primary": case_analysis["primary"],
        "vs_parent": case_analysis["vs_parent"],
        "screen": case_analysis["screen"],
        "ready_for_development_registration": case_analysis.get(
            "candidate_ready_for_development_registration", False
        ),
        "generation_surface_diagnosis": generation,
        "structured_flip_diagnosis": structured,
    }


def cross_run_candidate_agreement(runs: dict[str, dict]) -> dict:
    output = {}
    labels = list(runs)
    for left_index, left_label in enumerate(labels):
        left = runs[left_label]
        left_rows = _rows_by_id(left["raw"][left["candidate"]])
        for right_label in labels[left_index + 1 :]:
            right = runs[right_label]
            right_rows = _rows_by_id(right["raw"][right["candidate"]])
            require(set(left_rows) == set(right_rows), "Cross-run sample identities differ")
            same = sum(
                left_rows[sid]["prediction"] == right_rows[sid]["prediction"] for sid in left_rows
            )
            output[f"{left_label}_vs_{right_label}"] = {
                "exact_same": same,
                "different": len(left_rows) - same,
                "samples": len(left_rows),
            }
    return output


def render_report(analysis: dict) -> str:
    lines = [
        "# W35 horizon-128 delta 缩放输出离线诊断 v1",
        "",
        "> 仅复用已保存的 332 条历史 Train-monitor 输出与原逐样本分数；0 模型 forward、0 参数更新、0 Development/Test forward。",
        "",
        "| scale | macro Δ | generation F1 Δ | short Δ | generation 改善/退化 | 内容变化下界 | 前缀边界代理 | Development登记 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, item in analysis["runs"].items():
        delta = item["vs_parent"]
        gen = item["generation_surface_diagnosis"]
        lines.append(
            f"| {label} | {delta['macro_dataset_task']:+.12f} | "
            f"{delta['answer_mode']['generation']:+.12f} | {delta['answer_mode']['short']:+.12f} | "
            f"{gen['token_f1_better']}/{gen['token_f1_worse']} | "
            f"{gen['content_changed_lower_bound']} | {gen['prefix_boundary_compatible']} | "
            f"{item['ready_for_development_registration']} |"
        )
    lines.extend(
        [
            "",
            "## 结论",
            "",
            "- 三个候选均未通过冻结 output gate，均不得登记完整 Development。",
            "- 0.375 与 0.5 的 generation 变化几乎都不是纯大小写/标点变化，前缀边界代理也极少；主要证据指向真实自回归内容漂移。",
            "- decoded output 不含 EOS log-probability，本报告不把长度或前缀变化误判为 EOS 因果；内容 token/EOS/大小写的直接候选打分证据仍以既有 token-score 诊断为准。",
            "- 缩放与输出不呈单调关系，停止继续无界搜索 delta scale；下一步应针对共享 Bridge/LoRA 梯度干扰做预注册的单变量 Train-only 优化。",
            "",
            "## 边界",
            "",
            "该 332 条集合是历史 Train-monitor，不是独立 Development/Test；本报告不晋升、不冻结、不替换模型。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--half", type=Path, required=True)
    parser.add_argument("--three-eighths", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    runs = {
        "1.0": load_run(args.full),
        "0.5": load_run(args.half),
        "0.375": load_run(args.three_eighths),
    }
    validate_shared_parent(runs)
    analysis = {
        "status": "OFFLINE_SCALE_DIAGNOSIS_COMPLETED",
        "scope": "historical_Train_monitor_not_independent",
        "sample_count_per_run": 332,
        "model_forwards": 0,
        "parameter_updates": 0,
        "development_forwards": 0,
        "test_forwards": 0,
        "runs": {label: diagnose_run(run) for label, run in runs.items()},
        "cross_scale_candidate_output_agreement": cross_run_candidate_agreement(runs),
        "decision": {
            "register_for_development": [],
            "continue_unbounded_scale_search": False,
            "reason": "All scales fail the fixed gate and autoregressive outputs are non-monotonic.",
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    analysis_path = args.output / "analysis.json"
    report_path = args.output / "report.md"
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n")
    report_path.write_text(render_report(analysis))
    completion = {
        "status": analysis["status"],
        "analysis_sha256": sha256(analysis_path),
        "report_sha256": sha256(report_path),
        "model_forwards": 0,
        "parameter_updates": 0,
        "development_forwards": 0,
        "test_forwards": 0,
    }
    (args.output / "completion.json").write_text(
        json.dumps(completion, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
