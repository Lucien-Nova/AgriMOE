#!/usr/bin/env python3
"""Finalize complete RS-LLaVA Test predictions without new model forwards."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from scripts import run_external_track_c_formal_test as source_runner
from scripts.external_compound_identity import for_scoring_rows


ROOT = Path(__file__).resolve().parents[1]
SOURCE_REGISTRATION = (
    ROOT
    / "configs/formal_comparisons/stage2/external_track_c_rs_llava_formal_test_v1.json"
)
SOURCE_SHA256 = "ca48d7ad38af036f2e7560781a567b6abbc53ecd2f7aade44f94c3256ab440a7"
MODEL_ID = "rs_llava"
SEEDS = (20260911, 20260912, 20260913)
TOTAL = 188743
EVIDENCE_OUTPUT = ROOT / "outputs/external_track_c_rs_llava_compound_finalize_20260920_v1"
FIXED = {
    "status": "EXTERNAL_TRACK_C_RS_LLAVA_COMPOUND_AGGREGATION_REGISTERED",
    "model_id": MODEL_ID,
    "formal_seeds": list(SEEDS),
    "sample_count_per_seed": TOTAL,
    "test_allowed": True,
    "holdout_allowed": False,
    "new_prediction_requests": 0,
    "new_model_forwards": 0,
    "parameter_updates": 0,
    "prediction_bytes_changed": 0,
    "scoring_identity": ["dataset", "split", "question_id"],
    "scorer_change": "none; sample_id replaced only in temporary scoring copies",
    "automatic_gpu_launch": False,
    "test_based_selection": False,
}


def digest(path: str | Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def checked(entry: Mapping[str, Any]) -> Path:
    path = resolve(str(entry["path"]))
    if not path.is_file():
        raise FileNotFoundError(path)
    if digest(path) != str(entry["sha256"]):
        raise ValueError(f"registered artifact changed: {path}")
    return path


def require_fields(value: Mapping[str, Any], expected: Mapping[str, Any], label: str) -> None:
    for key, wanted in expected.items():
        if type(value.get(key)) is not type(wanted) or value.get(key) != wanted:
            raise ValueError(f"{label} changed: {key}")


def load_registration(path: Path, expected_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("RS-LLaVA aggregation requires CPU-only visibility")
    path = path.resolve()
    if digest(path) != expected_sha256:
        raise ValueError("RS-LLaVA aggregation registration SHA-256 mismatch")
    config = json.loads(path.read_text())
    require_fields(config, FIXED, "fixed CPU aggregation scope")
    if checked(config["source_registration"]) != SOURCE_REGISTRATION.resolve():
        raise ValueError("aggregation references another Test registration")
    if config["source_registration"]["sha256"] != SOURCE_SHA256:
        raise ValueError("source Test registration identity changed")
    source = source_runner.load_registration(SOURCE_REGISTRATION, SOURCE_SHA256)
    if set(map(int, config.get("predictions", {}))) != set(SEEDS):
        raise ValueError("prediction registrations do not cover all formal seeds")
    if set(map(int, config.get("execution_identities", {}))) != set(SEEDS):
        raise ValueError("execution identities do not cover all formal seeds")

    required = {
        ROOT / "scripts/finalize_external_track_c_rs_llava_compound_cpu_v1.py",
        ROOT / "scripts/external_compound_identity.py",
        ROOT / "tests/test_external_track_c_rs_llava_compound_finalize_v1.py",
    }
    actual = [checked(entry).resolve() for entry in config.get("implementation", ())]
    if len(actual) != len(required) or set(actual) != required:
        raise ValueError("exact RS-LLaVA aggregation implementation closure required")
    if resolve(config["evidence_output"]) != EVIDENCE_OUTPUT:
        raise ValueError("RS-LLaVA aggregation evidence output changed")

    for seed in SEEDS:
        job = source_runner.job_for(source, seed)
        prediction = checked(config["predictions"][str(seed)])
        if prediction != (job["output"] / "predictions.jsonl").resolve():
            raise ValueError(f"seed {seed} prediction path changed")
        registered = config["predictions"][str(seed)]
        if prediction.stat().st_size != int(registered["bytes"]):
            raise ValueError(f"seed {seed} prediction byte count changed")
        if sum(1 for _ in prediction.open("rb")) != TOTAL:
            raise ValueError(f"seed {seed} prediction row count changed")

        identity_path = checked(config["execution_identities"][str(seed)])
        if identity_path != (job["output"] / "execution_identity.json").resolve():
            raise ValueError(f"seed {seed} execution identity path changed")
        summary_path = job["training"] / "formal_training_summary.json"
        expected_identity = {
            "registration_sha256": SOURCE_SHA256,
            "model_id": MODEL_ID,
            "seed": seed,
            "training_summary_sha256": digest(summary_path),
            "gpu_uuid": source["gpu_lanes"][str(seed)]["gpu_uuid"],
        }
        if json.loads(identity_path.read_text()) != expected_identity:
            raise ValueError(f"seed {seed} execution identity changed")
    return config, source


def load_samples(source: Mapping[str, Any]) -> list[Any]:
    from agrimoe.data.formal import RetainedEvaluationDataset
    from agrimoe.evaluation.formal_runner import from_retained_sample

    samples: list[Any] = []
    for entry in source["manifests"]:
        dataset = RetainedEvaluationDataset(
            source_runner.checked(entry),
            expected_manifest_sha256=entry["sha256"],
            verify_image_hashes=True,
        )
        if len(dataset) != int(entry["records"]):
            raise ValueError(f"manifest count changed: {entry['name']}")
        samples.extend(from_retained_sample(sample) for sample in dataset)
        print(f"Verified {entry['name']}: {len(dataset)}", flush=True)
    source_runner.validate_samples(samples, TOTAL)
    return samples


def read_rows(path: Path, samples: Sequence[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as stream:
        for position, line in enumerate(stream):
            if position >= len(samples) or not line.endswith("\n") or not line.strip():
                raise ValueError("blank, partial, or extra prediction row")
            row = json.loads(line)
            sample = samples[position]
            expected = {
                "sample_id": sample.sample_id,
                "question_id": sample.question_id,
                "dataset": sample.dataset,
                "split": sample.split,
                "task_category": sample.task_category,
                "question": sample.question,
                "reference": sample.reference,
                "image_paths": [str(value) for value in sample.image_paths],
                "answer_mode": sample.answer_mode,
                "options": list(sample.options),
                "valid_letters": list(sample.valid_letters),
                "image_labels": list(sample.image_labels),
                "model_id": MODEL_ID,
            }
            require_fields(row, expected, f"prediction row {position}")
            if type(row.get("prediction")) is not str:
                raise ValueError(f"prediction row {position} has an invalid prediction")
            rows.append(row)
    if len(rows) != TOTAL:
        raise ValueError("only the complete frozen prediction cohort can be summarized")
    return rows


def identity_audit(rows: Sequence[Mapping[str, Any]], scored: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(rows) != TOTAL or len(scored) != TOTAL:
        raise ValueError("only a complete prediction cohort can be audited")
    mapping = hashlib.sha256()
    seen: set[str] = set()
    for position, (source, temporary) in enumerate(zip(rows, scored)):
        if source.keys() != temporary.keys() or any(
            source[key] != temporary[key] for key in source if key != "sample_id"
        ):
            raise ValueError("temporary scoring copy changed a non-identity field")
        scoring_id = str(temporary["sample_id"])
        if scoring_id in seen:
            raise ValueError("duplicate compound scoring identity")
        seen.add(scoring_id)
        mapping.update(
            (
                json.dumps(
                    {
                        "position": position,
                        "source_sample_id": source["sample_id"],
                        "scoring_sample_id": scoring_id,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            ).encode()
        )
    return {
        "sample_count": len(rows),
        "compound_unique_count": len(seen),
        "source_sample_id_unique_count": len({row["sample_id"] for row in rows}),
        "identity_mapping_sha256": mapping.hexdigest(),
        "source_order_preserved": True,
        "only_scoring_copy_sample_id_changed": True,
        "scorer_numeric_and_task_grouping_unchanged": True,
    }


def score_complete(rows: list[dict[str, Any]], scorer: Any) -> dict[str, Any]:
    metrics = {key: value for key, value in scorer(rows).items() if key != "per_sample"}
    metrics["by_dataset"] = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        result = scorer([row for row in rows if row["dataset"] == dataset])
        metrics["by_dataset"][dataset] = {
            key: value for key, value in result.items() if key != "per_sample"
        }
    return metrics


def atomic_new_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".compound_cpu.tmp")
    if path.exists() or temporary.exists():
        raise FileExistsError(f"refusing to replace aggregation artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("x") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def mean_sd(values: Sequence[float]) -> dict[str, float]:
    if len(values) != len(SEEDS):
        raise ValueError("three formal seeds are required for aggregation")
    return {"mean": statistics.fmean(values), "sample_std": statistics.stdev(values)}


def aggregate_summaries(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"seeds": list(SEEDS), "sample_count_per_seed": TOTAL}
    for section in ("macro_task", "micro", "bbox"):
        blocks = [summary["metrics"][section] for summary in summaries]
        keys = sorted(
            key
            for key in set.intersection(*(set(block) for block in blocks))
            if key != "sample_count" and all(type(block[key]) in {int, float} for block in blocks)
        )
        result[section] = {
            key: mean_sd([float(block[key]) for block in blocks]) for key in keys
        }
    return result


def report_markdown(aggregate: Mapping[str, Any]) -> str:
    lines = [
        "# RS-LLaVA Track C 正式 Test 三种子汇总",
        "",
        "> 三个种子均使用 188,743 条冻结 Test 预测；本次仅进行 CPU 离线评分，新增模型前向为 0。",
        "",
        "| 聚合层级 | 指标 | 三种子均值 ± 样本标准差 |",
        "|---|---|---:|",
    ]
    for section in ("macro_task", "micro", "bbox"):
        for metric, value in aggregate[section].items():
            lines.append(
                f"| {section} | {metric} | {value['mean']:.10f} ± {value['sample_std']:.10f} |"
            )
    lines.extend(
        [
            "",
            "## 边界",
            "",
            "- 原始预测文件、顺序、答案和参考答案均未改变。",
            "- 仅在临时评分副本中将 `sample_id` 替换为 `(dataset, split, question_id)` 复合键。",
            "- 未进行 Test 驱动选模、参数更新或新增 GPU 前向。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    config, source = load_registration(args.config, args.sha256)
    if EVIDENCE_OUTPUT.exists():
        raise FileExistsError(f"aggregation evidence already exists: {EVIDENCE_OUTPUT}")
    for seed in SEEDS:
        output = source_runner.job_for(source, seed)["output"]
        if (output / "formal_test_summary.json").exists() or (output / "completion.json").exists():
            raise FileExistsError(f"seed {seed} already has aggregation output")

    from agrimoe.evaluation.formal_runner import _atomic_json
    from agrimoe.evaluation.formal_vlm import score_prediction_rows

    samples = load_samples(source)
    EVIDENCE_OUTPUT.mkdir(parents=True, exist_ok=False)
    summaries: list[dict[str, Any]] = []
    for seed in SEEDS:
        job = source_runner.job_for(source, seed)
        with (job["output"] / "execution.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            source_runner.load_training(source, job)
            prediction_entry = config["predictions"][str(seed)]
            rows = read_rows(checked(prediction_entry), samples)
            scoring_rows = for_scoring_rows(rows)
            audit = identity_audit(rows, scoring_rows)
            print(f"seed {seed}: integrity verified; CPU scoring", flush=True)
            metrics = score_complete(scoring_rows, score_prediction_rows)
            load_registration(args.config, args.sha256)
            identity = json.loads(
                checked(config["execution_identities"][str(seed)]).read_text()
            )
            report = {
                "status": "EXTERNAL_TRACK_C_RETAINED_COMPLETED",
                "identity": identity,
                "model_id": MODEL_ID,
                "seed": seed,
                "sample_count": TOTAL,
                "metrics": metrics,
                "predictions_sha256": prediction_entry["sha256"],
                "policy_audit": {
                    "optimizer_steps": 0,
                    "parameter_updates": 0,
                    "test_based_selection": False,
                    "holdout_used": False,
                },
                "aggregation_repair": {
                    "config_sha256": args.sha256,
                    "scoring_identity": FIXED["scoring_identity"],
                    "new_prediction_requests": 0,
                    "new_model_forwards": 0,
                    "parameter_updates": 0,
                    "prediction_bytes_changed": 0,
                    **audit,
                },
            }
            audit_path = EVIDENCE_OUTPUT / f"seed_{seed}_identity_audit.json"
            _atomic_json(audit_path, audit)
            summary_path = job["output"] / "formal_test_summary.json"
            atomic_new_json(summary_path, report)
            completion = {
                "status": "COMPLETED",
                "model_id": MODEL_ID,
                "seed": seed,
                "sample_count": TOTAL,
                "formal_summary_sha256": digest(summary_path),
                "predictions_sha256": prediction_entry["sha256"],
                "identity_audit_sha256": digest(audit_path),
                "new_model_forwards": 0,
                "new_prediction_requests": 0,
                "parameter_updates": 0,
            }
            atomic_new_json(job["output"] / "completion.json", completion)
            _atomic_json(
                job["output"] / "status.json",
                {
                    "status": "COMPLETED",
                    "identity": identity,
                    "completed_predictions": TOTAL,
                    "total_predictions": TOTAL,
                    "parameter_updates": 0,
                    "aggregation_config_sha256": args.sha256,
                },
            )
            summaries.append(report)
            print(f"seed {seed}: summary completed", flush=True)

    aggregate = aggregate_summaries(summaries)
    aggregate_payload = {
        "status": "EXTERNAL_TRACK_C_RS_LLAVA_THREE_SEED_COMPLETED",
        "model_id": MODEL_ID,
        "config_sha256": args.sha256,
        "aggregate": aggregate,
        "per_seed": [
            {
                "seed": summary["seed"],
                "formal_summary": {
                    "path": str(
                        source_runner.job_for(source, int(summary["seed"]))["output"]
                        / "formal_test_summary.json"
                    ),
                    "sha256": digest(
                        source_runner.job_for(source, int(summary["seed"]))["output"]
                        / "formal_test_summary.json"
                    ),
                },
            }
            for summary in summaries
        ],
        "policy_audit": {
            "new_model_forwards": 0,
            "new_prediction_requests": 0,
            "parameter_updates": 0,
            "prediction_bytes_changed": 0,
            "test_based_selection": False,
        },
    }
    atomic_new_json(EVIDENCE_OUTPUT / "aggregate.json", aggregate_payload)
    (EVIDENCE_OUTPUT / "report.md").write_text(report_markdown(aggregate))
    _atomic_json(
        EVIDENCE_OUTPUT / "completion.json",
        {
            "status": "COMPLETED",
            "model_id": MODEL_ID,
            "formal_seeds": list(SEEDS),
            "sample_count_per_seed": TOTAL,
            "aggregate_sha256": digest(EVIDENCE_OUTPUT / "aggregate.json"),
            "report_sha256": digest(EVIDENCE_OUTPUT / "report.md"),
            "new_model_forwards": 0,
            "parameter_updates": 0,
        },
    )
    print("COMPLETED RS-LLaVA three-seed CPU aggregation", flush=True)


if __name__ == "__main__":
    main()
