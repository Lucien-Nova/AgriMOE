#!/usr/bin/env python3
"""CPU-only aggregation after every frozen Train-only GPU prediction completes."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from agrimoe.data.stage4_cache import sha256_file
from agrimoe.evaluation.formal_vlm import score_prediction_rows
from scripts.audit_track_b_train_only_factors import (
    CONDITIONS,
    ROOT,
    SEEDS,
    public_job,
    read_jsonl,
    write_json,
)


def score_subset(records: list[dict], predictions: list[dict], answers: dict[str, str]) -> dict:
    """Never load references before a complete raw-prediction hash barrier."""
    source = {row["sample_id"]: row for row in records}
    rows = [
        {
            "sample_id": r["sample_id"],
            "question_id": r["sample_id"],
            "dataset": "PlantExpertVQA",
            "split": "train_only_factor",
            "task_category": source[r["sample_id"]]["source_category"],
            "answer_mode": r["answer_mode"],
            "options": [],
            "valid_letters": [],
            "reference": answers[r["sample_id"]],
            "prediction": r["prediction"],
        }
        for r in predictions
    ]
    if not rows:
        raise ValueError("Cannot score an empty Train-only subset")
    result = score_prediction_rows(rows)
    return {
        "count": len(rows),
        "micro_token_f1": result["micro"]["token_f1"],
        "micro_task_correct": result["micro"]["task_correct"],
    }


def verify_raw(root: Path, seed: int, records: list[dict]) -> list[dict]:
    directory = root / f"seed_{seed}_n72"
    completion = json.loads((directory / "completion.json").read_text())
    path = directory / "predictions_reference_free.jsonl"
    if (
        completion.get("status") != "TRAIN_ONLY_FACTOR_PREDICTIONS_COMPLETE"
        or completion.get("seed") != seed
        or completion.get("sample_count") != 72
        or completion.get("arm_count") != len(CONDITIONS)
        or completion.get("test_forwards") != 0
        or completion.get("parameter_updates") != 0
        or completion.get("predictions_sha256") != sha256_file(path)
    ):
        raise ValueError(f"Frozen Train-only predictions are not complete: {seed}")
    rows = read_jsonl(path)
    expected = [
        (item[0], row["sample_id"], row["answer_mode"]) for item in CONDITIONS for row in records
    ]
    if (
        len(rows) != len(expected)
        or any(
            (r.get("condition"), r.get("sample_id"), r.get("answer_mode")) != identity
            for r, identity in zip(rows, expected)
        )
        or any("answer" in r or "reference" in r for r in rows)
    ):
        raise ValueError(f"Train-only prediction order or label isolation differs: {seed}")
    return rows


def aggregate(protocol: dict, root: Path) -> dict:
    records = public_job(root, 72)
    completed = {seed: verify_raw(root, seed, records) for seed in SEEDS}
    identity = json.loads((root / "identity.json").read_text())
    private_path = root / "cohort_train_references.json"
    if (
        identity["selected_old_train_image_overlap"] != 0
        or identity["private_sha256"] != sha256_file(private_path)
        or identity["sample_count"] != 72
    ):
        raise ValueError("Private Train-only references or unseen-image identity drifted")
    private = json.loads(private_path.read_text())
    answers = {row["sample_id"]: row["reference"] for row in private["records"]}
    if len(answers) != 72 or set(answers) != {r["sample_id"] for r in records}:
        raise ValueError("Frozen Train-only answer identities differ")
    no_concept = {
        r["sample_id"] for r in records if not r["oracle_crop"] and not r["oracle_disease"]
    }
    per_seed: dict[int, dict] = {}
    for seed, rows in completed.items():
        arms: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            arms[row["condition"]].append(row)
        metrics = {}
        for label, *_ in CONDITIONS:
            raw = arms[label]
            by_mode = {
                mode: score_subset(records, [r for r in raw if r["answer_mode"] == mode], answers)
                for mode in ("generation", "short")
            }
            metrics[label] = {
                "overall": score_subset(records, raw, answers),
                "by_mode": by_mode,
                "has_oracle_concept": score_subset(
                    records, [r for r in raw if r["sample_id"] not in no_concept], answers
                ),
                "no_oracle_concept": score_subset(
                    records, [r for r in raw if r["sample_id"] in no_concept], answers
                ),
            }
        original = {r["sample_id"]: r["prediction"] for r in arms[CONDITIONS[0][0]]}
        blind = {r["sample_id"]: r["prediction"] for r in arms[CONDITIONS[1][0]]}
        per_seed[seed] = {
            "metrics": metrics,
            "A_to_B_changed_without_any_oracle_concept": sum(
                original[s] != blind[s] for s in no_concept
            ),
            "A_to_B_changed_with_oracle_concept": sum(
                original[s] != blind[s] for s in original if s not in no_concept
            ),
        }
    means = {}
    labels = [c[0] for c in CONDITIONS]
    for label in labels:
        values = [per_seed[s]["metrics"][label]["overall"]["micro_token_f1"] for s in SEEDS]
        means[label] = {"mean": mean(values), "sample_std": stdev(values), "per_seed": values}
    differences = {}
    for before, after in zip(labels, labels[1:]):
        values = [
            per_seed[s]["metrics"][after]["overall"]["micro_token_f1"]
            - per_seed[s]["metrics"][before]["overall"]["micro_token_f1"]
            for s in SEEDS
        ]
        differences[f"{before} -> {after}"] = {
            "mean": mean(values),
            "sample_std": stdev(values),
            "per_seed": values,
        }
    return {
        "status": "TRACK_B_TRAIN_ONLY_FACTOR_AGGREGATE_COMPLETE",
        "scope": "Previously unseen-to-Track-B PlantExpert Train, not Development or Retained Test",
        "sample_count_per_seed": 72,
        "seeds": list(SEEDS),
        "oracle_concept_available": 72 - len(no_concept),
        "no_oracle_concept": len(no_concept),
        "per_seed": per_seed,
        "token_f1_means": means,
        "paired_seed_differences": differences,
        "source_protocol_sha256": protocol["sha256"],
        "policy_audit": {
            "parameter_updates": 0,
            "test_forwards": 0,
            "references_opened_after_prediction_hash_barriers": True,
            "batch_size": 4,
            "true_oracle_not_deployable": True,
            "not_independent_of_other_project_models": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if sha256_file(args.protocol) != args.sha256:
        raise ValueError("Factor protocol SHA differs")
    source = json.loads(args.protocol.read_text())
    source["sha256"] = args.sha256
    if (
        source.get("status") != "TRACK_B_TRAIN_ONLY_UNSEEN_CONTRACT_FACTOR_REGISTERED"
        or source.get("test_allowed") is not False
    ):
        raise PermissionError("Wrong Train-only factor protocol")
    root = ROOT / source["output"]
    report = root / "aggregate_report.json"
    if report.exists():
        raise FileExistsError(report)
    value = aggregate(source, root)
    write_json(report, value)
    print(
        json.dumps(
            {
                "status": value["status"],
                "token_f1_means": value["token_f1_means"],
                "paired_seed_differences": value["paired_seed_differences"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
