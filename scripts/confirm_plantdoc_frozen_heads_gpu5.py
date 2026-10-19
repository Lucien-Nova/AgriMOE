#!/usr/bin/env python3
"""Consume one registered PlantDoc Train cohort with frozen W35 heads on GPU5.

There is no preparation, resume, optimization, or Test mode. Private references
are neither opened nor hashed until all four raw prediction arms are sealed.
The additional semantic metric does not alter historical formal/Test scoring.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
HELPER = importlib.import_module("scripts.confirm_w35_candidate_head_gpu5")
GPU5 = HELPER.GPU5
FREEZE_SHA256 = "a890dd8bcf5f20a7999e4d51da6d609091e376538b4d225dc69e7dcbe24faad5"
PUBLIC_FIELDS = HELPER.PUBLIC_FIELDS | {"public_subtype"}
OPTIONAL_PUBLIC_FIELDS = {"asked_crop"}
REFERENCE_FIELDS = {"sample_id", "answer", "semantic_label", "sampling_stratum", "label_provenance"}
OPTIONAL_REFERENCE_FIELDS = {"original_author_class", "source_crop_id", "image_verified_by_us"}
STRATUM_SUBTYPES = {
    "health_healthy": "health",
    "health_diseased": "health",
    "species_direct": "direct",
    "species_named_judgment": "named",
}
CATEGORY_TASKS = {"Plant Species Identification": 1, "General Health Assessment": 2}
SUBTYPE_TASKS = {"health": 2, "direct": 1, "named": 1}
DEFAULT_SUBTYPE_COUNTS = {"health": 200, "direct": 100, "named": 100}
PREDICTION_FILES = HELPER.PREDICTION_FILES
INFERENCE_START = HELPER.INFERENCE_START
SELECTION_AUDIT = HELPER.SELECTION_AUDIT
PREDICTION_COMPLETION = HELPER.PREDICTION_COMPLETION
SCORING_CONSUMPTION = HELPER.SCORING_CONSUMPTION
FEATURE_FILES = ("raw_visual_features.pt", "matched_features.pt", "wrong_image_features.pt")
SOURCE_DEPENDENCIES = (
    "scripts/confirm_plantdoc_frozen_heads_gpu5.py",
    "tests/test_confirm_plantdoc_frozen_heads_gpu5.py",
    "scripts/plantdoc_semantic_schema.py",
    "scripts/confirm_w35_candidate_head_gpu5.py",
    "scripts/w35_frozen_runtime.py",
    "scripts/evaluate_uft_r2s_w29_development_raw.py",
    "scripts/evaluate_uft_r2s_w35_answer_mode_development.py",
    "scripts/run_w35_candidate_head_pilot_gpu5.py",
    "scripts/build_uft_r2s_factor_cache.py",
    "agrimoe/evaluation/formal_vlm.py",
    "agrimoe/models/heads/question_visual_candidate.py",
)
digest = HELPER.digest
checked = HELPER.checked
resolve_path = HELPER.resolve_path
durable_json = HELPER.durable_json
exclusive = HELPER.exclusive
CapacityFailed = HELPER.CapacityFailed


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PermissionError(message)


def _spec_without_read(spec: Any, label: str) -> Path:
    """Validate a reference identity without opening even its bytes for a hash."""
    if not isinstance(spec, dict) or not isinstance(spec.get("path"), (str, Path)):
        raise ValueError(f"{label} must be a path/SHA-256 specification")
    sha = spec.get("sha256")
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError(f"{label} lacks a lowercase SHA-256")
    path = resolve_path(spec["path"])
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    return path


def _positive_counts(value: Any, keys: set[str], label: str) -> dict[str, int]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{label} has an unexpected group set")
    if any(type(n) is not int or n < 2 for n in value.values()):
        raise ValueError(f"{label} needs integer group sizes of at least two")
    return dict(value)


def registered_sizes(config: dict[str, Any]) -> tuple[int, dict[str, int]]:
    counts = _positive_counts(
        config.get("public_subtype_counts", DEFAULT_SUBTYPE_COUNTS),
        set(SUBTYPE_TASKS),
        "public_subtype_counts",
    )
    total = config.get("sample_count", 400)
    if type(total) is not int or total != sum(counts.values()):
        raise ValueError("sample_count does not match registered public subtype sizes")
    if counts["health"] % 2:
        raise ValueError("registered health diagnostic size must permit balanced labels")
    return total, counts


def cohort_subtype_counts(cohort: dict[str, Any]) -> dict[str, int]:
    """Read only registered size metadata, never individual reference labels."""
    if "strata_counts" in cohort:
        strata = _positive_counts(cohort["strata_counts"], set(STRATUM_SUBTYPES), "strata_counts")
        if strata["health_healthy"] != strata["health_diseased"]:
            raise ValueError("registered health strata are not balanced")
        counts = {key: 0 for key in SUBTYPE_TASKS}
        for key, count in strata.items():
            counts[STRATUM_SUBTYPES[key]] += count
        if "public_subtype_counts" in cohort and cohort["public_subtype_counts"] != counts:
            raise ValueError("cohort public and private registered sizes disagree")
        return counts
    return _positive_counts(
        cohort.get("public_subtype_counts"), set(SUBTYPE_TASKS), "cohort public_subtype_counts"
    )


def validate_registration(config: dict[str, Any]) -> None:
    _require(
        config.get("status") == "PLANTDOC_FROZEN_HEAD_CONFIRMATION_REGISTERED",
        "wrong PlantDoc frozen-head confirmation registration",
    )
    _require(config.get("test_allowed") is False, "confirmation refuses Test/holdout data")
    _require(config.get("seed") == 20261004, "confirmation seed is not 20261004")
    _require(config.get("gpu_uuid") == GPU5, "confirmation is GPU5-only")
    minimum = float(config.get("minimum_free_mib", 0))
    fraction = float(config.get("memory_fraction", 0))
    _require(math.isfinite(minimum) and minimum >= 18000, "free-memory floor is too low")
    _require(math.isfinite(fraction) and 0 < fraction <= 0.4, "memory fraction exceeds freeze")
    for key in ("freeze_manifest", "cohort_manifest", "output"):
        if key not in config:
            raise ValueError(f"confirmation registration lacks {key}")
    if not isinstance(config["output"], str) or not config["output"].strip():
        raise ValueError("confirmation output must be a nonempty path")
    if config["freeze_manifest"].get("sha256") != FREEZE_SHA256:
        raise PermissionError("PlantDoc confirmation requires the current a89 W35 freeze")
    registered_sizes(config)
    if "implementation" in config:
        implementation = config["implementation"]
        if not isinstance(implementation, list) or not implementation:
            raise ValueError("implementation must be a nonempty path/SHA-256 list")
        for index, spec in enumerate(implementation):
            checked(spec, f"confirmation implementation {index}")


def validate_cohort_manifest(config: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    path = checked(config["cohort_manifest"], "cohort manifest")
    cohort = HELPER._load_json(path)
    _require(
        cohort.get("status") == "PLANTDOC_TRAIN_CONFIRMATION_COHORT_FROZEN",
        "cohort is not PLANTDOC_TRAIN_CONFIRMATION_COHORT_FROZEN",
    )
    _require(cohort.get("passed") is True, "cohort manifest did not explicitly pass")
    files = cohort.get("files")
    if not isinstance(files, dict) or set(files) != {"public", "references"}:
        raise ValueError("cohort must register exactly public and references files")
    checked(files["public"], "cohort public")
    _spec_without_read(files["references"], "cohort references")
    if "files" in config and config["files"] != files:
        raise ValueError("config and cohort public/reference file specifications differ")
    total, counts = registered_sizes(config)
    if cohort.get("sample_count") != total or cohort_subtype_counts(cohort) != counts:
        raise ValueError("cohort sizes differ from registered confirmation sizes")
    if "strata_counts" in config and config["strata_counts"] != cohort.get("strata_counts"):
        raise ValueError("config and cohort registered stratum sizes differ")
    return cohort, path


def validate_public_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not records:
        raise ValueError("confirmation cohort is empty")
    seen: set[str] = set()
    images: set[str] = set()
    result = []
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("public cohort record is not an object")
        # answer_mode is public routing, not an answer; all other answer-like keys fail closed.
        if any(key != "answer_mode" and HELPER._forbidden_public_key(key) for key in row):
            raise PermissionError("public cohort contains a reference/label field")
        if not PUBLIC_FIELDS.issubset(row) or set(row) - PUBLIC_FIELDS - OPTIONAL_PUBLIC_FIELDS:
            raise ValueError("public record fields differ from the label-free PlantDoc schema")
        if row["dataset"] != "PlantDoc" or row["split"] != "train":
            raise PermissionError("confirmation cohort is not PlantDoc Train")
        if row["answer_mode"] != "short" or type(row["task_id"]) is not int:
            raise PermissionError("confirmation cohort is not short Plant task 1/2")
        category, subtype = row["source_category"], row["public_subtype"]
        if CATEGORY_TASKS.get(category) != row["task_id"]:
            raise PermissionError("public source category and common task ID differ")
        if SUBTYPE_TASKS.get(subtype) != row["task_id"]:
            raise PermissionError("public subtype and common task ID differ")
        for key in ("sample_id", "image_path", "question", "pair_id"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"public {key} must be nonempty text")
        sample_id, image_sha = row["sample_id"], row["image_sha256"]
        if sample_id in seen:
            raise ValueError("public sample identities are not unique")
        if (
            not isinstance(image_sha, str)
            or len(image_sha) != 64
            or any(c not in "0123456789abcdef" for c in image_sha)
            or image_sha in images
        ):
            raise ValueError("public image SHA-256 identities are invalid or not unique")
        if "asked_crop" in row and (
            subtype != "named"
            or not isinstance(row["asked_crop"], str)
            or not row["asked_crop"].strip()
        ):
            raise ValueError("asked_crop is permitted only as nonempty named-question metadata")
        seen.add(sample_id)
        images.add(image_sha)
        result.append(dict(row))
    return result


def load_public_records(cohort: dict[str, Any]) -> list[dict[str, Any]]:
    payload = json.loads(checked(cohort["files"]["public"], "cohort public").read_text())
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError("cohort public file lacks records")
    rows = validate_public_records(records)
    counts = dict(Counter(row["public_subtype"] for row in rows))
    if len(rows) != cohort["sample_count"] or counts != cohort_subtype_counts(cohort):
        raise ValueError("actual public cohort sizes differ from its frozen manifest")
    return rows


def donor_indices(records: list[dict[str, Any]]) -> list[int]:
    return HELPER.donor_indices(records)


def build_wrong_pack(pack: dict[str, Any], donors: list[int]) -> dict[str, Any]:
    """Rotate RAW donor image tokens/metadata, never already conditioned Query tokens."""
    rows = pack["records"]
    if any(len(pack[key]) != len(rows) for key in ("raw_visual", "metadata", "question")):
        raise ValueError("raw feature pack is not aligned")
    if len(donors) != len(rows):
        raise ValueError("wrong-image donor indices are not aligned")
    for recipient, donor in enumerate(donors):
        if type(donor) is not int or donor < 0 or donor >= len(rows):
            raise ValueError("wrong-image donor index is outside the cohort")
        if donor == recipient or rows[donor]["image_sha256"] == rows[recipient]["image_sha256"]:
            raise ValueError("wrong-image donor is not a distinct image")
        if rows[donor]["public_subtype"] != rows[recipient]["public_subtype"]:
            raise ValueError("wrong-image donor changed public subtype")
    return {
        "records": rows,
        "raw_visual": [pack["raw_visual"][index] for index in donors],
        "metadata": [pack["metadata"][index] for index in donors],
        "question": pack["question"],
    }


class LabelFreeCollator:
    """Clear concept masks and targets for Query extraction AND parent generation."""

    def __init__(self, collator: Any) -> None:
        self.collator = collator

    def __call__(self, samples: list[Any]) -> Any:
        batch = self.collator(samples)
        return replace(
            batch,
            concept_mask=batch.concept_mask.new_zeros(batch.concept_mask.shape),
            concept_targets=batch.concept_targets.new_zeros(batch.concept_targets.shape),
        )


def require_gpu_capacity(config: dict[str, Any]) -> float:
    free_mib = HELPER.require_gpu_capacity(config)
    import torch

    if torch.cuda.device_count() != 1:
        raise CapacityFailed("capacity-failed: confirmation requires exactly one visible GPU5")
    return free_mib


def verify_frozen_closure(freeze: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    pilot, feature_config, original_path = HELPER._verify_pilot_sources(freeze)
    original = HELPER._load_json(original_path)
    runtime = HELPER._load_json(
        checked(pilot["runtime_dependencies"], "pilot runtime dependencies")
    )
    if runtime.get("status") != "W35_LR_RUNTIME_DEPENDENCIES_REGISTERED":
        raise ValueError("pilot runtime dependency manifest has unexpected status")
    if not isinstance(runtime.get("files"), list) or not runtime["files"]:
        raise ValueError("pilot runtime source/model closure is empty")
    for spec in runtime["files"]:
        checked(spec, "pilot runtime dependency")
    for directory in runtime.get("directories", []):
        path = resolve_path(directory["path"])
        if sorted(item.name for item in path.iterdir() if item.is_file()) != sorted(
            directory["filenames"]
        ):
            raise ValueError("pilot runtime model directory inventory changed")
    for name, spec in original["artifacts"].items():
        checked(spec, f"W35 original artifact {name}")
    if original["artifacts"]["w35_checkpoint"]["sha256"] != freeze["parent_checkpoint_sha256"]:
        raise ValueError("W35 original checkpoint differs from the frozen parent")
    for name in ("stage1_checkpoint", "dofa_checkpoint", "u2_checkpoint", "r6_run_config"):
        checked(pilot["visual_runtime"][name], f"visual runtime {name}")
    candidates = HELPER._load_candidate_inventory(freeze, feature_config)
    expected = {"General Health Assessment": 85, "Plant Species Identification": 60}
    if {key: len(values) for key, values in candidates.items()} != expected:
        raise ValueError("frozen original candidate inventory is not health85/crop60")
    return {"pilot": pilot, "original": original, "runtime": runtime}, candidates


def seal_predictions(out: Path, rows: list[dict[str, Any]], arms: dict[str, Any]) -> None:
    if set(arms) != set(PREDICTION_FILES):
        raise ValueError("prediction seal requires exactly all four arms")
    if any((out / name).exists() for name in (*PREDICTION_FILES.values(), PREDICTION_COMPLETION)):
        raise FileExistsError("refusing to overwrite one-use sealed predictions")
    ids = [row["sample_id"] for row in rows]
    for predictions in arms.values():
        if [row["sample_id"] for row in predictions] != ids:
            raise ValueError("prediction arm is not an ordered complete public cohort match")
        if any(not isinstance(row.get("prediction"), str) for row in predictions):
            raise ValueError("raw predictions must be strings")
    for arm, filename in PREDICTION_FILES.items():
        HELPER._write_prediction(out / filename, arms[arm])
    durable_json(
        out / PREDICTION_COMPLETION,
        {
            "status": "ALL_ARMS_SEALED_BEFORE_REFERENCE_READ",
            "sha256": {name: digest(out / name) for name in PREDICTION_FILES.values()},
            "arms": list(PREDICTION_FILES),
            "sample_count": len(rows),
            "references_read": False,
        },
    )


def _verified_sealed_predictions(out: Path, public: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify all four arms without reading references or claiming another consumption."""
    if not (out / INFERENCE_START).is_file():
        raise PermissionError("scoring lacks its exclusive inference marker")
    completion = HELPER._load_json(out / PREDICTION_COMPLETION)
    if (
        completion.get("status") != "ALL_ARMS_SEALED_BEFORE_REFERENCE_READ"
        or completion.get("references_read") is not False
        or completion.get("sample_count") != len(public)
        or set(completion.get("arms", [])) != set(PREDICTION_FILES)
        or set(completion.get("sha256", {})) != set(PREDICTION_FILES.values())
    ):
        raise PermissionError("scoring requires a complete four-arm prediction seal")
    ids = [row["sample_id"] for row in public]
    arms = {}
    for arm, filename in PREDICTION_FILES.items():
        path = checked({"path": out / filename, "sha256": completion["sha256"][filename]}, arm)
        payload = HELPER._load_json(path)
        predictions = payload.get("records", [])
        if (
            payload.get("status") != "SEALED_REFERENCE_FREE"
            or [row["sample_id"] for row in predictions] != ids
        ):
            raise PermissionError("sealed prediction rows differ from the public cohort")
        arms[arm] = predictions
    return arms


def consume_sealed_predictions(out: Path, public: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify on-disk evidence and claim scoring exclusively before any reference read."""
    arms = _verified_sealed_predictions(out, public)
    exclusive(
        out / SCORING_CONSUMPTION,
        {
            "status": "PLANTDOC_SCORING_CONSUMPTION_STARTED",
            "prediction_completion_sha256": digest(out / PREDICTION_COMPLETION),
            "references_read": False,
        },
    )
    return arms


def load_references(
    cohort: dict[str, Any], public: list[dict[str, Any]], out: Path
) -> dict[str, dict[str, Any]]:
    marker = HELPER._load_json(out / SCORING_CONSUMPTION)
    if marker.get("status") != "PLANTDOC_SCORING_CONSUMPTION_STARTED" or marker.get(
        "prediction_completion_sha256"
    ) != digest(out / PREDICTION_COMPLETION):
        raise PermissionError("references require exclusive sealed scoring consumption")
    _verified_sealed_predictions(out, public)
    payload = json.loads(checked(cohort["files"]["references"], "cohort references").read_text())
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError("cohort references file lacks records")
    by_id = {row["sample_id"]: row for row in public}
    references = {}
    for row in records:
        if (
            not isinstance(row, dict)
            or not REFERENCE_FIELDS.issubset(row)
            or set(row) - REFERENCE_FIELDS - OPTIONAL_REFERENCE_FIELDS
        ):
            raise ValueError("reference fields differ from the frozen semantic schema")
        sample_id = row["sample_id"]
        if sample_id not in by_id or sample_id in references:
            raise ValueError("reference identities do not match public cohort")
        for key in ("answer", "semantic_label", "sampling_stratum"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"reference {key} must be nonempty text")
        if not isinstance(row["label_provenance"], (str, dict)) or not row["label_provenance"]:
            raise ValueError("reference label provenance is missing")
        subtype = by_id[sample_id]["public_subtype"]
        label = row["semantic_label"]
        if subtype == "health" and label not in ("healthy", "diseased"):
            raise ValueError("health semantic label must be healthy/diseased")
        if subtype == "named" and label not in ("yes", "no"):
            raise ValueError("named semantic label must be yes/no")
        if subtype == "direct" and label in ("unknown", "healthy", "diseased", "yes", "no"):
            raise ValueError("direct semantic label must be a canonical crop")
        references[sample_id] = dict(row)
    if set(references) != set(by_id):
        raise ValueError("reference cohort is not a complete public identity match")
    health_counts = Counter(
        references[row["sample_id"]]["semantic_label"]
        for row in public
        if row["public_subtype"] == "health"
    )
    if not health_counts["healthy"] or health_counts["healthy"] != health_counts["diseased"]:
        raise ValueError("frozen health diagnostic cohort must be balanced healthy/diseased")
    if "strata_counts" in cohort:
        observed = dict(Counter(row["sampling_stratum"] for row in references.values()))
        if observed != cohort["strata_counts"]:
            raise ValueError("actual reference strata differ from the frozen cohort sizes")
        for sample_id, private in references.items():
            stratum = private["sampling_stratum"]
            if STRATUM_SUBTYPES[stratum] != by_id[sample_id]["public_subtype"]:
                raise ValueError("reference sampling stratum differs from public subtype")
            if stratum.startswith("health_") and private["semantic_label"] != stratum[7:]:
                raise ValueError("reference health label differs from registered sampling stratum")
    return references


def score_arms(
    rows: list[dict[str, Any]],
    references: dict[str, dict[str, Any]],
    arms: dict[str, list[dict[str, Any]]],
    seed: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    # Deferred: the coordinator registers this source alongside the new cohort/parser.
    from agrimoe.evaluation.formal_vlm import paired_stratified_bootstrap, score_prediction_rows
    from scripts.plantdoc_semantic_schema import semantic_prediction

    ids = [row["sample_id"] for row in rows]
    if set(arms) != set(PREDICTION_FILES) or set(references) != set(ids):
        raise ValueError("scoring requires all four complete paired arms and references")
    groups = {
        subtype: [i for i, row in enumerate(rows) if row["public_subtype"] == subtype]
        for subtype in SUBTYPE_TASKS
    }
    if any(not positions for positions in groups.values()):
        raise ValueError("semantic scoring requires all three public task/subtypes")
    strict, semantic, overall, diagnostics = {}, {}, {}, {}
    for arm, predictions in arms.items():
        if [prediction["sample_id"] for prediction in predictions] != ids:
            raise ValueError("scoring arm changed sample ordering")
        prepared, parsed = [], []
        for prediction, row in zip(predictions, rows):
            private = references[row["sample_id"]]
            prepared.append(
                {
                    **prediction,
                    "dataset": "PlantDoc",
                    "task_category": row["source_category"],
                    "answer_mode": "short",
                    "reference": private["answer"],
                    "options": [],
                    "valid_letters": [],
                }
            )
            label = semantic_prediction(prediction["prediction"], dict(row))
            if not isinstance(label, str) or not label:
                raise ValueError("semantic parser must return a label or 'unknown'")
            parsed.append(
                {
                    "sample_id": row["sample_id"],
                    "dataset": "PlantDoc",
                    "public_subtype": row["public_subtype"],
                    "semantic_prediction": label,
                    "semantic_correct": float(
                        label != "unknown" and label == private["semantic_label"]
                    ),
                }
            )
        strict[arm] = score_prediction_rows(prepared)
        semantic[arm] = parsed
        correct = [value["semantic_correct"] for value in parsed]
        overall[arm] = {
            "raw_strict_accuracy": strict[arm]["micro"]["task_correct"],
            "raw_token_f1": strict[arm]["micro"]["token_f1"],
            "semantic_accuracy": sum(correct) / len(correct),
            "macro_semantic_accuracy": sum(
                sum(correct[i] for i in positions) / len(positions) for positions in groups.values()
            )
            / 3,
            "semantic_unknown_count": sum(
                value["semantic_prediction"] == "unknown" for value in parsed
            ),
        }
        class_metrics = {}
        for label in ("healthy", "diseased"):
            health = groups["health"]
            support = sum(references[ids[i]]["semantic_label"] == label for i in health)
            tp = sum(
                references[ids[i]]["semantic_label"] == label
                and parsed[i]["semantic_prediction"] == label
                for i in health
            )
            fp = sum(
                references[ids[i]]["semantic_label"] != label
                and parsed[i]["semantic_prediction"] == label
                for i in health
            )
            fn = support - tp  # Unknown predictions are false negatives, never dropped.
            precision = tp / (tp + fp) if tp + fp else 0.0
            class_metrics[label] = {
                "support": support,
                "precision": precision,
                "recall": tp / support if support else 0.0,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            }
        diagnostics[arm] = {
            "classes": class_metrics,
            "balanced_accuracy_macro_recall": sum(m["recall"] for m in class_metrics.values()) / 2,
            "macro_f1": sum(m["f1"] for m in class_metrics.values()) / 2,
        }
    per_task = {}
    for subtype, positions in groups.items():
        per_task[subtype] = {
            "sample_count": len(positions),
            "task_id": SUBTYPE_TASKS[subtype],
            "arms": {
                arm: {
                    "semantic_accuracy": sum(
                        semantic[arm][i]["semantic_correct"] for i in positions
                    )
                    / len(positions),
                    "raw_strict_accuracy": sum(
                        strict[arm]["per_sample"][i]["task_correct"] for i in positions
                    )
                    / len(positions),
                }
                for arm in arms
            },
        }
        task_arms = per_task[subtype]["arms"]
        per_task[subtype]["semantic_delta_vs_parent"] = (
            task_arms["question_visual"]["semantic_accuracy"]
            - task_arms["parent"]["semantic_accuracy"]
        )
    bootstrap = paired_stratified_bootstrap(
        semantic["question_visual"],
        semantic["question_only"],
        metric="semantic_correct",
        repeats=2000,
        seed=seed,
        stratum_keys=("public_subtype",),
    )
    # The registered primary metric weights health/direct/named equally, like the bootstrap.
    delta = (
        overall["question_visual"]["macro_semantic_accuracy"]
        - overall["parent"]["macro_semantic_accuracy"]
    )
    wrong_drop = (
        overall["question_visual"]["macro_semantic_accuracy"]
        - overall["question_visual_wrong_image"]["macro_semantic_accuracy"]
    )
    task_gates = {
        key: value["semantic_delta_vs_parent"] >= -0.02 - 1e-12 for key, value in per_task.items()
    }
    gates = {
        "overall_semantic_delta_vs_parent_at_least_0_05": delta >= 0.05 - 1e-12,
        "visual_vs_question_only_semantic_bootstrap95_lower_positive": bootstrap["ci95_lower"] > 0,
        "wrong_image_semantic_drop_at_least_0_02": wrong_drop >= 0.02 - 1e-12,
        "each_public_task_vs_parent_not_down_more_than_0_02": all(task_gates.values()),
    }
    return {
        "overall": overall,
        "per_public_task": per_task,
        "balanced_health_diagnostic": diagnostics,
        "paired_semantic_bootstrap_visual_minus_question_only": bootstrap,
        "gate_metric": "macro_semantic_accuracy_over_health_direct_named",
        "overall_semantic_delta_vs_parent": delta,
        "wrong_image_semantic_drop": wrong_drop,
        "micro_semantic_delta_vs_parent": (
            overall["question_visual"]["semantic_accuracy"] - overall["parent"]["semantic_accuracy"]
        ),
        "public_task_gates": task_gates,
        "semantic_per_sample": semantic,
        "official_raw_strict": strict,
        "semantic_metric_scope": "NEW cross-source PlantDoc metric; historical Test unchanged",
    }, gates


def _versions(module: Any) -> dict[str, int]:
    return {name: parameter._version for name, parameter in module.named_parameters()}


def run(config: dict[str, Any], config_sha256: str) -> dict[str, Any]:
    validate_registration(config)
    # Failed cohorts reject before GPU capacity, model loads, or reference-byte reads.
    cohort, cohort_path = validate_cohort_manifest(config)
    public = load_public_records(cohort)
    donors = donor_indices(public)
    out = resolve_path(config["output"])
    if out.exists():
        raise FileExistsError(f"refusing to reuse one-use confirmation output: {out}")
    freeze, freeze_path = HELPER.validate_freeze_manifest(config)
    _require(freeze.get("test_allowed") is False, "frozen parent allows Test")
    _require(freeze.get("new_head_updates_allowed") is False, "freeze allows head updates")
    closure, candidates = verify_frozen_closure(freeze)
    free_mib = require_gpu_capacity(config)
    out.mkdir(parents=True, exist_ok=False)
    exclusive(
        out / INFERENCE_START,
        {
            "status": "PLANTDOC_FROZEN_HEAD_CONFIRMATION_INFERENCE_STARTED",
            "config_sha256": config_sha256,
            "cohort_manifest_sha256": config["cohort_manifest"]["sha256"],
            "references_read": False,
        },
    )
    durable_json(
        out / SELECTION_AUDIT,
        {
            "status": "PLANTDOC_LABEL_BLIND_SELECTION_SEALED",
            "donor_policy": "deterministic one-position rotation within public_subtype",
            "donor_sample_ids": [public[index]["sample_id"] for index in donors],
            "recipient_sample_ids": [row["sample_id"] for row in public],
            "private_strata_used_as_model_input": False,
            "references_read": False,
            "source_labels_read_for_selection": False,
        },
    )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import numpy as np
    import torch

    from scripts.w35_frozen_runtime import install_registered_bridge

    install_registered_bridge(checked(freeze["files"]["frozen_bridge"], "frozen bridge"))
    from agrimoe.data import ConceptVocabulary, Stage2Collator, VisionLanguageBatch
    from agrimoe.evaluation.formal_vlm import build_formal_prompt
    from scripts import evaluate_uft_r2s_w29_development_raw as raw
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import run_w35_candidate_head_pilot_gpu5 as base

    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    original = closure["original"]
    parent_protocol = raw.w29.read_protocol(
        checked(original["artifacts"]["parent_training_protocol"], "parent training protocol")
    )
    lineage = raw.verify_training_lineage(parent_protocol)
    vocab = ConceptVocabulary.load(Path(lineage["training_inputs"]["concept_vocabulary"]["path"]))
    device = torch.device("cuda:0")
    model, model_audit = w35.build_frozen_w35(
        parent_protocol,
        lineage,
        original["artifacts"]["w35_checkpoint"],
        original["artifacts"]["w35_training_protocol"]["sha256"],
        device,
    )
    model.requires_grad_(False).eval()
    parent_versions = _versions(model)
    question_only, question_visual, head_versions = HELPER._load_frozen_heads(freeze, device)
    with torch.inference_mode():
        questions = model.encode_questions(tuple(row["question"] for row in public)).cpu()
        candidate_embeddings = {
            category: model.encode_questions(tuple(values)).cpu()
            for category, values in candidates.items()
        }
    raw_visual, metadata = HELPER._extract_raw_visual(
        public, closure["pilot"]["visual_runtime"], device
    )
    raw_pack = {
        "records": public,
        "raw_visual": raw_visual,
        "metadata": metadata,
        "question": questions,
    }
    wrong_raw = build_wrong_pack(raw_pack, donors)
    matched_stages = HELPER._make_stage_samples(public, raw_visual, questions, metadata)
    wrong_stages = HELPER._make_stage_samples(
        public, wrong_raw["raw_visual"], wrong_raw["question"], wrong_raw["metadata"]
    )
    collator = LabelFreeCollator(Stage2Collator(vocab))
    matched = HELPER._matched_pack(
        HELPER._feature_pack(model, public, matched_stages, collator, device),
        questions,
        candidate_embeddings,
    )
    # Recompute Query from donor RAW pixels + recipient question/task, then concatenate.
    wrong = HELPER._matched_pack(
        HELPER._feature_pack(model, public, wrong_stages, collator, device),
        questions,
        candidate_embeddings,
    )
    if not torch.equal(matched["question"], wrong["question"]):
        raise RuntimeError("wrong-image arm changed recipient question embeddings")
    for filename, pack in zip(FEATURE_FILES, (raw_pack, matched, wrong)):
        torch.save(pack, out / filename)
    predictions: dict[str, list[str]] = {arm: [] for arm in PREDICTION_FILES}
    with torch.inference_mode():
        for index, row in enumerate(public):
            prompt = build_formal_prompt(row["question"], answer_mode="short")
            batch = VisionLanguageBatch(
                collator([matched_stages[index]]), (prompt.user,), ("",), ("short",), ((),), ((),)
            ).to(device)
            predictions["parent"].append(model.generate(batch, max_new_tokens=32)[0])
            if (index + 1) % 25 == 0 or index + 1 == len(public):
                durable_json(
                    out / "progress.json",
                    {
                        "status": "PLANTDOC_REFERENCE_FREE_INFERENCE_PROGRESS",
                        "parent_rows_completed": index + 1,
                        "parent_rows_total": len(public),
                        "references_read": False,
                    },
                )
        for start in range(0, len(public), 16):
            ids = list(range(start, min(start + 16, len(public))))
            logits = {
                "question_only": question_only(*base.head_batch(matched, ids, candidates, device)),
                "question_visual": question_visual(
                    *base.head_batch(matched, ids, candidates, device)
                ),
                "question_visual_wrong_image": question_visual(
                    *base.head_batch(wrong, ids, candidates, device, wrong=False)
                ),
            }
            for arm, values in logits.items():
                for offset, index in enumerate(ids):
                    # Preserve the original candidate surface, including any sentence wrapper.
                    predictions[arm].append(
                        candidates[public[index]["source_category"]][int(values[offset].argmax())]
                    )
    if parent_versions != _versions(model):
        raise RuntimeError("frozen W35 parameter version changed")
    for name, head in (
        ("question_only_head", question_only),
        ("question_visual_head", question_visual),
    ):
        if head_versions[name] != _versions(head):
            raise RuntimeError("frozen head parameter version changed")
    durable_json(
        out / "model_audit.json",
        {
            "status": "FROZEN_W35_AND_HEADS_VERSION_CHECKED",
            "w35": model_audit,
            "head_parent_checkpoint_sha256": freeze["parent_checkpoint_sha256"],
            "w35_parameter_versions": parent_versions,
            "head_parameter_versions": head_versions,
            "parameter_updates": 0,
            "optimizer_steps": 0,
        },
    )
    arms = {arm: HELPER._prediction_rows(public, values) for arm, values in predictions.items()}
    seal_predictions(out, public, arms)
    arms = consume_sealed_predictions(out, public)
    references = load_references(cohort, public, out)
    metrics, gates = score_arms(public, references, arms, seed)
    passed = all(gates.values())
    report = {
        "status": "PLANTDOC_FROZEN_HEAD_CONFIRMATION_COMPLETE",
        "decision": "passed_for_seed_replication"
        if passed
        else "STOP_FROZEN_HEAD_CONFIRMATION_FAILED",
        "passed_for_seed_replication": passed,
        "gates": gates,
        "metrics": metrics,
        "raw_prediction_files": PREDICTION_FILES,
        "feature_files": list(FEATURE_FILES),
        "freeze_manifest": {
            "path": str(freeze_path),
            "sha256": config["freeze_manifest"]["sha256"],
        },
        "cohort_manifest": {
            "path": str(cohort_path),
            "sha256": config["cohort_manifest"]["sha256"],
        },
        "sample_count": len(public),
        "public_subtype_counts": cohort_subtype_counts(cohort),
        "free_mib_at_start": free_mib,
        "parameter_updates": 0,
        "optimizer_steps": 0,
        "references_read_after_prediction_seal": True,
        "parameter_versions_checked": True,
        "test_forwards": 0,
        "development_forwards": 0,
        "config_sha256": config_sha256,
        "scope": (
            "PlantDoc Train cross-source semantic confirmation only; "
            "no final/paper/deployment claim"
        ),
    }
    durable_json(out / "confirmation_report.json", report)
    durable_json(
        out / "manifest.json",
        {
            "status": "PLANTDOC_FROZEN_HEAD_CONFIRMATION_MANIFEST_SEALED",
            "files": {
                name: digest(out / name)
                for name in (
                    *PREDICTION_FILES.values(),
                    *FEATURE_FILES,
                    INFERENCE_START,
                    SELECTION_AUDIT,
                    PREDICTION_COMPLETION,
                    SCORING_CONSUMPTION,
                    "progress.json",
                    "model_audit.json",
                    "confirmation_report.json",
                )
            },
            "decision": report["decision"],
            "reference_consumption": "after_all_four_prediction_arms_sealed",
            "parameter_updates": 0,
            "optimizer_steps": 0,
        },
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("run",), required=True)
    args = parser.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("confirmation registration SHA-256 mismatch")
    config = HELPER._load_json(args.config)
    try:
        run(config, args.sha256)
    except CapacityFailed as error:
        print(json.dumps({"status": "capacity-failed", "reason": str(error)}), flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
