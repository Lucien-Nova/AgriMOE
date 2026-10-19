#!/usr/bin/env python3
"""Run the one-use, frozen W35 candidate-head confirmation on GPU5.

This worker deliberately has no optimization path.  It verifies the registered
freeze and cohort before importing model-dependent modules, then performs one
inference/scoring consumption and seals all evidence before reading references.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GPU5 = "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82"
PUBLIC_FIELDS = {
    "dataset",
    "split",
    "sample_id",
    "image_path",
    "image_sha256",
    "question",
    "source_category",
    "task_id",
    "answer_mode",
    "pair_id",
}
OPTIONAL_PUBLIC_FIELDS = {"public_subtype", "image_id", "dataset_source"}
PRIVATE_REFERENCE_FIELDS = {"sample_id", "answer", "sampling_stratum", "category"}
REQUIRED_FREEZE_FILES = {
    "question_visual_head",
    "question_only_head",
    "candidates",
    "pilot_protocol",
    "frozen_bridge",
    "parent_checkpoint",
}
PREDICTION_FILES = {
    "parent": "parent_predictions.json",
    "question_only": "question_only_predictions.json",
    "question_visual": "question_visual_predictions.json",
    "question_visual_wrong_image": "question_visual_wrong_image_predictions.json",
}
INFERENCE_START = "inference_started.json"
SELECTION_AUDIT = "selection_audit.json"
PREDICTION_COMPLETION = "prediction_completion.json"
SCORING_CONSUMPTION = "scoring_consumption_started.json"


class CapacityFailed(RuntimeError):
    """GPU5 does not have the registered free-memory capacity."""


def digest(path: Path) -> str:
    """Return the SHA-256 of a file without loading it all into memory."""

    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 2**20), b""):
            value.update(block)
    return value.hexdigest()


def resolve_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def checked(spec: dict[str, Any], label: str = "artifact") -> Path:
    if not isinstance(spec, dict) or not isinstance(spec.get("path"), (str, Path)):
        raise ValueError(f"{label} must be a path/SHA-256 specification")
    path = resolve_path(spec["path"])
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    expected = spec.get("sha256")
    if not isinstance(expected, str) or digest(path) != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {path}")
    return path


def durable_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a small progress/report JSON and fsync it before publication."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def exclusive(path: Path, payload: dict[str, Any]) -> None:
    """Create a consumption marker exactly once."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PermissionError(message)


def validate_registration(config: dict[str, Any]) -> None:
    _require(
        config.get("status") == "W35_HEAD_CONFIRMATION_REGISTERED",
        "wrong W35 head confirmation registration",
    )
    _require(config.get("test_allowed") is False, "confirmation refuses Test/holdout data")
    _require(config.get("seed") == 20261004, "confirmation seed is not 20261004")
    _require(config.get("gpu_uuid") == GPU5, "confirmation is GPU5-only")
    _require(float(config.get("minimum_free_mib", 0)) >= 18000, "free-memory floor is too low")
    _require(0 < float(config.get("memory_fraction", 0)) <= 0.4, "memory fraction exceeds freeze")
    for key in ("freeze_manifest", "cohort_manifest", "output"):
        if key not in config:
            raise ValueError(f"confirmation registration lacks {key}")


def validate_freeze_manifest(config: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    manifest_path = checked(config["freeze_manifest"], "freeze manifest")
    freeze = json.loads(manifest_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "W35_HEAD_CONFIRMATION_FREEZE":
        raise PermissionError("wrong W35 head confirmation freeze status")
    files = freeze.get("files")
    if not isinstance(files, dict) or set(files) != REQUIRED_FREEZE_FILES:
        raise ValueError("freeze file set is incomplete or unexpected")
    architecture = freeze.get("architecture")
    if architecture != {"visual_dim": 256, "text_dim": 2048, "hidden_dim": 128}:
        raise ValueError("confirmation architecture differs from the registered freeze")
    parent_sha = freeze.get("parent_checkpoint_sha256")
    if not isinstance(parent_sha, str) or files["parent_checkpoint"].get("sha256") != parent_sha:
        raise ValueError("parent checkpoint SHA-256 is not consistently registered")
    for name, spec in files.items():
        checked(spec, f"freeze.{name}")
    return freeze, manifest_path


def validate_cohort_manifest(config: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    """Validate cohort status/pass and both source file identities without reading refs."""

    path = checked(config["cohort_manifest"], "cohort manifest")
    cohort = json.loads(path.read_text(encoding="utf-8"))
    if cohort.get("status") != "W35_HEAD_CONFIRMATION_COHORT_FROZEN":
        raise PermissionError("cohort is not W35_HEAD_CONFIRMATION_COHORT_FROZEN")
    if cohort.get("passed") is not True:
        raise PermissionError("cohort manifest did not explicitly pass")
    files = cohort.get("files")
    if not isinstance(files, dict) or not {"public", "references"}.issubset(files):
        raise ValueError("cohort must register public and references files")
    checked(files["public"], "cohort public")
    checked(files["references"], "cohort references")
    return cohort, path


def _forbidden_public_key(key: str) -> bool:
    lowered = key.casefold()
    return (
        lowered
        in {
            "answer",
            "answers",
            "reference",
            "references",
            "label",
            "labels",
            "target",
            "targets",
            "concept",
            "concepts",
            "sampling_stratum",
            "category",
        }
        or "answer" in lowered
        or "label" in lowered
        or "target" in lowered
    )


def validate_public_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate the label-free public cohort; no answer-like key is tolerated."""

    if not records:
        raise ValueError("confirmation cohort is empty")
    seen: set[str] = set()
    images: set[str] = set()
    result = []
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("public cohort record is not an object")
        if any(_forbidden_public_key(key) for key in row):
            raise PermissionError("public cohort contains a reference/label field")
        if not PUBLIC_FIELDS.issubset(row) or set(row) - PUBLIC_FIELDS - OPTIONAL_PUBLIC_FIELDS:
            raise ValueError("public record fields differ from the registered label-free schema")
        sample_id = str(row["sample_id"])
        image_sha = str(row["image_sha256"])
        if not sample_id or sample_id in seen:
            raise ValueError("public sample identities are not unique")
        if not image_sha or image_sha in images:
            raise ValueError("public image identities are not unique")
        if row["dataset"] != "PlantExpertVQA" or row["split"] != "train":
            raise PermissionError("confirmation cohort is not PlantExpertVQA Train")
        if row["answer_mode"] != "short" or int(row["task_id"]) not in (1, 2):
            raise PermissionError("confirmation cohort is not short Plant task 1/2")
        if not str(row["question"]).strip() or not str(row["image_path"]).strip():
            raise ValueError("public cohort question/image path is empty")
        seen.add(sample_id)
        images.add(image_sha)
        result.append(dict(row))
    return result


def load_public_records(cohort: dict[str, Any]) -> list[dict[str, Any]]:
    """Read only public rows.  This function intentionally never opens references."""

    path = checked(cohort["files"]["public"], "cohort public")
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError("cohort public file lacks records")
    return validate_public_records(records)


def load_references(
    cohort: dict[str, Any], public: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Read private references only after all prediction arms have been sealed."""

    path = checked(cohort["files"]["references"], "cohort references")
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError("cohort references file lacks records")
    public_ids = {str(row["sample_id"]) for row in public}
    result: dict[str, dict[str, Any]] = {}
    for row in records:
        if not isinstance(row, dict) or set(row) - PRIVATE_REFERENCE_FIELDS:
            raise ValueError("reference record has an unexpected field")
        if "sample_id" not in row or "answer" not in row:
            raise ValueError("reference record lacks sample_id or answer")
        sample_id = str(row["sample_id"])
        if sample_id in result or sample_id not in public_ids:
            raise ValueError("reference identities do not match public cohort")
        result[sample_id] = dict(row)
    if set(result) != public_ids:
        raise ValueError("reference cohort is not a complete public identity match")
    return result


def donor_indices(records: list[dict[str, Any]]) -> list[int]:
    """Rotate donors within public category/subtype without exposing private labels."""

    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(records):
        # A public subtype is permitted as a matching key, but is never model input.
        key = str(row.get("public_subtype", row["source_category"]))
        groups[key].append(index)
    result = list(range(len(records)))
    for group in groups.values():
        if len(group) < 2:
            raise ValueError("every donor group needs at least two distinct images")
        for position, recipient in enumerate(group):
            donor = group[(position + 1) % len(group)]
            if records[donor]["image_sha256"] == records[recipient]["image_sha256"]:
                raise ValueError("donor image identity equals recipient image identity")
            result[recipient] = donor
    return result


def build_wrong_pack(pack: dict[str, Any], donors: list[int]) -> dict[str, Any]:
    """Replace only visual tokens; recipient questions and candidate lists remain unchanged."""

    records = pack["records"]
    if len(records) != len(donors) or len(pack["visual"]) != len(records):
        raise ValueError("wrong-image pack is not aligned to recipient rows")
    if any(index < 0 or index >= len(records) for index in donors):
        raise ValueError("wrong-image donor index is outside the cohort")
    return {
        **pack,
        "visual": [pack["visual"][donor] for donor in donors],
        "question": pack["question"],
        "records": records,
    }


def require_gpu_capacity(config: dict[str, Any]) -> float:
    """Check only registered GPU5 capacity; never signal, terminate, or inspect other jobs."""

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU5:
        raise CapacityFailed("capacity-failed: CUDA_VISIBLE_DEVICES is not registered GPU5")
    import torch

    if not torch.cuda.is_available():
        raise CapacityFailed("capacity-failed: CUDA is unavailable")
    free_mib = torch.cuda.mem_get_info()[0] / 2**20
    if free_mib < float(config["minimum_free_mib"]):
        raise CapacityFailed(f"capacity-failed: GPU5 has {free_mib:.0f} MiB free")
    torch.cuda.set_per_process_memory_fraction(float(config["memory_fraction"]), device=0)
    return float(free_mib)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _verify_pilot_sources(freeze: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], Path]:
    """Verify the frozen pilot protocol and its W35 input closure."""

    pilot_path = checked(freeze["files"]["pilot_protocol"], "freeze pilot protocol")
    pilot = _load_json(pilot_path)
    if pilot.get("status") != "W35_CANDIDATE_HEAD_CORRECTED_PHASE_REGISTERED":
        raise PermissionError("frozen pilot protocol is not the corrected W35 protocol")
    if pilot.get("test_allowed") is not False or pilot.get("seed") != 20261004:
        raise PermissionError("frozen pilot protocol boundary changed")
    if pilot.get("parent_checkpoint_sha256") != freeze["parent_checkpoint_sha256"]:
        raise ValueError("pilot and confirmation parent checkpoint identities differ")
    for key in ("split_manifest", "frozen_config", "runtime_dependencies"):
        checked(pilot[key], f"pilot.{key}")
    feature_config = _load_json(checked(pilot["feature_config"], "pilot feature config"))
    if feature_config.get("test_allowed") is not False:
        raise PermissionError("pilot feature config allows Test")
    checked(feature_config["split_manifest"], "pilot split manifest")
    split_manifest = _load_json(checked(feature_config["split_manifest"], "pilot split manifest"))
    candidate_spec = {
        "path": resolve_path(feature_config["split_dir"]) / "candidates.json",
        "sha256": split_manifest["file_sha256"]["candidates.json"],
    }
    checked(candidate_spec, "pilot fit candidate inventory")
    for index, implementation in enumerate(pilot.get("implementation", [])):
        checked(implementation, f"pilot implementation {index}")
    for index, implementation in enumerate(feature_config.get("implementation", [])):
        checked(implementation, f"pilot feature implementation {index}")
    original_spec = checked(
        _load_json(checked(feature_config["frozen_config"], "W35 frozen config"))[
            "original_protocol"
        ],
        "W35 original protocol",
    )
    return pilot, feature_config, original_spec


def _load_candidate_inventory(
    freeze: dict[str, Any], feature_config: dict[str, Any]
) -> dict[str, list[str]]:
    freeze_path = checked(freeze["files"]["candidates"], "frozen candidates")
    frozen = _load_json(freeze_path)
    pilot_split = _load_json(checked(feature_config["split_manifest"], "pilot split manifest"))
    pilot_path = resolve_path(feature_config["split_dir"]) / "candidates.json"
    if digest(pilot_path) != pilot_split["file_sha256"].get("candidates.json"):
        raise ValueError("pilot candidate inventory identity changed")
    pilot = _load_json(pilot_path)
    if frozen.get("status") != "FIT_ONLY_CANDIDATES" or pilot != frozen:
        raise ValueError("confirmation candidates are not the frozen pilot fit inventory")
    candidates = frozen.get("candidates")
    if not isinstance(candidates, dict) or not candidates:
        raise ValueError("frozen candidate inventory is empty")
    if any(not isinstance(values, list) or not values for values in candidates.values()):
        raise ValueError("frozen candidate inventory has an invalid category")
    return {str(key): [str(value) for value in values] for key, values in candidates.items()}


def candidate_key(row: dict[str, Any], candidates: dict[str, list[str]]) -> str:
    category = str(row["source_category"])
    if category in candidates:
        return category
    task_defaults = {1: "Plant Species Identification", 2: "General Health Assessment"}
    fallback = task_defaults.get(int(row["task_id"]))
    if fallback in candidates:
        return fallback
    raise ValueError(f"no frozen fit candidate inventory for {category!r}")


def _load_frozen_heads(
    freeze: dict[str, Any], device: Any
) -> tuple[Any, Any, dict[str, dict[str, int]]]:
    import torch

    from agrimoe.models.heads.question_visual_candidate import QuestionVisualCandidateScorer

    architecture = freeze["architecture"]
    heads = {}
    for name, use_visual in (("question_only_head", False), ("question_visual_head", True)):
        payload = torch.load(
            checked(freeze["files"][name], f"freeze {name}"),
            map_location="cpu",
            weights_only=False,
        )
        if not isinstance(payload, dict) or not isinstance(payload.get("state"), dict):
            raise ValueError(f"{name} does not contain a frozen state payload")
        if payload.get("parent_checkpoint_sha256") != freeze["parent_checkpoint_sha256"]:
            raise ValueError(f"{name} parent checkpoint SHA-256 mismatch")
        head = QuestionVisualCandidateScorer(
            architecture["visual_dim"],
            architecture["text_dim"],
            architecture["hidden_dim"],
            use_visual=use_visual,
        ).to(device)
        head.load_state_dict(payload["state"], strict=True)
        head.requires_grad_(False).eval()
        heads[name] = head
    versions = {
        arm: {name: parameter._version for name, parameter in head.named_parameters()}
        for arm, head in heads.items()
    }
    return heads["question_only_head"], heads["question_visual_head"], versions


def _make_stage_samples(
    rows: list[dict[str, Any]], raw_visual: list[Any], questions: Any, semantics: Any
) -> list[Any]:
    from agrimoe.data import AgriculturalSemantics, Stage2Sample

    task_names = {
        1: "plant identification",
        2: "health assessment",
    }
    result = []
    for index, row in enumerate(rows):
        tokens = raw_visual[index]
        result.append(
            Stage2Sample(
                sample_id=row["sample_id"],
                visual_tokens=tokens.float().cpu(),
                modality_ids=semantics[index]["modality_ids"],
                semantics=AgriculturalSemantics(
                    task_id=int(row["task_id"]), task_description=task_names[int(row["task_id"])]
                ),
                text_embedding=questions[index],
                pair_id=row["pair_id"],
                token_type_ids=semantics[index]["token_type_ids"],
                token_wavelengths=semantics[index]["token_wavelengths"],
            )
        )
    return result


def _extract_raw_visual(
    rows: list[dict[str, Any]], runtime: dict[str, Any], device: Any
) -> tuple[list[Any], list[dict[str, Any]]]:
    import torch
    from torch.utils.data import DataLoader

    from scripts.build_uft_r2s_factor_cache import (
        RGBRecordDataset,
        collate_rgb,
        load_final_visual_tokenizer,
    )

    args = type("VisualArgs", (), {})()
    args.stage1_checkpoint = checked(runtime["stage1_checkpoint"], "Stage1 checkpoint")
    args.dofa_checkpoint = checked(runtime["dofa_checkpoint"], "DOFA checkpoint")
    args.dofa_source_root = Path(runtime["dofa_source_root"])
    args.u2_checkpoint = checked(runtime["u2_checkpoint"], "U2 checkpoint")
    args.r6_run_dir = checked(runtime["r6_run_config"], "R3 run config").parent
    visual, adapter, _ = load_final_visual_tokenizer(args, device)
    raw_visual: list[Any] = [None] * len(rows)
    metadata: list[dict[str, Any]] = [None] * len(rows)
    loader = DataLoader(
        RGBRecordDataset(rows), batch_size=4, shuffle=False, num_workers=0, collate_fn=collate_rgb
    )
    with torch.inference_mode():
        for indices, batch in loader:
            value = visual(batch.to(device))
            tokens = adapter(value.tokens, value.mask & (value.modality_ids == 0))
            for position, index in enumerate(indices):
                valid = value.mask[position]
                raw_visual[index] = tokens[position][valid].float().cpu()
                metadata[index] = {
                    "modality_ids": value.modality_ids[position][valid].cpu(),
                    "token_type_ids": value.token_type_ids[position][valid].cpu(),
                    "token_wavelengths": value.wavelengths[position][valid].cpu(),
                }
    del visual, adapter, value, tokens
    return raw_visual, metadata


def _feature_pack(
    model: Any, rows: list[dict[str, Any]], stages: list[Any], collator: Any, device: Any
) -> dict[str, Any]:
    import torch

    visual: list[Any] = []
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            end = start + 16
            batch = collator(stages[start:end]).to(device)
            if batch.concept_mask.any():
                raise RuntimeError("concept target entered confirmation inference")
            predictions = model.stage2_model(batch)["predictions"]
            for index in range(len(batch.task_ids)):
                raw = batch.visual_tokens[index][batch.visual_mask[index]]
                query = predictions["projected_queries"][index][predictions["query_mask"][index]]
                visual.append(torch.cat((raw, query), dim=0).half().cpu())
    return {"records": rows, "visual": visual}


def _matched_pack(
    pack: dict[str, Any], questions: Any, candidate_embeddings: dict[str, Any]
) -> dict[str, Any]:
    return {
        **pack,
        "question": questions.cpu().float(),
        "candidate_embeddings": {
            key: value.cpu().float() for key, value in candidate_embeddings.items()
        },
    }


def _prediction_rows(
    rows: list[dict[str, Any]], predictions: Iterable[str]
) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": row["sample_id"],
            "prediction": str(prediction),
            "source_category": row["source_category"],
            "task_id": int(row["task_id"]),
            "answer_mode": "short",
        }
        for row, prediction in zip(rows, predictions)
    ]


def _write_prediction(path: Path, rows: list[dict[str, Any]]) -> None:
    durable_json(path, {"status": "SEALED_REFERENCE_FREE", "records": rows})


def _score_arms(
    rows: list[dict[str, Any]],
    references: dict[str, dict[str, Any]],
    arm_rows: dict[str, list[dict[str, Any]]],
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np

    from agrimoe.evaluation.formal_vlm import paired_stratified_bootstrap, score_prediction_rows

    scored: dict[str, Any] = {}
    for arm, predictions in arm_rows.items():
        prepared = []
        for prediction, row in zip(predictions, rows):
            private = references[row["sample_id"]]
            prepared.append(
                {
                    **prediction,
                    "dataset": "PlantExpertVQA",
                    "task_category": row["source_category"],
                    "reference": private["answer"],
                    "options": [],
                    "valid_letters": [],
                }
            )
        scored[arm] = score_prediction_rows(prepared)
    score_rows = {arm: value["per_sample"] for arm, value in scored.items()}
    visual_q_bootstrap = paired_stratified_bootstrap(
        score_rows["question_visual"],
        score_rows["question_only"],
        metric="task_correct",
        repeats=2000,
        seed=seed,
        stratum_keys=("dataset", "task_category"),
    )
    by_category: dict[str, Any] = {}
    parent_by_id = {row["sample_id"]: row for row in score_rows["parent"]}
    visual_by_id = {row["sample_id"]: row for row in score_rows["question_visual"]}
    wrong_by_id = {row["sample_id"]: row for row in score_rows["question_visual_wrong_image"]}
    q_by_id = {row["sample_id"]: row for row in score_rows["question_only"]}
    groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        groups[str(row["source_category"])].append(row["sample_id"])
    for category, ids in sorted(groups.items()):

        def mean(arm: dict[str, Any], metric: str) -> float:
            return float(np.mean([float(arm[sample_id][metric]) for sample_id in ids]))

        by_category[category] = {
            "sample_count": len(ids),
            "parent_strict_accuracy": mean(parent_by_id, "task_correct"),
            "question_only_strict_accuracy": mean(q_by_id, "task_correct"),
            "question_visual_strict_accuracy": mean(visual_by_id, "task_correct"),
            "question_visual_token_f1": mean(visual_by_id, "token_f1"),
            "wrong_image_strict_accuracy": mean(wrong_by_id, "task_correct"),
            "question_visual_delta_vs_parent": mean(visual_by_id, "task_correct")
            - mean(parent_by_id, "task_correct"),
        }
    strata: dict[str, dict[str, Any]] = {}
    for row in rows:
        private = references[row["sample_id"]]
        stratum = str(
            private.get("sampling_stratum", private.get("category", row["source_category"]))
        )
        values = strata.setdefault(stratum, {"ids": []})
        values["ids"].append(row["sample_id"])
    for stratum, value in sorted(strata.items()):
        ids = value.pop("ids")
        strata[stratum] = {
            "sample_count": len(ids),
            "parent_strict_accuracy": float(
                np.mean([parent_by_id[i]["task_correct"] for i in ids])
            ),
            "question_only_strict_accuracy": float(
                np.mean([q_by_id[i]["task_correct"] for i in ids])
            ),
            "question_visual_strict_accuracy": float(
                np.mean([visual_by_id[i]["task_correct"] for i in ids])
            ),
            "question_visual_token_f1": float(np.mean([visual_by_id[i]["token_f1"] for i in ids])),
            "wrong_image_strict_accuracy": float(
                np.mean([wrong_by_id[i]["task_correct"] for i in ids])
            ),
        }
    overall = {
        arm: {
            "strict_accuracy": value["micro"]["task_correct"],
            "token_f1": value["micro"]["token_f1"],
        }
        for arm, value in scored.items()
    }
    wrong_drop = (
        overall["question_visual"]["strict_accuracy"]
        - overall["question_visual_wrong_image"]["strict_accuracy"]
    )
    delta = overall["question_visual"]["strict_accuracy"] - overall["parent"]["strict_accuracy"]
    category_gates = {
        category: value["question_visual_delta_vs_parent"] >= -0.02
        for category, value in by_category.items()
    }
    gates = {
        "short_strict_accuracy_delta_vs_parent_at_least_0_05": delta >= 0.05,
        "wrong_image_strict_accuracy_drop_at_least_0_02": wrong_drop >= 0.02,
        "each_category_vs_parent_not_down_more_than_0_02": all(category_gates.values()),
        "question_visual_over_question_only_bootstrap95_low_positive": visual_q_bootstrap[
            "ci95_lower"
        ]
        > 0,
    }
    metrics = {
        "overall": overall,
        "per_category": by_category,
        "per_private_stratum": strata,
        "paired_bootstrap_question_visual_minus_question_only": visual_q_bootstrap,
        "question_visual_delta_vs_parent": delta,
        "wrong_image_accuracy_drop": wrong_drop,
        "category_gates": category_gates,
    }
    return metrics, gates


def run(config: dict[str, Any], config_sha256: str) -> dict[str, Any] | None:
    validate_registration(config)
    freeze, freeze_path = validate_freeze_manifest(config)
    cohort, cohort_path = validate_cohort_manifest(config)
    # Public validation is allowed before capacity; refs remain unopened.
    public = load_public_records(cohort)
    donors = donor_indices(public)
    out = resolve_path(config["output"])
    if out.exists() and any(
        (out / marker).exists()
        for marker in (INFERENCE_START, SELECTION_AUDIT, SCORING_CONSUMPTION, PREDICTION_COMPLETION)
    ):
        raise FileExistsError("confirmation has already consumed its one-use marker")
    free_mib = require_gpu_capacity(config)
    if out.exists():
        raise FileExistsError(f"refusing to reuse confirmation output: {out}")
    out.mkdir(parents=True)
    exclusive(
        out / INFERENCE_START,
        {
            "status": "W35_HEAD_CONFIRMATION_INFERENCE_STARTED",
            "config_sha256": config_sha256,
            "cohort_manifest_sha256": config["cohort_manifest"]["sha256"],
        },
    )
    durable_json(
        out / SELECTION_AUDIT,
        {
            "status": "W35_HEAD_CONFIRMATION_SELECTION_SEALED",
            "donor_policy": "rotate within public subtype, otherwise source_category",
            "donor_sample_ids": [public[index]["sample_id"] for index in donors],
            "recipient_sample_ids": [row["sample_id"] for row in public],
            "private_strata_used_as_model_input": False,
            "references_read": False,
        },
    )

    # Bridge isolation is installed before any import that can load qwen_bridge.
    import torch

    from scripts.w35_frozen_runtime import install_registered_bridge

    install_registered_bridge(checked(freeze["files"]["frozen_bridge"], "frozen bridge"))
    from agrimoe.data import ConceptVocabulary, Stage2Collator, VisionLanguageBatch
    from agrimoe.evaluation.formal_vlm import build_formal_prompt
    from scripts import evaluate_uft_r2s_w29_development_raw as raw
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import run_w35_candidate_head_pilot_gpu5 as base
    from scripts.evaluate_w35_label_blind_development import checked as frozen_checked

    freeze_pilot, feature_config, original_protocol_path = _verify_pilot_sources(freeze)
    candidates = _load_candidate_inventory(freeze, feature_config)
    model_rows = [{**row, "source_category": candidate_key(row, candidates)} for row in public]
    original = _load_json(original_protocol_path)
    runtime_manifest = _load_json(
        checked(freeze_pilot["runtime_dependencies"], "pilot runtime dependencies")
    )
    if runtime_manifest.get("status") != "W35_LR_RUNTIME_DEPENDENCIES_REGISTERED":
        raise ValueError("pilot runtime dependency manifest has unexpected status")
    for dependency in runtime_manifest.get("files", []):
        checked(dependency, "pilot runtime dependency")
    parent_checkpoint_spec = original["artifacts"]["w35_checkpoint"]
    if parent_checkpoint_spec.get("sha256") != freeze["parent_checkpoint_sha256"]:
        raise ValueError("W35 parent checkpoint is not the frozen confirmation checkpoint")
    for name, artifact in original.get("artifacts", {}).items():
        checked(artifact, f"W35 original artifact {name}")
    parent_protocol = raw.w29.read_protocol(
        frozen_checked(original["artifacts"]["parent_training_protocol"])
    )
    lineage = raw.verify_training_lineage(parent_protocol)
    vocab = ConceptVocabulary.load(Path(lineage["training_inputs"]["concept_vocabulary"]["path"]))
    audit = _load_json(Path(lineage["parents"]["train_only_candidate_audit"]["path"]))
    entries = {group["key"]: group for group in audit["candidate_audit"]["groups"]}
    for task in (1, 2):
        key = f"PlantExpertVQA::{task}::short"
        if entries.get(key, {}).get("eligible_for_candidate_decoding") is not False:
            raise RuntimeError("historical Plant task candidate group is not ineligible")

    device = torch.device("cuda:0")
    model, model_audit = w35.build_frozen_w35(
        parent_protocol,
        lineage,
        original["artifacts"]["w35_checkpoint"],
        original["artifacts"]["w35_training_protocol"]["sha256"],
        device,
    )
    model.requires_grad_(False).eval()
    parent_versions = {name: parameter._version for name, parameter in model.named_parameters()}
    question_only, question_visual, head_versions = _load_frozen_heads(freeze, device)
    questions = model.encode_questions(tuple(row["question"] for row in public))
    candidate_embeddings = {
        category: model.encode_questions(tuple(values)) for category, values in candidates.items()
    }
    runtime = freeze_pilot["visual_runtime"]
    raw_visual, metadata = _extract_raw_visual(public, runtime, device)
    matched_stages = _make_stage_samples(model_rows, raw_visual, questions, metadata)
    wrong_raw_visual = [raw_visual[index] for index in donors]
    wrong_stages = _make_stage_samples(
        model_rows, wrong_raw_visual, questions, [metadata[index] for index in donors]
    )
    collator = Stage2Collator(vocab)
    matched = _feature_pack(model, model_rows, matched_stages, collator, device)
    wrong = _feature_pack(model, model_rows, wrong_stages, collator, device)
    matched = _matched_pack(matched, questions, candidate_embeddings)
    wrong = _matched_pack(wrong, questions, candidate_embeddings)
    if any(
        not torch.equal(matched["question"][i], wrong["question"][i]) for i in range(len(public))
    ):
        raise RuntimeError("wrong-image arm changed recipient question embeddings")

    parent_predictions: list[str] = []
    question_only_predictions: list[str] = []
    question_visual_predictions: list[str] = []
    wrong_predictions: list[str] = []
    with torch.inference_mode():
        for index, row in enumerate(public):
            prompt = build_formal_prompt(row["question"], answer_mode="short")
            batch = VisionLanguageBatch(
                collator([matched_stages[index]]),
                (prompt.user,),
                ("",),
                ("short",),
                ((),),
                ((),),
            ).to(device)
            parent_predictions.append(model.generate(batch, max_new_tokens=32)[0])
            completed = index + 1
            if completed % 25 == 0 or completed == len(public):
                durable_json(
                    out / "progress.json",
                    {
                        "status": "W35_HEAD_CONFIRMATION_INFERENCE_PROGRESS",
                        "parent_rows_completed": completed,
                        "parent_rows_total": len(public),
                        "references_read": False,
                    },
                )
        for start in range(0, len(public), 16):
            ids = list(range(start, min(start + 16, len(public))))
            q_logits = question_only(*base.head_batch(matched, ids, candidates, device))
            v_logits = question_visual(*base.head_batch(matched, ids, candidates, device))
            wrong_logits = question_visual(
                *base.head_batch(wrong, ids, candidates, device, wrong=False)
            )
            for offset, index in enumerate(ids):
                category = candidate_key(public[index], candidates)
                question_only_predictions.append(
                    candidates[category][int(q_logits[offset].argmax())]
                )
                question_visual_predictions.append(
                    candidates[category][int(v_logits[offset].argmax())]
                )
                wrong_predictions.append(candidates[category][int(wrong_logits[offset].argmax())])

    arms = {
        "parent": _prediction_rows(public, parent_predictions),
        "question_only": _prediction_rows(public, question_only_predictions),
        "question_visual": _prediction_rows(public, question_visual_predictions),
        "question_visual_wrong_image": _prediction_rows(public, wrong_predictions),
    }
    for arm, filename in PREDICTION_FILES.items():
        _write_prediction(out / filename, arms[arm])
    hashes = {filename: digest(out / filename) for filename in PREDICTION_FILES.values()}
    durable_json(
        out / PREDICTION_COMPLETION,
        {
            "status": "ALL_ARMS_SEALED_BEFORE_REFERENCE_READ",
            "sha256": hashes,
            "arms": list(PREDICTION_FILES),
            "references_read": False,
        },
    )
    exclusive(
        out / SCORING_CONSUMPTION,
        {
            "status": "W35_HEAD_CONFIRMATION_SCORING_CONSUMPTION_STARTED",
            "prediction_completion_sha256": digest(out / PREDICTION_COMPLETION),
            "references_read": False,
        },
    )
    references = load_references(cohort, public)
    metrics, gates = _score_arms(public, references, arms, int(config["seed"]))
    if parent_versions != {
        name: parameter._version for name, parameter in model.named_parameters()
    }:
        raise RuntimeError("frozen W35 parameter version changed")
    for arm, head in (
        ("question_only_head", question_only),
        ("question_visual_head", question_visual),
    ):
        current = {name: parameter._version for name, parameter in head.named_parameters()}
        if head_versions[arm] != current:
            raise RuntimeError("frozen head parameter version changed")
    durable_json(
        out / "model_audit.json",
        {
            "status": "FROZEN_W35_AND_HEADS_VERSION_CHECKED",
            "w35": model_audit,
            "head_parent_checkpoint_sha256": freeze["parent_checkpoint_sha256"],
            "parameter_updates": 0,
            "optimizer_steps": 0,
        },
    )
    passed = all(gates.values())
    report = {
        "status": "W35_HEAD_CONFIRMATION_COMPLETE",
        "decision": "passed_for_seed_replication"
        if passed
        else "STOP_FROZEN_HEAD_CONFIRMATION_FAILED",
        "passed_for_seed_replication": passed,
        "gates": gates,
        "metrics": metrics,
        "raw_prediction_files": PREDICTION_FILES,
        "freeze_manifest": {
            "path": str(freeze_path),
            "sha256": config["freeze_manifest"]["sha256"],
        },
        "cohort_manifest": {
            "path": str(cohort_path),
            "sha256": config["cohort_manifest"]["sha256"],
        },
        "free_mib_at_start": free_mib,
        "parameter_updates": 0,
        "optimizer_steps": 0,
        "references_read_after_prediction_seal": True,
        "parameter_versions_checked": True,
        "test_forwards": 0,
        "development_forwards": 0,
        "scope": (
            "frozen W35 PlantExpertVQA Train confirmation only; "
            "not final, paper, or all-task deployment"
        ),
        "next_action": "SEED_REPLICATION" if passed else "STOP_FROZEN_HEAD_CONFIRMATION_FAILED",
        "config_sha256": config_sha256,
    }
    durable_json(out / "confirmation_report.json", report)
    durable_json(
        out / "manifest.json",
        {
            "status": "W35_HEAD_CONFIRMATION_MANIFEST_SEALED",
            "files": {
                name: digest(out / name)
                for name in (
                    *PREDICTION_FILES.values(),
                    PREDICTION_COMPLETION,
                    SCORING_CONSUMPTION,
                    SELECTION_AUDIT,
                    "progress.json",
                    "model_audit.json",
                    "confirmation_report.json",
                )
            },
            "decision": report["decision"],
            "reference_consumption": "after_all_four_prediction_arms_sealed",
            "parameter_updates": 0,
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
    config = _load_json(args.config)
    config["config_sha256"] = args.sha256
    try:
        result = run(config, args.sha256)
    except CapacityFailed as error:
        print(json.dumps({"status": "capacity-failed", "reason": str(error)}), flush=True)
        return 2
    if result is None:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
