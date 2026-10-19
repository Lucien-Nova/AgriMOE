#!/usr/bin/env python3
"""Fail closed when a frozen Track A/B/C comparison contract has drifted."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from typing import Any

import torch

from agrimoe.evaluation.formal_vlm import COMMON_SYSTEM_PROMPT, build_formal_prompt

DEFAULT_PRELOCK = Path(
    "configs/formal_comparisons/stage2/track_abc_prelock_v1.json"
)


def file_sha256(path: Path) -> str:
    """Return the byte-level SHA-256 used by all formal contracts."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"formal contract must be a JSON object: {path}")
    return payload


def resolve_path(project_root: Path, path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else project_root / candidate


def assert_file_identity(path: Path, expected_sha256: str) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"required non-empty artifact is missing: {path}")
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise ValueError(
            f"artifact SHA mismatch: path={path} expected={expected_sha256} actual={actual}"
        )


def _manifest_records(entry: dict[str, Any], project_root: Path) -> list[dict[str, Any]]:
    path = resolve_path(project_root, entry["path"])
    assert_file_identity(path, entry["sha256"])
    payload = load_json(path)
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"manifest records are not a list: {path}")
    if len(records) != int(entry["records"]):
        raise ValueError(f"manifest record count drifted: {path}")
    return records


def _question_ids(records: list[dict[str, Any]]) -> set[str]:
    identities = {str(row["question_id"]) for row in records}
    if len(identities) != len(records):
        raise ValueError("a frozen partition contains duplicate question IDs")
    return identities


def _training_images(records: list[dict[str, Any]]) -> set[str]:
    return {str(Path(row["image_key"]).resolve()) for row in records}


def _evaluation_images(records: list[dict[str, Any]]) -> set[str]:
    return {
        str(Path(image["path"]).resolve())
        for row in records
        for image in row.get("images", [])
    }


def verify_data_contract(contract: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """Verify identities, counts, exposure budget, disjointness, and fair parent assets."""

    if contract.get("state") != "FROZEN_TEST_SEALED":
        raise PermissionError("data contract is not in the frozen Test-sealed state")
    if contract.get("sealed_test_allowed") is not False:
        raise PermissionError("prelock validation never authorizes sealed Test forward")

    partitions: dict[str, dict[str, Any]] = {}
    for role in ("training", "calibration"):
        for entry in contract[role]["manifests"]:
            records = _manifest_records(entry, project_root)
            dataset = str(entry["dataset"])
            key = f"{dataset}::{role}"
            if key in partitions:
                raise ValueError(f"duplicate dataset partition in data contract: {key}")
            question_ids = _question_ids(records)
            image_paths = _training_images(records)
            if len(question_ids) != int(entry["unique_question_ids"]):
                raise ValueError(f"unique question count drifted: {key}")
            if len(image_paths) != int(entry["unique_image_paths"]):
                raise ValueError(f"unique image count drifted: {key}")
            partitions[key] = {
                "question_ids": question_ids,
                "image_paths": image_paths,
                "records": len(records),
            }

    sealed_total = 0
    agromind_total = 0
    seen_sealed_paths = set()
    for entry in contract["sealed_evaluation"]["manifests"]:
        if entry["path"] in seen_sealed_paths:
            raise ValueError(f"duplicate sealed manifest path: {entry['path']}")
        seen_sealed_paths.add(entry["path"])
        records = _manifest_records(entry, project_root)
        path = resolve_path(project_root, entry["path"])
        payload = load_json(path)
        expected_identity = (entry["dataset"], entry["split"], entry["role"])
        actual_identity = (payload.get("dataset"), payload.get("split"), payload.get("role"))
        if actual_identity != expected_identity:
            raise ValueError(f"sealed manifest identity drifted: {path}")
        if payload.get("retained_question_count") != len(records):
            raise ValueError(f"retained question count drifted: {path}")
        _question_ids(records)
        sealed_total += len(records)
        if entry["dataset"] == "AgroMind":
            agromind_total += len(records)
        if entry["dataset"] in {"CDDM", "PlantExpertVQA"}:
            partitions[f"{entry['dataset']}::sealed_evaluation"] = {
                "question_ids": _question_ids(records),
                "image_paths": _evaluation_images(records),
                "records": len(records),
            }
    if sealed_total != int(contract["sealed_evaluation"]["total_records"]):
        raise ValueError("sealed evaluation total count drifted")
    if agromind_total != int(contract["sealed_evaluation"]["agromind_records"]):
        raise ValueError("AgroMind retained total count drifted")

    training_records = sum(
        item["records"] for name, item in partitions.items() if name.endswith("::training")
    )
    training = contract["training"]
    if training_records != int(training["records_per_epoch"]):
        raise ValueError("Track B records-per-epoch budget does not match manifests")
    if training_records * int(training["epochs"]) != int(training["total_sample_exposures"]):
        raise ValueError("Track B total sample exposure budget is inconsistent")
    expected_updates = math.ceil(
        training_records / int(training["optimizer_budget"]["effective_batch_size"])
    )
    if expected_updates != int(training["optimizer_budget"]["updates_per_epoch"]):
        raise ValueError("Track B optimizer updates per epoch are inconsistent")
    if expected_updates * int(training["epochs"]) != int(
        training["optimizer_budget"]["total_updates"]
    ):
        raise ValueError("Track B total optimizer update budget is inconsistent")
    optimizer = training["common_optimizer"]
    expected_warmup = math.ceil(
        float(optimizer["warmup_ratio"])
        * int(training["optimizer_budget"]["total_updates"])
    )
    if expected_warmup != int(optimizer["warmup_updates"]):
        raise ValueError("Track B global warmup update count is inconsistent")
    if optimizer.get("scheduler") != "piecewise_constant_with_global_linear_warmup":
        raise ValueError("Track B scheduler contract drifted")
    if not str(optimizer.get("scheduler_definition", "")).strip():
        raise ValueError("Track B scheduler definition is missing")
    sequence_policy = training["sequence_policy"]
    if int(sequence_policy["maximum_total_tokens"]) != 1024:
        raise ValueError("Track B total-token cap drifted")
    if int(sequence_policy["maximum_answer_tokens"]) != 256:
        raise ValueError("Track B answer-token cap drifted")
    if sequence_policy.get("reference_conditioned_exception_allowed") is not False:
        raise ValueError("Track B sequence policy permits reference-conditioned exceptions")

    overlap_results = {}
    for dataset in ("CDDM", "PlantExpertVQA"):
        names = [
            f"{dataset}::training",
            f"{dataset}::calibration",
            f"{dataset}::sealed_evaluation",
        ]
        for first_index, first in enumerate(names):
            for second in names[first_index + 1 :]:
                question_overlap = len(
                    partitions[first]["question_ids"] & partitions[second]["question_ids"]
                )
                image_overlap = len(
                    partitions[first]["image_paths"] & partitions[second]["image_paths"]
                )
                key = f"{first}__{second}"
                overlap_results[key] = {
                    "question_id_overlap": question_overlap,
                    "image_path_overlap": image_overlap,
                }
                if question_overlap or image_overlap:
                    raise ValueError(f"formal data leakage detected: {key}")

    audit = contract["leakage_audit"]
    audit_path = resolve_path(project_root, audit["path"])
    assert_file_identity(audit_path, audit["sha256"])
    audit_payload = load_json(audit_path)
    if audit_payload.get("passed") is not True:
        raise ValueError("registered leakage audit did not pass")

    parent = contract["agrimoe_fair_parent"]
    checkpoint_path = resolve_path(project_root, parent["stage1_checkpoint"]["path"])
    assert_file_identity(checkpoint_path, parent["stage1_checkpoint"]["sha256"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise ValueError("Stage 1 parent checkpoint does not contain a model state")
    state_keys = tuple(str(key) for key in checkpoint["model"])
    prefix_counts = {
        prefix: sum(key.startswith(prefix) for key in state_keys)
        for prefix in parent["allowed_stage1_model_prefixes"]
    }
    if any(count == 0 for count in prefix_counts.values()):
        raise ValueError("Stage 1 parent is missing an allowed visual prefix")
    # The source checkpoint may retain training state and its decoder, but the Track B loader
    # must use the registered allowlist and is forbidden to import these sections or prefixes.
    for section in parent["forbidden_checkpoint_sections_to_import"]:
        if section not in checkpoint:
            raise ValueError(f"parent audit expected checkpoint section is absent: {section}")
    if not any(
        key.startswith(tuple(parent["forbidden_stage1_model_prefixes"]))
        for key in state_keys
    ):
        raise ValueError("parent audit cannot demonstrate decoder exclusion")

    language_root = resolve_path(project_root, parent["language_model"]["path"])
    for name, expected_sha in parent["language_model"]["files"].items():
        assert_file_identity(language_root / name, expected_sha)
    for entry in parent["forbidden_target_exposed_parents"]:
        assert_file_identity(resolve_path(project_root, entry["path"]), entry["sha256"])

    return {
        "training_records_per_epoch": training_records,
        "optimizer_updates": int(training["optimizer_budget"]["total_updates"]),
        "warmup_updates": expected_warmup,
        "scheduler": optimizer["scheduler"],
        "maximum_total_tokens": int(sequence_policy["maximum_total_tokens"]),
        "maximum_answer_tokens": int(sequence_policy["maximum_answer_tokens"]),
        "sealed_records": sealed_total,
        "agromind_records": agromind_total,
        "overlaps": overlap_results,
        "stage1_allowed_prefix_counts": prefix_counts,
    }


def verify_prompt_contract(contract: dict[str, Any], project_root: Path) -> dict[str, Any]:
    if contract.get("state") != "FROZEN_TEST_SEALED":
        raise PermissionError("prompt contract is not frozen")
    if contract.get("sealed_test_allowed") is not False:
        raise PermissionError("prompt contract improperly authorizes sealed Test")
    implementation = contract["implementation"]
    assert_file_identity(
        resolve_path(project_root, implementation["path"]), implementation["sha256"]
    )
    if contract["system_prompt"] != COMMON_SYSTEM_PROMPT:
        raise ValueError("registered system prompt drifted from implementation")

    mode_audit = {}
    for mode, specification in contract["answer_modes"].items():
        kwargs: dict[str, Any] = {"answer_mode": mode}
        if mode in {"choice", "multi_choice"}:
            kwargs.update(options=("first", "second"), valid_letters=("A", "B"))
        prompt = build_formal_prompt("Which answer is correct?", **kwargs)
        if prompt.max_new_tokens != int(specification["max_new_tokens"]):
            raise ValueError(f"max_new_tokens drifted for answer mode: {mode}")
        if specification["instruction"] not in prompt.user:
            raise ValueError(f"answer instruction drifted for answer mode: {mode}")
        mode_audit[mode] = prompt.max_new_tokens

    generation = contract["generation"]
    if generation != {
        "do_sample": False,
        "num_beams": 1,
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "repetition_penalty": 1.0,
        "seed_affects_greedy_decoding": False,
        "stop_policy": (
            "model-native EOS plus registered max_new_tokens; "
            "no answer-conditioned stopping"
        ),
    }:
        raise ValueError("deterministic generation contract drifted")
    return {"answer_mode_max_new_tokens": mode_audit}


def verify_scoring_contract(contract: dict[str, Any], project_root: Path) -> dict[str, Any]:
    if contract.get("state") != "FROZEN_TEST_SEALED":
        raise PermissionError("scoring contract is not frozen")
    if contract.get("sealed_test_allowed") is not False:
        raise PermissionError("scoring contract improperly authorizes sealed Test")
    for implementation in contract["implementations"].values():
        assert_file_identity(
            resolve_path(project_root, implementation["path"]), implementation["sha256"]
        )

    version_audit = {}
    for package, expected in contract["software_versions"].items():
        if package == "python_environment":
            continue
        actual = importlib.metadata.version(package)
        if actual != expected:
            raise ValueError(
                "formal scorer dependency drifted: "
                f"package={package} expected={expected} actual={actual}"
            )
        version_audit[package] = actual

    resources = contract["resources"]
    bert_root = resolve_path(project_root, resources["bertscore_model"]["path"])
    for name, expected_sha in resources["bertscore_model"]["files"].items():
        assert_file_identity(bert_root / name, expected_sha)
    nltk_root = resolve_path(project_root, resources["nltk_data"]["path"])
    for name in ("wordnet.zip", "omw-1.4.zip"):
        assert_file_identity(nltk_root / "corpora" / name, resources["nltk_data"][name])
    if int(contract["paired_statistics"]["bootstrap"]["replicates"]) != 10000:
        raise ValueError("formal bootstrap replicate count drifted")
    return {"software_versions": version_audit}


def validate_prelock(project_root: Path, prelock_path: Path) -> dict[str, Any]:
    """Validate all frozen contracts without granting Test access."""

    prelock = load_json(prelock_path)
    if prelock.get("state") != "PRELOCKED_TRAINING_ALLOWED_TEST_SEALED":
        raise PermissionError("Track A/B/C prelock state is invalid")
    authorization = prelock["authorization"]
    if authorization.get("sealed_test_forward_allowed") is not False:
        raise PermissionError("this prelock must not authorize a sealed Test forward")

    contracts = {}
    for name, entry in prelock["contracts"].items():
        path = resolve_path(project_root, entry["path"])
        assert_file_identity(path, entry["sha256"])
        contracts[name] = load_json(path)
    data_report = verify_data_contract(contracts["data"], project_root)
    prompt_report = verify_prompt_contract(contracts["prompt_decoding"], project_root)
    scoring_report = verify_scoring_contract(contracts["scoring_statistics"], project_root)

    prompt_sha = contracts["prompt_decoding"]["implementation"]["sha256"]
    scorer_sha = contracts["scoring_statistics"]["implementations"]["scorer"]["sha256"]
    if prompt_sha != scorer_sha:
        raise ValueError("prompt and scoring contracts reference different implementations")
    return {
        "status": "PASS_TEST_REMAINS_SEALED",
        "prelock": str(prelock_path),
        "prelock_sha256": file_sha256(prelock_path),
        "sealed_test_forward_allowed": False,
        "data": data_report,
        "prompt_decoding": prompt_report,
        "scoring_statistics": scoring_report,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--prelock", type=Path, default=DEFAULT_PRELOCK)
    parser.add_argument("--output-report", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    prelock_path = resolve_path(project_root, str(args.prelock)).resolve()
    report = validate_prelock(project_root, prelock_path)
    if args.output_report is not None:
        output = resolve_path(project_root, str(args.output_report))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
