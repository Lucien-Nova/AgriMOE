#!/usr/bin/env python3
"""Diagnose frozen D3 Router migration on a locked UFT Train-only subset."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.plant_expert import normalize_plant_expert_label
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.unified_role_gated_entity import (
    resolve_role_gated_questions,
)
from agrimoe.models.moe.entity_conditioned import attach_entity_conditioned_controller
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    build_sidecar,
    build_unified_model,
    parameter_snapshot,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W19A_TRAIN_ONLY_ROUTER_DIAGNOSIS_PREREGISTERED"
RETRY_STATUS = "W19A_TRAIN_ONLY_ROUTER_DIAGNOSIS_V2_PREREGISTERED"
LEAKAGE_SAFE_RETRY_STATUS = "W19A_TRAIN_ONLY_ROUTER_DIAGNOSIS_V3_PREREGISTERED"
ROLE_NAMES = {0: "absent", 1: "target", 2: "comparison", 3: "ambiguous"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def verify_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify all locked parents, runtime artifacts, and existing source files."""

    protocol_path = args.protocol.resolve()
    audit: dict[str, Any] = {
        "protocol": verify_file(protocol_path, args.protocol_sha256, "protocol")
    }
    protocol_document = json.loads(protocol_path.read_text())
    retry_audit = None
    if protocol_document.get("status") in {RETRY_STATUS, LEAKAGE_SAFE_RETRY_STATUS}:
        parent = protocol_document["parent_protocol"]
        parent_path = resolve_workspace_path(parent["path"])
        parent_audit = verify_file(
            parent_path, parent["sha256"], "W19-A parent protocol"
        )
        protocol = json.loads(parent_path.read_text())
        if protocol.get("status") != parent["required_status"]:
            raise ValueError("W19-A retry parent protocol status differs")
        failed_attempts = []
        for attempt in protocol_document["failed_attempts"]:
            failed_attempts.append(
                {
                    "attempt": attempt["attempt"],
                    "log": verify_file(
                        resolve_workspace_path(attempt["log"]),
                        attempt["log_sha256"],
                        f"W19-A failed attempt {attempt['attempt']} log",
                    ),
                    "selected_sample_route_forwards": attempt[
                        "selected_sample_route_forwards"
                    ],
                    "sidecar_sample_forwards": attempt["sidecar_sample_forwards"],
                    "parameter_updates": attempt["parameter_updates"],
                }
            )
        retry_audit = {
            "protocol": protocol_document,
            "parent_protocol": parent_audit,
            "failed_attempts": failed_attempts,
        }
        if "supersedes_engineering_retry" in protocol_document:
            superseded = protocol_document["supersedes_engineering_retry"]
            retry_audit["superseded_protocol"] = verify_file(
                resolve_workspace_path(superseded["path"]),
                superseded["sha256"],
                "superseded W19-A retry protocol",
            )
        protocol = dict(protocol)
        protocol["_engineering_retry"] = protocol_document
    else:
        protocol = protocol_document
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W19-A diagnosis")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W19-A output: {args.output}")
    if retry_audit is not None:
        audit["engineering_retry"] = retry_audit

    parent_audit = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parent_audit[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"parent {name} has not passed its required gate")
    audit["parents"] = parent_audit

    runtime_audit = {}
    for name, specification in protocol["runtime_inputs"].items():
        if name == "qwen_model":
            continue
        runtime_audit[name] = verify_file(
            resolve_workspace_path(specification["path"]),
            specification["sha256"],
            name,
        )
    qwen = protocol["runtime_inputs"]["qwen_model"]
    qwen_root = resolve_workspace_path(qwen["path"])
    qwen_files = {
        "config.json": qwen["config_sha256"],
        "model.safetensors.index.json": qwen["index_sha256"],
        "model-00001-of-00002.safetensors": qwen["shard_sha256"][0],
        "model-00002-of-00002.safetensors": qwen["shard_sha256"][1],
    }
    runtime_audit["qwen_model"] = {
        filename: verify_file(qwen_root / filename, expected, f"Qwen {filename}")
        for filename, expected in qwen_files.items()
    }
    audit["runtime_inputs"] = runtime_audit

    implementation_audit = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        if expected == "registered_before_implementation":
            implementation_audit[relative] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "registration": expected,
            }
        else:
            implementation_audit[relative] = verify_file(path, expected, relative)
    audit["implementation"] = implementation_audit
    return protocol, audit


def stable_rank(sample_id: str) -> str:
    return hashlib.sha256(f"w19a-router-audit-v1:{sample_id}".encode()).hexdigest()


def normalize_metric_label(value: Any) -> str | None:
    """Normalize frozen Parquet labels without feeding them into any model path."""

    if value is None or bool(pd.isna(value)):
        return None
    normalized = normalize_plant_expert_label(str(value))
    if normalized in {"", "nan", "none", "unknown"}:
        return None
    return normalized


def load_question_metadata(
    parquet_path: Path, question_ids: set[str]
) -> dict[str, dict[str, str | None]]:
    frame = pd.read_parquet(
        parquet_path,
        columns=["qa_id", "question_category", "crop", "disease"],
    )
    frame["qa_id"] = frame["qa_id"].astype(str)
    selected = frame[frame["qa_id"].isin(question_ids)]
    mapping = {
        str(record["qa_id"]): {
            "question_category": str(record["question_category"]),
            "crop": normalize_metric_label(record["crop"]),
            "disease": normalize_metric_label(record["disease"]),
        }
        for record in selected.to_dict("records")
    }
    missing = sorted(question_ids.difference(mapping))
    if missing:
        raise ValueError(f"Plant Train metadata is missing UFT questions: {missing[:4]}")
    return mapping


def select_samples(
    protocol: dict[str, Any], cache_path: Path, parquet_path: Path, manifest_path: Path
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    """Select a balanced, globally image-deduplicated subset before any model forward."""

    payload = torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)
    group = payload["groups"]["PlantExpertVQA"]
    confirmation = json.loads(manifest_path.read_text())
    confirmation_ids = {str(record["question_id"]) for record in confirmation["records"]}
    retry = protocol.get("_engineering_retry", {})
    exclude_confirmation = retry.get("status") == LEAKAGE_SAFE_RETRY_STATUS
    prefix = "stage4-PlantExpertVQA-"
    question_ids = {
        sample.stage2.sample_id.removeprefix(prefix) for sample in group
    }
    metadata = load_question_metadata(parquet_path, question_ids)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in group:
        question_id = sample.stage2.sample_id.removeprefix(prefix)
        if exclude_confirmation and question_id in confirmation_ids:
            continue
        record_metadata = metadata[question_id]
        category = str(record_metadata["question_category"])
        by_category[category].append(
            {
                "sample": sample,
                "sample_id": sample.stage2.sample_id,
                "question_id": question_id,
                "question_category": category,
                "metric_crop": record_metadata["crop"],
                "metric_disease": record_metadata["disease"],
                "pair_id": sample.stage2.pair_id,
                "rank": stable_rank(sample.stage2.sample_id),
            }
        )
    for records in by_category.values():
        records.sort(key=lambda record: (record["rank"], record["sample_id"]))

    selection = protocol["selection"]
    quota = int(selection["samples_per_category"])
    selected = []
    used_pairs: set[str] = set()
    for category in selection["question_categories"]:
        accepted = []
        for record in by_category[category]:
            if record["pair_id"] in used_pairs:
                continue
            accepted.append(record)
            used_pairs.add(record["pair_id"])
            if len(accepted) == quota:
                break
        if len(accepted) != quota:
            raise ValueError(f"category {category} cannot satisfy the locked unique-pair quota")
        selected.extend(accepted)

    overlap = sum(record["question_id"] in confirmation_ids for record in selected)
    if overlap != int(selection["w18d_confirmation_identity_overlap"]):
        raise ValueError("W19-A selected identities overlap W18-D confirmation")
    digest = hashlib.sha256()
    for record in selected:
        digest.update(f"{record['sample_id']}\n".encode())
    return payload, selected, {
        "source_group_count": len(group),
        "candidate_count_after_w18d_exclusion": sum(len(v) for v in by_category.values()),
        "selected_count": len(selected),
        "category_counts": dict(Counter(r["question_category"] for r in selected)),
        "unique_pair_count": len(used_pairs),
        "w18d_confirmation_identity_overlap": overlap,
        "selection_order_sha256": digest.hexdigest(),
        "selected_sample_ids": [record["sample_id"] for record in selected],
    }


def clone_stage2_predictions(output: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().clone()
        for name, value in output["stage2_output"]["predictions"].items()
        if isinstance(value, torch.Tensor)
    }


def clone_routes(controller: Any) -> list[torch.Tensor]:
    values = []
    for layer in controller.layers:
        probabilities = layer.router.last_probabilities
        if probabilities is None:
            raise RuntimeError("Router probabilities are unavailable after the labeled forward")
        values.append(probabilities.detach().float().cpu().clone())
    return values


@torch.no_grad()
def run_route(
    bridge: torch.nn.Module,
    controller: Any,
    batch: Any,
    override: tuple[torch.Tensor, torch.Tensor] | None,
) -> dict[str, Any]:
    """Run one route and immediately release its large answer-logit tensor."""

    context = (
        controller.predicted_entity_concepts(*override)
        if override is not None
        else nullcontext()
    )
    with context:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = bridge.forward_with_answer_logits(batch)
    result = {
        "losses": output["per_sample_language_loss"].detach().float().cpu(),
        "stage2_predictions": clone_stage2_predictions(output),
        "routes": clone_routes(controller),
    }
    del output
    return result


def stage2_bit_exact(reference: dict[str, torch.Tensor], other: dict[str, torch.Tensor]) -> bool:
    return set(reference) == set(other) and all(
        torch.equal(reference[name], other[name]) for name in reference
    )


def update_route_difference(
    aggregate: dict[str, float], reference: list[torch.Tensor], candidate: list[torch.Tensor]
) -> None:
    if len(reference) != len(candidate):
        raise ValueError("route comparison received different MoE layer counts")
    for before, after in zip(reference, candidate):
        if before.shape != after.shape:
            raise ValueError("route shape changed under a concept-only override")
        difference = (after - before).abs()
        aggregate["sum"] += float(difference.sum())
        aggregate["count"] += difference.numel()
        aggregate["maximum"] = max(aggregate["maximum"], float(difference.max()))


def accuracy_report(correct: Counter[str], total: Counter[str]) -> dict[str, Any]:
    return {
        name: {
            "correct": int(correct[name]),
            "total": int(count),
            "top1": float(correct[name] / count) if count else 0.0,
        }
        for name, count in sorted(total.items())
    }


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = verify_protocol(args)
    inputs = protocol["runtime_inputs"]
    cache_payload, selected, selection_audit = select_samples(
        protocol,
        resolve_workspace_path(inputs["uft_train_cache"]["path"]),
        resolve_workspace_path(inputs["plant_train_parquet"]["path"]),
        resolve_workspace_path(inputs["w18d_confirmation_manifest"]["path"]),
    )

    device = torch.device("cuda")
    migration_parent = json.loads(
        resolve_workspace_path(
            protocol["parents"]["unified_migration_smoke"]["path"]
        ).read_text()
    )
    model_protocol = dict(protocol)
    # The shared loader enforces the U2 tensor count registered by the hashed parent Smoke.
    model_protocol["acceptance"] = {
        "u2_bridge_tensor_count": migration_parent["model_audit"]["u2_load"][
            "loaded_tensor_count"
        ]
    }
    bridge, collator, model_audit = build_unified_model(model_protocol, device)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(inputs["concept_vocabulary"]["path"])
    )
    sidecar, sidecar_audit = build_sidecar(protocol, vocabulary, device)
    controller = attach_entity_conditioned_controller(bridge)
    modules = {"bridge": bridge, "sidecar": sidecar}
    before_parameters = parameter_snapshot(modules)

    crop_lookup = {name: index for index, name in enumerate(vocabulary.categories["crop"])}
    disease_lookup = {
        name: index for index, name in enumerate(vocabulary.categories["disease"])
    }
    all_losses: dict[str, list[float]] = {
        "oracle_annotated": [],
        "no_concept": [],
        "direct_d3": [],
    }
    route_differences = {
        "direct_d3_from_oracle": {"sum": 0.0, "count": 0.0, "maximum": 0.0},
        "direct_d3_from_no_concept": {"sum": 0.0, "count": 0.0, "maximum": 0.0},
    }
    category_crop_total: Counter[str] = Counter()
    category_disease_total: Counter[str] = Counter()
    category_crop_correct: Counter[str] = Counter()
    category_disease_correct: Counter[str] = Counter()
    role_total: Counter[str] = Counter()
    role_disease_correct: Counter[str] = Counter()
    stage2_exact = True
    all_finite = True
    batch_size = int(protocol["execution"]["batch_size"])

    for start in range(0, len(selected), batch_size):
        records = selected[start : start + batch_size]
        samples = [record["sample"] for record in records]
        batch = collator(samples).to(device)
        categories = tuple(record["question_category"] for record in records)
        questions = resolve_role_gated_questions(batch.questions, categories, vocabulary)
        with torch.no_grad():
            entity = sidecar(
                batch.stage2.visual_tokens,
                batch.stage2.visual_mask,
                batch.stage2.modality_ids,
                batch.stage2.token_type_ids,
                questions,
            )
        zero_targets = torch.zeros_like(entity.concept_targets)
        zero_mask = torch.zeros_like(entity.concept_mask)

        oracle = run_route(bridge, controller, batch, None)
        no_concept = run_route(
            bridge, controller, batch, (zero_targets, zero_mask)
        )
        direct_d3 = run_route(
            bridge,
            controller,
            batch,
            (entity.concept_targets, entity.concept_mask),
        )
        for name, route in (
            ("oracle_annotated", oracle),
            ("no_concept", no_concept),
            ("direct_d3", direct_d3),
        ):
            losses = route["losses"]
            all_losses[name].extend(losses.tolist())
            all_finite &= bool(torch.isfinite(losses).all())
            all_finite &= all(
                bool(torch.isfinite(probabilities).all())
                for probabilities in route["routes"]
            )
        stage2_exact &= stage2_bit_exact(
            oracle["stage2_predictions"], no_concept["stage2_predictions"]
        )
        stage2_exact &= stage2_bit_exact(
            oracle["stage2_predictions"], direct_d3["stage2_predictions"]
        )
        update_route_difference(
            route_differences["direct_d3_from_oracle"],
            oracle["routes"],
            direct_d3["routes"],
        )
        update_route_difference(
            route_differences["direct_d3_from_no_concept"],
            no_concept["routes"],
            direct_d3["routes"],
        )

        for offset, record in enumerate(records):
            role = ROLE_NAMES[int(questions.disease_role_ids[offset])]
            category = record["question_category"]
            metric_crop = record["metric_crop"]
            if metric_crop is not None:
                if metric_crop not in crop_lookup:
                    raise ValueError(f"offline crop label is outside vocabulary: {metric_crop}")
                category_crop_total[category] += 1
                category_crop_correct[category] += int(
                    int(entity.crop_ids[offset]) == crop_lookup[metric_crop]
                )
            metric_disease = record["metric_disease"]
            if metric_disease is not None:
                if metric_disease not in disease_lookup:
                    raise ValueError(
                        f"offline disease label is outside vocabulary: {metric_disease}"
                    )
                category_disease_total[category] += 1
                role_total[role] += 1
                disease_correct = int(
                    int(entity.disease_ids[offset]) == disease_lookup[metric_disease]
                )
                category_disease_correct[category] += disease_correct
                role_disease_correct[role] += disease_correct

        del oracle, no_concept, direct_d3, batch, entity
        completed = min(start + batch_size, len(selected))
        if completed % 24 == 0 or completed == len(selected):
            print(f"W19-A diagnosis samples={completed}/{len(selected)}", flush=True)

    after_parameters = parameter_snapshot(modules)
    gradients_created = sum(
        parameter.grad is not None
        for module in modules.values()
        for parameter in module.parameters()
    )
    mean_losses = {
        name: float(sum(values) / len(values)) for name, values in all_losses.items()
    }
    d3_minus_no = [
        d3 - no
        for d3, no in zip(all_losses["direct_d3"], all_losses["no_concept"])
    ]
    d3_minus_oracle = [
        d3 - oracle
        for d3, oracle in zip(
            all_losses["direct_d3"], all_losses["oracle_annotated"]
        )
    ]
    fraction_below_no = sum(value < 0 for value in d3_minus_no) / len(d3_minus_no)
    direct_rule = protocol["decision_rule"]["direct_d3_migration_eligible"]
    direct_eligible_checks = {
        "mean_language_loss_not_above_no_concept": mean_losses["direct_d3"]
        <= mean_losses["no_concept"],
        "fraction_language_loss_below_no_concept_at_least": fraction_below_no
        >= float(direct_rule["fraction_language_loss_below_no_concept_at_least"]),
        "all_outputs_finite": all_finite,
    }
    direct_eligible = all(direct_eligible_checks.values())

    route_report = {}
    for name, values in route_differences.items():
        route_report[name] = {
            "mean_abs_change": values["sum"] / values["count"],
            "max_abs_change": values["maximum"],
            "compared_probability_count": int(values["count"]),
        }
    expected = protocol["engineering_acceptance"]
    checks = {
        "selected_sample_count": selection_audit["selected_count"]
        == int(expected["selected_sample_count"]),
        "each_category_count": all(
            count == int(expected["each_category_count"])
            for count in selection_audit["category_counts"].values()
        )
        and len(selection_audit["category_counts"])
        == len(protocol["selection"]["question_categories"]),
        "unique_pair_count": selection_audit["unique_pair_count"]
        == int(expected["unique_pair_count"]),
        "w18d_confirmation_identity_forwards": selection_audit[
            "w18d_confirmation_identity_overlap"
        ]
        == int(expected["w18d_confirmation_identity_forwards"]),
        "parameter_updates": before_parameters == after_parameters,
        "optimizer_steps": int(expected["optimizer_steps"]) == 0,
        "parameter_gradients_created": gradients_created
        == int(expected["parameter_gradients_created"]),
        "all_stage2_predictions_bit_exact_across_routes": stage2_exact,
        "all_losses_and_router_probabilities_finite": all_finite,
    }
    engineering_passed = all(checks.values())
    crop_support = sum(category_crop_total.values())
    disease_support = sum(category_disease_total.values())
    retry_protocol = (
        artifact_audit.get("engineering_retry", {}).get("protocol")
    )
    retry_execution = retry_protocol.get("retry_execution", {}) if retry_protocol else {}
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": (
            "W19A_TRAIN_ONLY_ROUTER_DIAGNOSIS_COMPLETED"
            if engineering_passed
            else "W19A_TRAIN_ONLY_ROUTER_DIAGNOSIS_FAILED"
        ),
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "selection_audit": selection_audit,
        "model_audit": model_audit,
        "sidecar_audit": sidecar_audit,
        "entity_metrics": {
            "metric_label_source": "official PlantExpertVQA Train Parquet; offline scoring only",
            "crop_by_category": accuracy_report(
                category_crop_correct, category_crop_total
            ),
            "disease_by_category": accuracy_report(
                category_disease_correct, category_disease_total
            ),
            "disease_by_question_role": accuracy_report(
                role_disease_correct, role_total
            ),
            "crop_label_support": crop_support,
            "disease_label_support": disease_support,
            "overall_crop_top1": sum(category_crop_correct.values()) / crop_support,
            "overall_disease_top1": sum(category_disease_correct.values())
            / disease_support,
        },
        "language_metrics": {
            "mean_per_sample_loss": mean_losses,
            "direct_d3_minus_no_concept_mean_loss": float(
                sum(d3_minus_no) / len(d3_minus_no)
            ),
            "direct_d3_minus_oracle_mean_loss": float(
                sum(d3_minus_oracle) / len(d3_minus_oracle)
            ),
            "direct_d3_loss_below_no_concept_fraction": fraction_below_no,
        },
        "router_metrics": route_report,
        "decision": {
            "direct_d3_migration_eligible_checks": direct_eligible_checks,
            "direct_d3_migration_eligible": direct_eligible,
            "next": (
                "freeze direct D3 routing for a new Train-only confirmation"
                if direct_eligible
                else "design exactly one Train-only Router posterior adapter"
            ),
        },
        "engineering_checks": checks,
        "policy_audit": {
            "selected_train_samples": len(selected),
            "train_forwards": len(selected) * 3,
            "w18d_confirmation_identity_forwards": 0,
            "calibration_forwards": 0,
            "independent_holdout_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_updates": 0,
            "optimizer_steps": 0,
            "candidate_selection": False,
            "metric_labels_used_as_model_input": False,
            "engineering_retry": (
                {
                    "prior_route_forwards": sum(
                        attempt["selected_sample_route_forwards"]
                        for attempt in retry_protocol["failed_attempts"]
                    ),
                    "prior_sidecar_sample_forwards": sum(
                        attempt["sidecar_sample_forwards"]
                        for attempt in retry_protocol["failed_attempts"]
                    ),
                    "cumulative_route_forwards": retry_protocol["retry_execution"][
                        "cumulative_route_forwards_including_failed_attempts"
                    ]
                    if "cumulative_route_forwards_including_failed_attempts"
                    in retry_execution
                    else retry_execution["cumulative_route_forwards_after_success"],
                    "cumulative_sidecar_sample_forwards": retry_protocol[
                        "retry_execution"
                    ]["cumulative_sidecar_sample_forwards_including_failed_attempts"]
                    if "cumulative_sidecar_sample_forwards_including_failed_attempts"
                    in retry_execution
                    else retry_execution["cumulative_sidecar_sample_forwards_after_success"],
                }
                if retry_protocol is not None
                else None
            ),
        },
        "engineering_passed": engineering_passed,
    }
    # Preserve mmap-backed sample storage until the final selected batch is consumed.
    del cache_payload
    atomic_write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    if not engineering_passed:
        raise RuntimeError("W19-A engineering acceptance failed")


if __name__ == "__main__":
    main()
