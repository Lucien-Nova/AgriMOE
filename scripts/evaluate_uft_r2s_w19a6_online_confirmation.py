#!/usr/bin/env python3
"""Run the one-time W19-A6 online confirmation across three D3 seeds."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet
import torch

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    Stage2Sample,
    VisionLanguageSample,
)
from agrimoe.data.plant_expert import (
    PLANT_EXPERT_TASK_TO_ID,
    normalize_plant_expert_label,
    plant_expert_task_name,
)
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.unified_role_gated_entity import (
    resolve_role_gated_questions,
)
from agrimoe.models.moe.entity_conditioned import attach_entity_conditioned_controller
from scripts.audit_uft_r2s_w19a_router_migration import (
    ROLE_NAMES,
    accuracy_report,
    run_route,
    stage2_bit_exact,
    update_route_difference,
)
from scripts.build_uft_r2s_factor_cache import text_sha256
from scripts.diagnose_uft_r2s_w19a2_visual_chain import (
    adapter_states_bit_exact,
    audit_u2_checkpoint,
    build_online_visual_path,
    make_online_batch,
)
from scripts.diagnose_uft_r2s_w19a4_online_router import (
    build_raw_rgb_batch,
    entity_outputs_finite,
)
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    build_sidecar,
    build_unified_model,
    parameter_snapshot,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W19A6_THREE_D3_SEED_ONLINE_CONFIRMATION_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Hash-audit all immutable inputs without loading checkpoint tensors."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W19-A6 confirmation")
    if args.output.resolve() != resolve_workspace_path(protocol["output"]).resolve():
        raise ValueError("W19-A6 output path differs from the preregistration")
    marker_path = resolve_workspace_path(protocol["consumption"]["marker"])
    if args.output.exists() or marker_path.exists():
        raise FileExistsError("W19-A6 output or one-time consumption marker already exists")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"parent {name} has not reached its required status")
        if specification.get("required_unconsumed") and payload["policy_audit"].get(
            "confirmation_consumed"
        ):
            raise ValueError("W19-A5 identity manifest is already marked consumed")

    runtime_inputs = {}
    skip = {"qwen_model", "d3_seed_checkpoints", "plant_root"}
    for name, specification in protocol["runtime_inputs"].items():
        if name in skip:
            continue
        runtime_inputs[name] = verify_file(
            resolve_workspace_path(specification["path"]),
            specification["sha256"],
            name,
        )
    plant_root = resolve_workspace_path(protocol["runtime_inputs"]["plant_root"]["path"])
    if not plant_root.is_dir():
        raise FileNotFoundError(plant_root)
    runtime_inputs["plant_root"] = {
        "path": str(plant_root.resolve()),
        "is_directory": True,
    }

    d3_seed_audit = []
    for specification in protocol["runtime_inputs"]["d3_seed_checkpoints"]:
        d3_seed_audit.append(
            {
                "seed": int(specification["seed"]),
                "checkpoint": verify_file(
                    resolve_workspace_path(specification["path"]),
                    specification["sha256"],
                    f"D3 seed {specification['seed']} checkpoint",
                ),
                "training_protocol": verify_file(
                    resolve_workspace_path(specification["protocol_path"]),
                    specification["protocol_sha256"],
                    f"D3 seed {specification['seed']} protocol",
                ),
                "result": verify_file(
                    resolve_workspace_path(specification["result_path"]),
                    specification["result_sha256"],
                    f"D3 seed {specification['seed']} result",
                ),
            }
        )
    runtime_inputs["d3_seed_checkpoints"] = d3_seed_audit

    qwen = protocol["runtime_inputs"]["qwen_model"]
    qwen_root = resolve_workspace_path(qwen["path"])
    qwen_files = {
        "config.json": qwen["config_sha256"],
        "model.safetensors.index.json": qwen["index_sha256"],
        "model-00001-of-00002.safetensors": qwen["shard_sha256"][0],
        "model-00002-of-00002.safetensors": qwen["shard_sha256"][1],
    }
    runtime_inputs["qwen_model"] = {
        filename: verify_file(qwen_root / filename, expected, f"Qwen {filename}")
        for filename, expected in qwen_files.items()
    }

    implementation = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        if expected == "registered_before_implementation":
            implementation[relative] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "registration": expected,
            }
        else:
            implementation[relative] = verify_file(path, expected, relative)
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime_inputs,
        "implementation": implementation,
    }


def preflight_manifest(
    protocol: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Verify identities and raw image content before the one-time marker."""

    manifest_path = resolve_workspace_path(
        protocol["parents"]["w19a5_identity_manifest"]["path"]
    )
    manifest = json.loads(manifest_path.read_text())
    records = manifest["records"]
    exclusion_hashes = set(
        resolve_workspace_path(
            protocol["runtime_inputs"]["complete_image_exclusion"]["path"]
        )
        .read_text()
        .splitlines()
    )
    hashes = {record["image_sha256"] for record in records}
    domain_categories = Counter(
        f"{record['domain']}:{record['question_category']}" for record in records
    )
    raw_verified = 0
    for record in records:
        image_path = Path(record["image_path"])
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if sha256_file(image_path) != record["image_sha256"]:
            raise ValueError(f"W19-A6 raw image changed: {image_path}")
        raw_verified += 1
    expected = protocol["acceptance"]
    checks = {
        "identity_count": len(records) == int(expected["identity_count"]),
        "domain_category_cells": len(domain_categories)
        == int(expected["domain_category_cells"]),
        "each_domain_category_count": all(
            count == int(expected["each_domain_category_count"])
            for count in domain_categories.values()
        ),
        "unique_image_sha256_count": len(hashes)
        == int(expected["unique_image_sha256_count"]),
        "selected_overlap_with_preconfirmation_exclusion": len(
            hashes.intersection(exclusion_hashes)
        )
        == int(expected["selected_overlap_with_preconfirmation_exclusion"]),
        "all_raw_images_reverified": raw_verified == len(records),
        "manifest_policy_unconsumed": not manifest["policy_audit"][
            "confirmation_consumed"
        ],
    }
    if not all(checks.values()):
        raise RuntimeError(f"W19-A6 identity preflight failed: {checks}")
    return manifest, records, {
        "checks": checks,
        "domain_category_counts": dict(sorted(domain_categories.items())),
        "raw_images_reverified": raw_verified,
        "preconfirmation_exclusion_hash_count": len(exclusion_hashes),
    }


def create_consumption_marker(
    protocol: dict[str, Any], protocol_sha256: str, manifest_sha256: str
) -> dict[str, Any]:
    """Irreversibly consume the frozen identities before answers or models are loaded."""

    marker_path = resolve_workspace_path(protocol["consumption"]["marker"])
    marker = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W19A6_CONFIRMATION_CONSUMPTION_STARTED",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": protocol_sha256,
        "manifest_sha256": manifest_sha256,
        "answer_text_loaded_before_marker": False,
        "model_modules_loaded_before_marker": 0,
        "model_forwards_before_marker": 0,
        "rerun_authorized": False,
    }
    atomic_write_json(marker_path, marker)
    return {
        "path": str(marker_path.resolve()),
        "sha256": sha256_file(marker_path),
        "payload": marker,
    }


def load_source_rows(
    protocol: dict[str, Any], manifest_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Load and hash-check answers only after the consumption marker exists."""

    selected_ids = {record["question_id"] for record in manifest_records}
    source_by_id: dict[str, dict[str, Any]] = {}
    columns = [
        "qa_id",
        "image_id",
        "image_path",
        "crop",
        "disease",
        "question_text",
        "answer",
        "question_category",
        "cognitive_level",
    ]
    path = resolve_workspace_path(protocol["runtime_inputs"]["plant_train_parquet"]["path"])
    for batch in parquet.ParquetFile(path).iter_batches(
        batch_size=25_000, columns=columns
    ):
        for row in batch.to_pylist():
            question_id = str(row["qa_id"])
            if question_id not in selected_ids:
                continue
            if question_id in source_by_id:
                raise ValueError(f"duplicate selected source question: {question_id}")
            source_by_id[question_id] = row
    if set(source_by_id) != selected_ids:
        missing = sorted(selected_ids.difference(source_by_id))
        raise ValueError(f"selected source questions are missing: {missing[:4]}")

    plant_root = resolve_workspace_path(protocol["runtime_inputs"]["plant_root"]["path"])
    joined = []
    for manifest in manifest_records:
        source = source_by_id[manifest["question_id"]]
        question = str(source["question_text"] or "").strip()
        answer = str(source["answer"] or "").strip()
        if text_sha256(question) != manifest["question_sha256"]:
            raise ValueError(f"question hash changed: {manifest['question_id']}")
        if text_sha256(answer) != manifest["answer_sha256"]:
            raise ValueError(f"answer hash changed: {manifest['question_id']}")
        if str(source["image_id"]) != manifest["image_id"]:
            raise ValueError(f"image identity changed: {manifest['question_id']}")
        image_path = (plant_root / str(source["image_path"])).resolve()
        if str(image_path) != manifest["image_path"]:
            raise ValueError(f"image path changed: {manifest['question_id']}")
        if str(source["question_category"] or "").strip() != manifest[
            "question_category"
        ]:
            raise ValueError(f"question category changed: {manifest['question_id']}")
        joined.append({**manifest, "source": source, "question": question, "answer": answer})
    return joined


def build_vlm_sample(
    record: dict[str, Any], vocabulary: ConceptVocabulary
) -> VisionLanguageSample:
    """Reconstruct frozen language supervision without any cached visual feature."""

    source = record["source"]
    task_name = plant_expert_task_name(record["question_category"])
    cognitive_level = str(source["cognitive_level"] or "").strip() or None
    task_description = task_name.replace("_", " ")
    if cognitive_level is not None:
        task_description = f"{task_description}; {cognitive_level}"

    crop = normalize_plant_expert_label(str(source["crop"] or ""))
    disease = normalize_plant_expert_label(str(source["disease"] or ""))
    crop_label = crop if crop in vocabulary.categories["crop"] else None
    disease_label = disease if disease in vocabulary.categories["disease"] else None
    if crop_label != record["crop_metric_label"]:
        raise ValueError(f"crop metadata changed: {record['question_id']}")
    if disease_label != record["disease_metric_label"]:
        raise ValueError(f"disease metadata changed: {record['question_id']}")

    semantics = AgriculturalSemantics(
        task_id=PLANT_EXPERT_TASK_TO_ID[task_name],
        task_description=task_description,
        crop=(crop_label,) if crop_label is not None else None,
        disease=(disease_label,) if disease_label is not None else None,
    )
    # Dummy tokens exist only so the standard language collator can construct task and
    # supervision fields; make_online_batch replaces them before every model forward.
    dummy_tokens = torch.zeros((196, 128), dtype=torch.float32)
    stage2 = Stage2Sample(
        sample_id=f"w19a5:{record['question_id']}",
        visual_tokens=dummy_tokens,
        modality_ids=torch.zeros(196, dtype=torch.long),
        semantics=semantics,
        pair_id=f"w19a5-image:{record['image_sha256']}",
        token_type_ids=torch.zeros(196, dtype=torch.long),
        token_wavelengths=torch.full((196,), float("nan")),
    )
    return VisionLanguageSample(
        stage2=stage2,
        question=record["question"],
        answer=record["answer"],
    )


def audit_d3_seed_metadata(protocol: dict[str, Any]) -> dict[str, Any]:
    """Prove each sidecar checkpoint follows the preregistered training seed lineage."""

    audit = {}
    for specification in protocol["runtime_inputs"]["d3_seed_checkpoints"]:
        expected_seed = int(specification["seed"])
        checkpoint = torch.load(
            resolve_workspace_path(specification["path"]),
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        training_protocol = json.loads(
            resolve_workspace_path(specification["protocol_path"]).read_text()
        )
        if checkpoint["protocol_sha256"] != specification["protocol_sha256"]:
            raise ValueError(f"D3 seed {expected_seed} checkpoint protocol differs")
        checkpoint_seed = checkpoint.get("seed")
        if checkpoint_seed is None:
            seed_exact = training_protocol.get("seed") == expected_seed
        else:
            seed_exact = int(checkpoint_seed) == expected_seed and expected_seed in set(
                training_protocol.get("new_seeds", [])
            )
        result = json.loads(resolve_workspace_path(specification["result_path"]).read_text())
        result_checkpoint_sha = result["checkpoint"]["sha256"]
        if not seed_exact or result_checkpoint_sha != specification["sha256"]:
            raise ValueError(f"D3 seed {expected_seed} lineage metadata differs")
        audit[str(expected_seed)] = {
            "checkpoint_seed_field": checkpoint_seed,
            "training_protocol_seed_exact": seed_exact,
            "candidate": checkpoint["candidate"],
            "best_epoch": int(checkpoint["best_epoch"]),
            "result_checkpoint_sha256": result_checkpoint_sha,
        }
        del checkpoint
    return audit


def build_seed_sidecars(
    protocol: dict[str, Any], vocabulary: ConceptVocabulary, device: torch.device
) -> tuple[dict[int, torch.nn.Module], dict[str, Any]]:
    sidecars = {}
    audits = {}
    for specification in protocol["runtime_inputs"]["d3_seed_checkpoints"]:
        seed = int(specification["seed"])
        seed_protocol = dict(protocol)
        seed_protocol["runtime_inputs"] = dict(protocol["runtime_inputs"])
        seed_protocol["runtime_inputs"]["d3_checkpoint"] = {
            "path": specification["path"],
            "sha256": specification["sha256"],
        }
        sidecar, sidecar_audit = build_sidecar(seed_protocol, vocabulary, device)
        sidecars[seed] = sidecar
        audits[str(seed)] = sidecar_audit
    return sidecars, audits


def update_stratified_delta(
    aggregate: dict[str, dict[str, float]], key: str, values: torch.Tensor
) -> None:
    aggregate[key]["sum"] += float(values.sum())
    aggregate[key]["count"] += values.numel()


def summarize_stratified(
    aggregate: dict[str, dict[str, float]]
) -> dict[str, dict[str, float | int]]:
    return {
        key: {
            "mean_direct_d3_minus_no_concept": values["sum"] / values["count"],
            "support": int(values["count"]),
        }
        for key, values in sorted(aggregate.items())
    }


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    manifest, manifest_records, identity_audit = preflight_manifest(protocol)
    manifest_sha256 = protocol["parents"]["w19a5_identity_manifest"]["sha256"]
    consumption_marker = create_consumption_marker(
        protocol, args.protocol_sha256, manifest_sha256
    )

    # From this point the one-time identities are irreversibly consumed even if execution fails.
    joined_records = load_source_rows(protocol, manifest_records)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    samples = [build_vlm_sample(record, vocabulary) for record in joined_records]
    d3_lineage_audit = audit_d3_seed_metadata(protocol)

    model_seed = int(protocol["execution"]["model_seed"])
    torch.manual_seed(model_seed)
    torch.cuda.manual_seed_all(model_seed)
    device = torch.device("cuda")
    u2_census = audit_u2_checkpoint(protocol)
    bridge, revision3_collator, model_audit = build_unified_model(protocol, device)
    if not hasattr(revision3_collator, "base_collator"):
        raise TypeError("Revision 3 collator does not expose its frozen base collator")
    language_collator = revision3_collator.base_collator
    visual, online_adapter, visual_audit = build_online_visual_path(protocol, device)
    adapters_exact = adapter_states_bit_exact(
        revision3_collator.rgb_adapter, online_adapter
    )
    sidecars, sidecar_audits = build_seed_sidecars(protocol, vocabulary, device)
    controller = attach_entity_conditioned_controller(bridge)

    modules = {
        "bridge": bridge,
        "visual": visual,
        "revision3_adapter": revision3_collator.rgb_adapter,
        "online_adapter": online_adapter,
        **{f"sidecar_{seed}": sidecar for seed, sidecar in sidecars.items()},
    }
    before_parameters = parameter_snapshot(modules)
    seeds = [int(value) for value in protocol["execution"]["d3_training_seeds"]]
    oracle_losses: list[float] = []
    no_concept_losses: list[float] = []
    direct_losses: dict[int, list[float]] = {seed: [] for seed in seeds}
    route_differences = {
        seed: {
            "direct_d3_from_oracle": {"sum": 0.0, "count": 0.0, "maximum": 0.0},
            "direct_d3_from_no_concept": {
                "sum": 0.0,
                "count": 0.0,
                "maximum": 0.0,
            },
        }
        for seed in seeds
    }
    domain_deltas = {
        seed: defaultdict(lambda: {"sum": 0.0, "count": 0.0}) for seed in seeds
    }
    category_deltas = {
        seed: defaultdict(lambda: {"sum": 0.0, "count": 0.0}) for seed in seeds
    }
    crop_total = {seed: Counter() for seed in seeds}
    crop_correct = {seed: Counter() for seed in seeds}
    disease_total = {seed: Counter() for seed in seeds}
    disease_correct = {seed: Counter() for seed in seeds}
    role_total = {seed: Counter() for seed in seeds}
    role_disease_correct = {seed: Counter() for seed in seeds}
    all_finite = True
    stage2_exact = True
    online_shapes_expected = True
    expected_shape = list(protocol["online_visual_chain"]["expected_token_shape"])
    batch_size = int(protocol["execution"]["batch_size"])

    for start in range(0, len(samples), batch_size):
        batch_records = joined_records[start : start + batch_size]
        batch_samples = samples[start : start + batch_size]
        language_batch = language_collator(batch_samples).to(device)
        raw_records = [
            {
                "sample_id": sample.stage2.sample_id,
                "pair_id": sample.stage2.pair_id,
                "image_path": record["image_path"],
            }
            for sample, record in zip(batch_samples, batch_records)
        ]
        raw_images = build_raw_rgb_batch(raw_records, device)
        online_batch, _ = make_online_batch(
            language_batch, visual, online_adapter, raw_images
        )
        online_shapes_expected &= (
            list(online_batch.stage2.visual_tokens.shape[1:]) == expected_shape
        )
        categories = tuple(
            record["question_category"] for record in batch_records
        )
        questions = resolve_role_gated_questions(
            online_batch.questions, categories, vocabulary
        )

        entities = {}
        with torch.no_grad():
            for seed in seeds:
                entity = sidecars[seed](
                    online_batch.stage2.visual_tokens,
                    online_batch.stage2.visual_mask,
                    online_batch.stage2.modality_ids,
                    online_batch.stage2.token_type_ids,
                    questions,
                )
                all_finite &= entity_outputs_finite(entity)
                entities[seed] = entity

        reference_entity = entities[seeds[0]]
        zero_targets = torch.zeros_like(reference_entity.concept_targets)
        zero_mask = torch.zeros_like(reference_entity.concept_mask)
        oracle = run_route(bridge, controller, online_batch, None)
        no_concept = run_route(
            bridge, controller, online_batch, (zero_targets, zero_mask)
        )
        oracle_losses.extend(oracle["losses"].tolist())
        no_concept_losses.extend(no_concept["losses"].tolist())
        all_finite &= bool(torch.isfinite(oracle["losses"]).all())
        all_finite &= bool(torch.isfinite(no_concept["losses"]).all())
        all_finite &= all(
            bool(torch.isfinite(probabilities).all())
            for route in (oracle, no_concept)
            for probabilities in route["routes"]
        )
        stage2_exact &= stage2_bit_exact(
            oracle["stage2_predictions"], no_concept["stage2_predictions"]
        )

        for seed in seeds:
            entity = entities[seed]
            direct = run_route(
                bridge,
                controller,
                online_batch,
                (entity.concept_targets, entity.concept_mask),
            )
            direct_losses[seed].extend(direct["losses"].tolist())
            all_finite &= bool(torch.isfinite(direct["losses"]).all())
            all_finite &= all(
                bool(torch.isfinite(probabilities).all())
                for probabilities in direct["routes"]
            )
            stage2_exact &= stage2_bit_exact(
                oracle["stage2_predictions"], direct["stage2_predictions"]
            )
            update_route_difference(
                route_differences[seed]["direct_d3_from_oracle"],
                oracle["routes"],
                direct["routes"],
            )
            update_route_difference(
                route_differences[seed]["direct_d3_from_no_concept"],
                no_concept["routes"],
                direct["routes"],
            )
            deltas = direct["losses"] - no_concept["losses"]
            for offset, record in enumerate(batch_records):
                update_stratified_delta(
                    domain_deltas[seed], record["domain"], deltas[offset : offset + 1]
                )
                update_stratified_delta(
                    category_deltas[seed],
                    record["question_category"],
                    deltas[offset : offset + 1],
                )
                category = record["question_category"]
                role = ROLE_NAMES[int(questions.disease_role_ids[offset])]
                crop_label = record["crop_metric_label"]
                if crop_label is not None:
                    crop_id = vocabulary.categories["crop"].index(crop_label)
                    crop_total[seed][category] += 1
                    crop_correct[seed][category] += int(
                        int(entity.crop_ids[offset]) == crop_id
                    )
                disease_label = record["disease_metric_label"]
                if disease_label is not None:
                    disease_id = vocabulary.categories["disease"].index(disease_label)
                    disease_total[seed][category] += 1
                    role_total[seed][role] += 1
                    correct = int(int(entity.disease_ids[offset]) == disease_id)
                    disease_correct[seed][category] += correct
                    role_disease_correct[seed][role] += correct
            del direct

        del oracle, no_concept, entities, online_batch, raw_images, language_batch
        completed = min(start + batch_size, len(samples))
        if completed % 50 == 0 or completed == len(samples):
            print(f"W19-A6 confirmation samples={completed}/{len(samples)}", flush=True)

    after_parameters = parameter_snapshot(modules)
    gradients_created = sum(
        parameter.grad is not None
        for module in modules.values()
        for parameter in module.parameters()
    )
    oracle_mean = float(sum(oracle_losses) / len(oracle_losses))
    no_concept_mean = float(sum(no_concept_losses) / len(no_concept_losses))
    individual_rule = protocol["decision_rule"]["individual_seed_pass"]
    per_seed = {}
    individual_passes = 0
    seed_deltas = []
    seed_win_fractions = []
    for seed in seeds:
        direct_mean = float(sum(direct_losses[seed]) / len(direct_losses[seed]))
        direct_minus_no = [
            direct - control
            for direct, control in zip(direct_losses[seed], no_concept_losses)
        ]
        direct_minus_oracle = [
            direct - oracle
            for direct, oracle in zip(direct_losses[seed], oracle_losses)
        ]
        mean_delta = float(sum(direct_minus_no) / len(direct_minus_no))
        win_fraction = sum(value < 0 for value in direct_minus_no) / len(direct_minus_no)
        checks = {
            "mean_language_loss_not_above_no_concept": direct_mean
            <= no_concept_mean,
            "fraction_language_loss_below_no_concept_at_least": win_fraction
            >= float(individual_rule["fraction_language_loss_below_no_concept_at_least"]),
            "all_outputs_finite": all_finite,
        }
        passed = all(checks.values())
        individual_passes += int(passed)
        seed_deltas.append(mean_delta)
        seed_win_fractions.append(win_fraction)
        route_report = {
            name: {
                "mean_abs_change": values["sum"] / values["count"],
                "max_abs_change": values["maximum"],
                "compared_probability_count": int(values["count"]),
            }
            for name, values in route_differences[seed].items()
        }
        crop_support = sum(crop_total[seed].values())
        disease_support = sum(disease_total[seed].values())
        per_seed[str(seed)] = {
            "language": {
                "oracle_annotated_mean_loss": oracle_mean,
                "no_concept_mean_loss": no_concept_mean,
                "direct_d3_mean_loss": direct_mean,
                "direct_d3_minus_no_concept_mean_loss": mean_delta,
                "direct_d3_minus_oracle_mean_loss": float(
                    sum(direct_minus_oracle) / len(direct_minus_oracle)
                ),
                "direct_d3_loss_below_no_concept_fraction": win_fraction,
                "by_domain": summarize_stratified(domain_deltas[seed]),
                "by_question_category": summarize_stratified(
                    category_deltas[seed]
                ),
            },
            "entity": {
                "crop_by_category": accuracy_report(
                    crop_correct[seed], crop_total[seed]
                ),
                "disease_by_category": accuracy_report(
                    disease_correct[seed], disease_total[seed]
                ),
                "disease_by_question_role": accuracy_report(
                    role_disease_correct[seed], role_total[seed]
                ),
                "crop_label_support": crop_support,
                "disease_label_support": disease_support,
                "overall_crop_top1": sum(crop_correct[seed].values()) / crop_support,
                "overall_disease_top1": sum(disease_correct[seed].values())
                / disease_support,
            },
            "router": route_report,
            "checks": checks,
            "passed": passed,
        }

    expected = protocol["acceptance"]
    checkpoint_seeds_exact = set(map(int, d3_lineage_audit)) == set(seeds)
    engineering_checks = {
        **identity_audit["checks"],
        "u2_bridge_tensor_count": model_audit["u2_load"]["loaded_tensor_count"]
        == int(expected["u2_bridge_tensor_count"]),
        "u2_visual_overlay_tensor_count": u2_census["visual_tensor_count"]
        == int(expected["u2_visual_overlay_tensor_count"]),
        "u2_visual_overlay_numel": u2_census["visual_numel"]
        == int(expected["u2_visual_overlay_numel"]),
        "d3_sidecar_count": len(sidecars) == int(expected["d3_sidecar_count"]),
        "d3_checkpoint_seed_metadata_exact": checkpoint_seeds_exact,
        "online_token_shape_equals_protocol": online_shapes_expected,
        "r3_adapter_states_bit_exact": adapters_exact,
        "all_stage2_predictions_bit_exact_across_routes": stage2_exact,
        "parameter_storage_and_version_unchanged": before_parameters
        == after_parameters,
        "parameter_gradients_created": gradients_created
        == int(expected["parameter_gradients_created"]),
        "optimizer_steps": int(expected["optimizer_steps"]) == 0,
        "all_losses_and_probabilities_finite": all_finite,
    }
    engineering_passed = all(engineering_checks.values())
    aggregate_rule = protocol["decision_rule"]["aggregate_pass"]
    aggregate_checks = {
        "minimum_individual_seed_passes": individual_passes
        >= int(aggregate_rule["minimum_individual_seed_passes"]),
        "mean_direct_d3_minus_no_concept_not_above": sum(seed_deltas)
        / len(seed_deltas)
        <= float(aggregate_rule["mean_direct_d3_minus_no_concept_not_above"]),
        "mean_seed_fraction_below_no_concept_at_least": sum(seed_win_fractions)
        / len(seed_win_fractions)
        >= float(aggregate_rule["mean_seed_fraction_below_no_concept_at_least"]),
        "all_engineering_checks_pass": engineering_passed,
    }
    confirmation_passed = all(aggregate_checks.values())
    status = (
        "W19A6_ONLINE_CONFIRMATION_PASSED"
        if confirmation_passed
        else (
            "W19A6_ONLINE_CONFIRMATION_FAILED"
            if engineering_passed
            else "W19A6_ONLINE_CONFIRMATION_ENGINEERING_FAILED"
        )
    )
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "consumption_marker": consumption_marker,
        "identity_audit": identity_audit,
        "d3_lineage_audit": d3_lineage_audit,
        "u2_checkpoint_census": u2_census,
        "model_audit": model_audit,
        "visual_load_audit": visual_audit,
        "sidecar_audits": sidecar_audits,
        "shared_control_metrics": {
            "oracle_annotated_mean_loss": oracle_mean,
            "no_concept_mean_loss": no_concept_mean,
        },
        "per_seed": per_seed,
        "aggregate": {
            "individual_seed_passes": individual_passes,
            "seed_count": len(seeds),
            "mean_direct_d3_minus_no_concept": float(
                sum(seed_deltas) / len(seed_deltas)
            ),
            "mean_seed_fraction_below_no_concept": float(
                sum(seed_win_fractions) / len(seed_win_fractions)
            ),
            "checks": aggregate_checks,
            "passed": confirmation_passed,
        },
        "engineering_checks": engineering_checks,
        "engineering_passed": engineering_passed,
        "decision": {
            "direct_d3_online_route_accepted": confirmation_passed,
            "next": (
                protocol["decision_rule"]["if_passed"]
                if confirmation_passed
                else protocol["decision_rule"]["if_failed"]
            ),
        },
        "policy_audit": {
            "one_time_confirmation": True,
            "selected_confirmation_samples": len(samples),
            "answer_text_loaded_after_consumption_marker": True,
            "raw_visual_sample_forwards": len(samples),
            "sidecar_sample_forwards": len(samples) * len(seeds),
            "shared_oracle_router_forwards": len(samples),
            "shared_no_concept_router_forwards": len(samples),
            "direct_d3_router_forwards": len(samples) * len(seeds),
            "total_router_forwards": len(samples) * (2 + len(seeds)),
            "generation_forwards": 0,
            "calibration_forwards": 0,
            "old_holdout_forwards": 0,
            "w18d_confirmation_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_updates": 0,
            "optimizer_steps": 0,
            "candidate_selection": False,
            "threshold_changes_after_execution": False,
            "full_model_multiseed_claim": False,
        },
    }
    atomic_write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    if not engineering_passed:
        raise RuntimeError("W19-A6 engineering acceptance failed after identity consumption")


if __name__ == "__main__":
    main()
