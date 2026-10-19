#!/usr/bin/env python3
"""Screen one W18-B-D factorized hierarchy against the frozen W17 CE control."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as parquet
import torch
from torch import nn
from torch.nn import functional as F

from agrimoe.data import ConceptVocabulary
from agrimoe.data.formal import formal_text_sha256
from agrimoe.data.plant_expert import PLANT_EXPERT_TASKS, plant_expert_task_name
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.hierarchical_entity_probe import (
    FactorizedConditionalEntityProbe,
)
from agrimoe.models.language.question_entity_resolver import QuestionEntityRoleResolver
from scripts.train_select_uft_r2s_local_entity_probes import (
    deterministic_inner_split,
    fused_logits,
    macro_recall,
    make_model,
    predict,
    top1,
)
from scripts.train_select_uft_r2s_plant_expansion import (
    MODEL_SETTINGS,
    concatenate_partitions,
    expansion_partition,
    old_plant_partition,
)
from scripts.train_select_uft_r2s_prototype_w13 import replay_weights

ROLE_TO_ID = {"absent": 0, "target": 1, "comparison": 2, "ambiguous": 3}
DISEASE_IDENTIFICATION_TASK_ID = 3
CANDIDATE = "w18bd_factorized_disease_question_hierarchy"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--w17-protocol", type=Path, required=True)
    parser.add_argument("--w17-result", type=Path, required=True)
    parser.add_argument("--w17-checkpoint", type=Path, required=True)
    parser.add_argument("--w18a-result", type=Path, required=True)
    parser.add_argument("--r2-train-manifest", type=Path, required=True)
    parser.add_argument("--plant-parquet", type=Path, required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--expansion-cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    """Verify the revised authorization and every immutable parent artifact."""

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W18-B-D output: {args.output_dir}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W18-B-D protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "W18BD_TRAIN_ONLY_FACTORIZED_HIERARCHY_SCREEN":
        raise ValueError("protocol does not authorize W18-B-D screening")
    if args.seed != int(protocol["seed"]):
        raise ValueError("W18-B-D seed differs from protocol")
    locked = {
        "w17_protocol": args.w17_protocol,
        "w17_result": args.w17_result,
        "w17_checkpoint": args.w17_checkpoint,
        "w18a_result": args.w18a_result,
        "r2_train_manifest": args.r2_train_manifest,
        "plant_parquet": args.plant_parquet,
        "local_cache": args.local_cache,
        "expansion_cache": args.expansion_cache,
        "concept_vocabulary": args.concept_vocabulary,
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the frozen W18-B-D protocol")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"implementation changed after W18-B-D freeze: {relative}")
    return protocol


def verify_parent_decisions(
    args: argparse.Namespace, protocol: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reject silent reinterpretation of either the W17 control or W18-A failure."""

    w17 = json.loads(args.w17_result.read_text())
    if w17["status"] != "W17_TRAIN_SCREEN_FAILED" or w17["winner"] != "w170_replay_ce":
        raise ValueError("W18-B-D requires the frozen W17 replay-CE control")
    if w17["protocol_sha256"] != protocol["parent_decisions"]["w17_protocol_sha256"]:
        raise ValueError("W17 parent protocol identity changed")
    w18a = json.loads(args.w18a_result.read_text())
    if w18a["status"] != "W18A_TRAIN_AUDIT_FAILED":
        raise ValueError("W18-B-D requires the preserved W18-A failed audit")
    if w18a["protocol_sha256"] != protocol["parent_decisions"]["w18a_protocol_sha256"]:
        raise ValueError("W18-A parent protocol identity changed")
    required = protocol["parent_decisions"]["required_w18a_disease_checks"]
    if not all(w18a["acceptance"]["checks"].get(name, False) for name in required):
        raise ValueError("W18-A disease safety checks do not authorize question evidence")
    if w18a["policy"]["w18b_authorized"]:
        raise ValueError("W18-B-D must preserve that the original W18-B was not authorized")
    return w17, w18a


def load_question_metadata(
    manifest_path: Path,
    parquet_path: Path,
    vocabulary: ConceptVocabulary,
    expected_count: int,
) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    """Resolve task and safe disease evidence without loading answer text."""

    manifest = json.loads(manifest_path.read_text())
    records = manifest["records"]
    if len(records) != expected_count:
        raise ValueError("W18-B-D R2 Train manifest count differs from protocol")
    manifest_by_id = {str(record["question_id"]): record for record in records}
    if len(manifest_by_id) != len(records):
        raise ValueError("W18-B-D R2 Train manifest has duplicate IDs")
    columns = ["qa_id", "question_text", "question_category"]
    source = {}
    for batch in parquet.ParquetFile(parquet_path).iter_batches(
        batch_size=25_000, columns=columns
    ):
        for row in batch.to_pylist():
            question_id = str(row["qa_id"])
            if question_id not in manifest_by_id:
                continue
            question = str(row["question_text"] or "").strip()
            if formal_text_sha256(question) != manifest_by_id[question_id]["question_sha256"]:
                raise ValueError(f"W18-B-D question identity drift: {question_id}")
            source[question_id] = {
                "question": question,
                "question_category": str(row["question_category"] or "").strip(),
            }
        if len(source) == len(manifest_by_id):
            break
    missing = sorted(set(manifest_by_id).difference(source))
    if missing:
        raise ValueError(f"W18-B-D source questions are missing: {missing[:4]}")

    resolver = QuestionEntityRoleResolver(
        crops=vocabulary.categories["crop"],
        diseases=vocabulary.categories["disease"],
    )
    disease_lookup = {
        term: index for index, term in enumerate(vocabulary.categories["disease"])
    }
    task_lookup = {task: index for index, task in enumerate(PLANT_EXPERT_TASKS)}
    metadata = {}
    role_counts: Counter[str] = Counter()
    evidence_counts: Counter[str] = Counter()
    for question_id, row in source.items():
        task_name = plant_expert_task_name(row["question_category"])
        resolution = resolver.resolve(row["question"], row["question_category"])
        role = resolution.role_for("disease")
        target_terms = {
            mention.canonical_term
            for mention in resolution.mentions_for("disease")
            if mention.role == "target"
        }
        if len(target_terms) > 1:
            raise ValueError("W18-B-D resolver emitted several disease targets")
        evidence = disease_lookup[next(iter(target_terms))] if target_terms else -1
        metadata[f"r2s-plant:{question_id}"] = {
            "question_task_id": task_lookup[task_name],
            "disease_role_id": ROLE_TO_ID[role],
            "disease_evidence": evidence,
        }
        role_counts[role] += 1
        if evidence >= 0:
            evidence_counts[vocabulary.categories["disease"][evidence]] += 1
    return metadata, {
        "record_count": len(metadata),
        "role_counts": dict(sorted(role_counts.items())),
        "target_evidence_count": sum(evidence_counts.values()),
        "target_evidence_class_count": len(evidence_counts),
        "answers_loaded": False,
        "labels_passed_to_resolver": False,
    }


def attach_question_metadata(
    partition: dict[str, Any], metadata: dict[str, dict[str, int]]
) -> None:
    """Attach resolver outputs in exact frozen feature order."""

    missing = [sample_id for sample_id in partition["sample_ids"] if sample_id not in metadata]
    if missing:
        raise ValueError(f"W18-B-D feature IDs lack question metadata: {missing[:4]}")
    partition["question_task_ids"] = torch.tensor(
        [metadata[sample_id]["question_task_id"] for sample_id in partition["sample_ids"]],
        dtype=torch.long,
    )
    partition["disease_role_ids"] = torch.tensor(
        [metadata[sample_id]["disease_role_id"] for sample_id in partition["sample_ids"]],
        dtype=torch.long,
    )
    partition["disease_evidence"] = torch.tensor(
        [metadata[sample_id]["disease_evidence"] for sample_id in partition["sample_ids"]],
        dtype=torch.long,
    )


def build_partitions(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    vocabulary: ConceptVocabulary,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Reconstruct the exact W17 support and validation identities."""

    local = torch.load(args.local_cache, map_location="cpu", weights_only=False)
    expansion_cache = torch.load(
        args.expansion_cache, map_location="cpu", weights_only=False
    )
    old = old_plant_partition(local["partitions"]["train"])
    new, expansion_audit = expansion_partition(expansion_cache, vocabulary)
    metadata, metadata_audit = load_question_metadata(
        args.r2_train_manifest,
        args.plant_parquet,
        vocabulary,
        int(protocol["question_evidence"]["expected_r2_train_count"]),
    )
    attach_question_metadata(old, metadata)
    attach_question_metadata(new, metadata)
    partition = concatenate_partitions(old, new)
    for key in ("question_task_ids", "disease_role_ids", "disease_evidence"):
        partition[key] = torch.cat((old[key], new[key]))

    old_fit_unfiltered, old_validation, _ = deterministic_inner_split(
        old, float(protocol["split"]["validation_fraction"]), args.seed
    )
    old_valid = (old["crop_targets"] >= 0) & (old["disease_targets"] >= 0)
    old_fit = old_fit_unfiltered[old_valid[old_fit_unfiltered]]
    new_fit, new_validation, _ = deterministic_inner_split(
        new, float(protocol["split"]["validation_fraction"]), args.seed
    )
    new_fit = new_fit + old["count"]
    new_validation = new_validation + old["count"]
    counts = {
        "old_fit": len(old_fit),
        "old_validation": len(old_validation),
        "new_fit": len(new_fit),
        "new_validation": len(new_validation),
    }
    if counts != protocol["split"]["expected_counts"]:
        raise ValueError(f"W18-B-D split counts differ: {counts}")
    if expansion_audit != protocol["split"]["expected_expansion_audit"]:
        raise ValueError("W18-B-D expansion filtering differs from W17")
    support = set(old_fit.tolist()) | set(new_fit.tolist())
    validation = set(old_validation.tolist()) | set(new_validation.tolist())
    if support & validation:
        raise ValueError("W18-B-D support overlaps Train-only validation")
    return (
        partition,
        old_fit,
        old_validation,
        new_fit,
        new_validation,
        {"split": counts, "expansion": expansion_audit, "question": metadata_audit},
    )


def subset_indices(
    partition: dict[str, Any], indices: torch.Tensor, subset: str
) -> torch.Tensor:
    if subset == "all":
        keep = torch.ones(len(indices), dtype=torch.bool)
    elif subset == "implicit_disease_identification":
        keep = (
            (partition["task_ids"][indices] == DISEASE_IDENTIFICATION_TASK_ID)
            & (partition["disease_role_ids"][indices] == ROLE_TO_ID["absent"])
        )
    elif subset == "explicit_disease_target":
        keep = partition["disease_evidence"][indices] >= 0
    elif subset == "comparison_disease":
        keep = partition["disease_role_ids"][indices] == ROLE_TO_ID["comparison"]
    else:
        raise ValueError(f"unknown W18-B-D metric subset: {subset}")
    return indices[keep]


def score_logits(
    crop_logits: torch.Tensor,
    disease_logits: torch.Tensor,
    partition: dict[str, Any],
    indices: torch.Tensor,
) -> dict[str, Any]:
    """Report all, implicit, explicit, and comparison metrics separately."""

    results: dict[str, Any] = {}
    for subset in (
        "all",
        "implicit_disease_identification",
        "explicit_disease_target",
        "comparison_disease",
    ):
        selected = subset_indices(partition, indices, subset)
        positions = torch.nonzero(
            torch.isin(indices, selected), as_tuple=False
        ).flatten()
        if not len(selected):
            results[subset] = {"count": 0}
            continue
        observed = {
            "count": len(selected),
            "disease_top1": top1(
                disease_logits[positions], partition["disease_targets"][selected]
            ),
            "disease_macro_recall": macro_recall(
                disease_logits[positions], partition["disease_targets"][selected]
            ),
        }
        if subset == "all":
            observed.update(
                {
                    "crop_top1": top1(
                        crop_logits[positions], partition["crop_targets"][selected]
                    ),
                    "crop_macro_recall": macro_recall(
                        crop_logits[positions], partition["crop_targets"][selected]
                    ),
                }
            )
        if subset == "explicit_disease_target":
            observed["question_evidence_consistency"] = top1(
                disease_logits[positions], partition["disease_evidence"][selected]
            )
        results[subset] = observed
    return results


def score_control(
    model: nn.Module,
    partition: dict[str, Any],
    indices: torch.Tensor,
    pairs: tuple[tuple[int, int], ...],
    protocol: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    output = predict(
        model, partition, indices, int(protocol["evaluation"]["batch_size"]), device
    )
    crop_logits, disease_logits = fused_logits(
        output, pairs, float(protocol["control"]["joint_inference_strength"])
    )
    return score_logits(crop_logits, disease_logits, partition, indices)


def marginalize_disease(
    conditional_logits: torch.Tensor, crop_posterior: torch.Tensor
) -> torch.Tensor:
    """Marginalize p(disease|crop, image, question) with a normalized crop posterior."""

    posterior = crop_posterior / crop_posterior.sum(-1, keepdim=True).clamp_min(1e-12)
    return torch.logsumexp(
        posterior.clamp_min(1e-12).log()[:, :, None]
        + conditional_logits.log_softmax(dim=-1),
        dim=1,
    )


def teacher_forcing_ratio(epoch: int, epochs: int, protocol: dict[str, Any]) -> float:
    schedule = protocol["training"]["crop_teacher_forcing"]
    if epochs <= 1:
        return float(schedule["start"])
    fraction = epoch / (epochs - 1)
    return float(schedule["start"]) + fraction * (
        float(schedule["end"]) - float(schedule["start"])
    )


def train_epoch(
    model: FactorizedConditionalEntityProbe,
    partition: dict[str, Any],
    weights: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    protocol: dict[str, Any],
    device: torch.device,
    epoch_seed: int,
    teacher_ratio: float,
    *,
    smoke: bool,
) -> list[float]:
    """Train hierarchy with true-crop warmup and scheduled predicted-crop mixing."""

    model.train()
    batch_size = int(protocol["training"]["batch_size"])
    steps = 2 if smoke else int(protocol["training"]["steps_per_epoch"])
    order = torch.multinomial(
        weights,
        batch_size * steps,
        replacement=True,
        generator=torch.Generator().manual_seed(epoch_seed),
    )
    losses = []
    for step in range(steps):
        selected = order[step * batch_size : (step + 1) * batch_size]
        crop = partition["crop_targets"][selected].to(device)
        disease = partition["disease_targets"][selected].to(device)
        evidence = partition["disease_evidence"][selected].to(device).clone()
        evidence_dropout = float(protocol["training"]["disease_evidence_dropout"])
        if evidence_dropout:
            drop = torch.rand(len(evidence), device=device) < evidence_dropout
            evidence[drop] = -1
        output = model(
            partition["projected_visual"][selected].float().to(device),
            partition["visual_mask"][selected].to(device),
            partition["question_task_ids"][selected].to(device),
            evidence,
        )
        predicted_crop = output["crop_logits"].detach().softmax(dim=-1)
        true_crop = F.one_hot(crop, num_classes=model.crop_classes).float()
        mixed_crop = teacher_ratio * true_crop + (1.0 - teacher_ratio) * predicted_crop
        disease_log_probs = marginalize_disease(
            output["conditional_disease_logits"], mixed_crop
        )
        true_conditional = output["conditional_disease_logits"][
            torch.arange(len(crop), device=device), crop
        ]
        loss = F.cross_entropy(output["crop_logits"], crop)
        loss = loss + float(protocol["training"]["conditional_disease_weight"]) * (
            F.cross_entropy(true_conditional, disease)
        )
        loss = loss + float(protocol["training"]["marginal_disease_weight"]) * (
            F.nll_loss(disease_log_probs, disease)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(), float(protocol["training"]["max_grad_norm"])
        )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def predict_candidate(
    model: FactorizedConditionalEntityProbe,
    partition: dict[str, Any],
    indices: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    crops = []
    diseases = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            output = model(
                partition["projected_visual"][selected].float().to(device),
                partition["visual_mask"][selected].to(device),
                partition["question_task_ids"][selected].to(device),
                partition["disease_evidence"][selected].to(device),
            )
            crops.append(output["crop_logits"].float().cpu())
            diseases.append(output["disease_log_probs"].float().cpu())
    return torch.cat(crops), torch.cat(diseases)


def score_candidate(
    model: FactorizedConditionalEntityProbe,
    partition: dict[str, Any],
    indices: torch.Tensor,
    protocol: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    crop_logits, disease_logits = predict_candidate(
        model,
        partition,
        indices,
        int(protocol["evaluation"]["batch_size"]),
        device,
    )
    return score_logits(crop_logits, disease_logits, partition, indices)


def ranking(old: dict[str, Any], new: dict[str, Any], epoch: int) -> tuple[float, ...]:
    old_implicit = old["implicit_disease_identification"]
    new_implicit = new["implicit_disease_identification"]
    return (
        -min(old_implicit["disease_top1"], new_implicit["disease_top1"]),
        -0.5
        * (
            old_implicit["disease_macro_recall"]
            + new_implicit["disease_macro_recall"]
        ),
        -0.5 * (old["all"]["crop_top1"] + new["all"]["crop_top1"]),
        epoch,
    )


def compare(
    control: dict[str, dict[str, Any]],
    candidate: dict[str, dict[str, Any]],
    protocol: dict[str, Any],
    *,
    smoke: bool,
) -> dict[str, Any]:
    """Apply the preregistered W18-B-D gate without metric substitution."""

    control_implicit = [
        control[domain]["implicit_disease_identification"] for domain in ("old", "new")
    ]
    candidate_implicit = [
        candidate[domain]["implicit_disease_identification"] for domain in ("old", "new")
    ]
    worst_gain = min(item["disease_top1"] for item in candidate_implicit) - min(
        item["disease_top1"] for item in control_implicit
    )
    macro_gain = np.mean(
        [item["disease_macro_recall"] for item in candidate_implicit]
    ) - np.mean([item["disease_macro_recall"] for item in control_implicit])
    crop_change = np.mean(
        [candidate[domain]["all"]["crop_top1"] for domain in ("old", "new")]
    ) - np.mean([control[domain]["all"]["crop_top1"] for domain in ("old", "new")])
    explicit_change = np.mean(
        [
            candidate[domain]["explicit_disease_target"]["question_evidence_consistency"]
            for domain in ("old", "new")
        ]
    ) - np.mean(
        [
            control[domain]["explicit_disease_target"]["question_evidence_consistency"]
            for domain in ("old", "new")
        ]
    )
    comparison_change = np.mean(
        [
            candidate[domain]["comparison_disease"]["disease_top1"]
            for domain in ("old", "new")
        ]
    ) - np.mean(
        [
            control[domain]["comparison_disease"]["disease_top1"]
            for domain in ("old", "new")
        ]
    )
    gate = protocol["selection"]
    checks = {
        "minimum_worst_implicit_top1_gain": bool(
            worst_gain >= float(gate["minimum_worst_implicit_top1_gain"])
        ),
        "minimum_mean_implicit_macro_recall_gain": bool(
            macro_gain >= float(gate["minimum_mean_implicit_macro_recall_gain"])
        ),
        "maximum_mean_crop_top1_drop": bool(
            crop_change >= -float(gate["maximum_mean_crop_top1_drop"])
        ),
        "explicit_question_consistency_non_decreasing": bool(
            explicit_change >= -float(gate["maximum_explicit_consistency_drop"])
        ),
        "maximum_comparison_disease_top1_drop": bool(
            comparison_change
            >= -float(gate["maximum_comparison_disease_top1_drop"])
        ),
        "minimum_implicit_support": all(
            item["count"] >= int(gate["minimum_implicit_records_per_domain"])
            for item in candidate_implicit
        ),
    }
    return {
        "deltas": {
            "worst_implicit_disease_top1": float(worst_gain),
            "mean_implicit_disease_macro_recall": float(macro_gain),
            "mean_crop_top1": float(crop_change),
            "mean_explicit_question_consistency": float(explicit_change),
            "mean_comparison_disease_top1": float(comparison_change),
        },
        "checks": checks,
        "passed": all(checks.values()) and not smoke,
    }


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    w17_result, w18a_result = verify_parent_decisions(args, protocol)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    (
        partition,
        old_fit,
        old_validation,
        new_fit,
        new_validation,
        data_audit,
    ) = build_partitions(args, protocol, vocabulary)
    weights = replay_weights(partition["count"], old_fit, new_fit)
    device = torch.device("cuda")

    checkpoint = torch.load(args.w17_checkpoint, map_location="cpu", weights_only=False)
    pairs = tuple(tuple(pair) for pair in checkpoint["pairs"])
    control_model = make_model(
        MODEL_SETTINGS, partition, vocabulary, len(pairs), protocol, device
    )
    control_model.load_state_dict(checkpoint["model_state"], strict=True)
    control = {
        "old": score_control(
            control_model, partition, old_validation, pairs, protocol, device
        ),
        "new": score_control(
            control_model, partition, new_validation, pairs, protocol, device
        ),
    }
    del control_model

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    candidate = FactorizedConditionalEntityProbe(
        token_dim=int(partition["token_dim"]),
        crop_classes=len(vocabulary.categories["crop"]),
        disease_classes=len(vocabulary.categories["disease"]),
        question_task_classes=len(PLANT_EXPERT_TASKS),
        hidden_dim=int(protocol["model"]["hidden_dim"]),
        context_dim=int(protocol["model"]["question_context_dim"]),
        crop_adapter_rank=int(protocol["model"]["crop_adapter_rank"]),
        dropout=float(protocol["model"]["dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        candidate.parameters(),
        lr=float(protocol["training"]["learning_rate"]),
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    epochs = 1 if args.smoke else int(protocol["training"]["epochs"])
    best = None
    best_state = None
    losses = []
    for epoch in range(epochs):
        ratio = teacher_forcing_ratio(epoch, epochs, protocol)
        losses.extend(
            train_epoch(
                candidate,
                partition,
                weights,
                optimizer,
                protocol,
                device,
                args.seed + epoch * 10_003,
                ratio,
                smoke=args.smoke,
            )
        )
        old_score = score_candidate(
            candidate, partition, old_validation, protocol, device
        )
        new_score = score_candidate(
            candidate, partition, new_validation, protocol, device
        )
        observed = {
            "epoch": epoch + 1,
            "teacher_forcing_ratio": ratio,
            "old": old_score,
            "new": new_score,
        }
        rank = ranking(old_score, new_score, epoch + 1)
        if best is None or rank < best[0]:
            best = (rank, observed)
            best_state = {
                name: value.detach().cpu() for name, value in candidate.state_dict().items()
            }
        print(
            f"epoch={epoch + 1}/{epochs} teacher={ratio:.3f} "
            f"old_implicit={old_score['implicit_disease_identification']['disease_top1']:.6f} "
            f"new_implicit={new_score['implicit_disease_identification']['disease_top1']:.6f}",
            flush=True,
        )
    if best is None or best_state is None:
        raise RuntimeError("W18-B-D produced no candidate checkpoint")
    candidate_metrics = {"old": best[1]["old"], "new": best[1]["new"]}
    comparison = compare(control, candidate_metrics, protocol, smoke=args.smoke)
    args.output_dir.mkdir(parents=True)
    checkpoint_path = args.output_dir / "candidate.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": "UFT-R2-S W18-B-D Train-only factorized hierarchy candidate",
            "protocol_sha256": args.protocol_sha256,
            "candidate": CANDIDATE,
            "model_state": best_state,
            "best_epoch": best[1]["epoch"],
        },
    )
    status = (
        "W18BD_SMOKE_COMPLETED"
        if args.smoke
        else (
            "W18BD_TRAIN_SCREEN_PASSED"
            if comparison["passed"]
            else "W18BD_TRAIN_SCREEN_FAILED"
        )
    )
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S W18-B-D Train-only factorized hierarchy screen",
        "status": status,
        "protocol_sha256": args.protocol_sha256,
        "candidate": CANDIDATE,
        "parents": {
            "w17_status": w17_result["status"],
            "w17_winner": w17_result["winner"],
            "w18a_status": w18a_result["status"],
            "original_w18b_authorized": False,
        },
        "data_audit": data_audit,
        "control": control,
        "candidate_result": {
            "best": best[1],
            "optimizer_steps": epochs
            * (2 if args.smoke else int(protocol["training"]["steps_per_epoch"])),
            "mean_loss": float(np.mean(losses)),
            "finite": bool(np.isfinite(losses).all()),
        },
        "comparison": comparison,
        "winner": CANDIDATE if comparison["passed"] else "w170_replay_ce",
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "policy": {
            "answers_loaded": False,
            "labels_passed_to_question_resolver": False,
            "vision_or_llm_parameter_updates": 0,
            "calibration_forwards": 0,
            "previous_confirmation_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
            "multi_seed_authorized": bool(comparison["passed"]),
            "w18c_authorized": bool(comparison["passed"]),
        },
    }
    atomic_write_json(args.output_dir / "result.json", report)
    print(
        json.dumps(
            {
                "status": status,
                "best_epoch": best[1]["epoch"],
                "comparison": comparison,
                "winner": report["winner"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
