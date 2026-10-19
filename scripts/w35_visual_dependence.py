"""Train-only cached-visual interventions; donor choice never consults an answer."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import fields, replace
from types import SimpleNamespace

import torch

from scripts.w35_complete_monitor_audit import blind_monitor_batch
from scripts.w35_monitor_case_inference import predict_public_variants
from scripts.w35_structured_output_audit import VARIANTS

DESCRIPTOR_FIELDS = {
    "sample_id", "dataset", "task_category", "task_id", "answer_mode", "group_id",
    "visual_shape", "visual_layout_sha256", "visual_sha256",
}


def _json_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _tensor_digest(value: torch.Tensor | None) -> str | None:
    if value is None:
        return None
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(_json_digest({"dtype": str(tensor.dtype), "shape": list(tensor.shape)}).encode())
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _visual_layout(stage2) -> str:
    return _json_digest({
        "shape": list(stage2.visual_tokens.shape),
        "dtype": str(stage2.visual_tokens.dtype),
        "modality_ids": _tensor_digest(stage2.modality_ids),
        "token_type_ids": _tensor_digest(stage2.token_type_ids),
        "token_wavelengths": _tensor_digest(stage2.token_wavelengths),
    })


def describe_visual_record(record: dict, *, group_id: str) -> dict:
    sample, metadata = record["sample"], record["metadata"]
    stage = sample.stage2
    visual = stage.visual_tokens
    if (not isinstance(group_id, str) or not group_id or visual.ndim != 2
            or min(visual.shape) < 1 or not visual.is_floating_point()
            or not bool(torch.isfinite(visual).all())):
        raise ValueError("Finite nonempty visual tokens and a public image-group ID required")
    if (sample.answer_mode != metadata["answer_mode"]
            or stage.semantics.task_id != metadata["task_id"]):
        raise ValueError("Public sample and task metadata disagree")
    return {"sample_id": stage.sample_id, "dataset": metadata["dataset"],
            "task_category": metadata["task_category"], "task_id": metadata["task_id"],
            "answer_mode": sample.answer_mode, "group_id": group_id,
            "visual_shape": list(visual.shape), "visual_layout_sha256": _visual_layout(stage),
            "visual_sha256": _tensor_digest(visual)}


def _bucket(descriptor: dict) -> tuple:
    return tuple(descriptor[key] for key in
                 ("dataset", "task_category", "task_id", "answer_mode", "visual_layout_sha256"))


def _validate_descriptors(descriptors: list[dict]) -> None:
    if not descriptors or any(set(row) != DESCRIPTOR_FIELDS for row in descriptors):
        raise ValueError("A nonempty public-only visual descriptor list is required")
    if len({row["sample_id"] for row in descriptors}) != len(descriptors):
        raise ValueError("Duplicate visual sample ID")
    for row in descriptors:
        if any(not isinstance(row[key], str) or not row[key] for key in
               ("sample_id", "dataset", "task_category", "answer_mode", "group_id")):
            raise ValueError("Empty public visual identity")
        for key in ("visual_layout_sha256", "visual_sha256"):
            value = row[key]
            if (not isinstance(value, str) or len(value) != 64
                    or any(char not in "0123456789abcdef" for char in value)):
                raise ValueError("Invalid visual digest")


def build_donor_plan(target_descriptors: list[dict], donor_descriptors: list[dict],
                     *, seed: int) -> list[dict]:
    """Deterministic matching, without replacement within each task/layout/image group."""
    _validate_descriptors(target_descriptors)
    _validate_descriptors(donor_descriptors)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("A nonnegative fixed integer seed is required")
    buckets = defaultdict(list)
    for donor in donor_descriptors:
        buckets[_bucket(donor)].append(donor)
    eligible = []
    for target in target_descriptors:
        choices = [donor for donor in buckets[_bucket(target)]
                   if donor["sample_id"] != target["sample_id"]
                   and donor["group_id"] != target["group_id"]
                   and donor["visual_sha256"] != target["visual_sha256"]]
        choices.sort(key=lambda donor: (_json_digest(
            [seed, target["sample_id"], donor["sample_id"]]), donor["sample_id"]))
        if not choices:
            raise ValueError(f"No distinct same-task/layout Train donor for {target['sample_id']}")
        eligible.append(choices)
    owners = {}

    def assign(index: int, seen: set) -> bool:
        for donor in eligible[index]:
            unit = tuple(donor[key] for key in ("dataset", "task_category", "task_id",
                                               "visual_layout_sha256", "group_id"))
            if unit in seen:
                continue
            seen.add(unit)
            old = owners.get(unit)
            if old is None or assign(old[0], seen):
                owners[unit] = (index, donor)
                return True
        return False

    order = sorted(range(len(target_descriptors)), key=lambda index: (
        _json_digest([seed, target_descriptors[index]["sample_id"]]),
        target_descriptors[index]["sample_id"],
    ))
    for index in order:
        if not assign(index, set()):
            raise ValueError("Insufficient distinct donor image groups; do not drop target rows")
    assignments = {index: donor for index, donor in owners.values()}
    if set(assignments) != set(range(len(target_descriptors))):
        raise RuntimeError("Donor matching lost a target")
    result = []
    for index, target in enumerate(target_descriptors):
        donor = assignments[index]
        result.append({
            "target_sample_id": target["sample_id"], "donor_sample_id": donor["sample_id"],
            "target_group_id": target["group_id"], "donor_group_id": donor["group_id"],
            "target_visual_sha256": target["visual_sha256"],
            "donor_visual_sha256": donor["visual_sha256"],
            **{key: target[key] for key in ("dataset", "task_category", "task_id", "answer_mode",
                                          "visual_shape", "visual_layout_sha256")},
        })
    return result


def visual_intervention_batch(target_sample, donor_sample, collator, *,
                              target_group_id: str, donor_group_id: str):
    target, donor = target_sample.stage2, donor_sample.stage2
    if (not target_group_id or not donor_group_id or target_group_id == donor_group_id
            or target.sample_id == donor.sample_id):
        raise ValueError("A different image/group is required")
    if _visual_layout(target) != _visual_layout(donor):
        raise ValueError("Visual intervention changed shape, dtype, modality, type or wavelength")
    if (not bool(torch.isfinite(donor.visual_tokens).all())
            or _tensor_digest(target.visual_tokens) == _tensor_digest(donor.visual_tokens)):
        raise ValueError("Donor tokens must be finite and different")
    # Replacing the supervised sample itself would read/copy its answer. Keep only public fields.
    public = SimpleNamespace(
        stage2=replace(target, visual_tokens=donor.visual_tokens),
        question=target_sample.question, answer_mode=target_sample.answer_mode,
        options=tuple(target_sample.options), valid_letters=tuple(target_sample.valid_letters),
    )
    return blind_monitor_batch(public, collator)


def _equal(left, right) -> bool:
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and _tensor_digest(left) == _tensor_digest(right))
    return left == right


def assert_visual_only_change(matched_batch, altered_batch) -> None:
    for batch in (matched_batch, altered_batch):
        if any(batch.answers) or bool(batch.stage2.concept_mask.any()):
            raise ValueError("Reference or concept label in the intervention batch")
    for field in fields(matched_batch):
        if field.name != "stage2" and not _equal(
                getattr(matched_batch, field.name), getattr(altered_batch, field.name)):
            raise ValueError(f"Nonvisual batch field changed: {field.name}")
    for field in fields(matched_batch.stage2):
        if field.name != "visual_tokens" and not _equal(
                getattr(matched_batch.stage2, field.name),
                getattr(altered_batch.stage2, field.name)):
            raise ValueError(f"Nonvisual Stage2 field changed: {field.name}")
    if _equal(matched_batch.stage2.visual_tokens, altered_batch.stage2.visual_tokens):
        raise ValueError("The intervention did not change visual tokens")


def visual_pair_distance(matched_batch, altered_batch) -> dict:
    assert_visual_only_change(matched_batch, altered_batch)
    mask = matched_batch.stage2.visual_mask
    left = matched_batch.stage2.visual_tokens[mask].detach().cpu().float()
    right = altered_batch.stage2.visual_tokens[mask].detach().cpu().float()
    if left.ndim != 2 or not left.numel() or left.shape != right.shape:
        raise ValueError("Matching nonempty visual matrices required")
    left_norm, right_norm = left.norm(), right.norm()
    if float(left_norm) == 0 or float(right_norm) == 0:
        raise ValueError("Cannot interpret a zero-norm cached visual intervention")
    return {"target_l2": float(left_norm), "donor_l2": float(right_norm),
            "relative_l2": float((right - left).norm() / left_norm),
            "global_cosine": float(torch.nn.functional.cosine_similarity(
                left.flatten(), right.flatten(), dim=0)),
            "mean_token_cosine": float(torch.nn.functional.cosine_similarity(
                left, right, dim=1).mean())}


def predict_aligned_native(model, batch, plan: dict, *, score_context=nullcontext):
    if set(plan["candidates"]) != set(VARIANTS):
        raise ValueError("Expected the unchanged public three-variant source plan")
    aligned = {**plan, "candidates": {variant: list(plan["candidates"]["aligned_native"])
                                      for variant in VARIANTS}}
    outputs, calls = predict_public_variants(model, batch, aligned, score_context=score_context)
    return outputs["aligned_native"], calls


def paired_visual_summary(matched_rows: list[dict], altered_rows: list[dict]) -> dict:
    """Label-free sensitivity, not an accuracy metric or a deployment selector."""
    if not matched_rows or len(matched_rows) != len(altered_rows):
        raise ValueError("Complete paired visual rows required")
    if len({row["sample_id"] for row in matched_rows}) != len(matched_rows):
        raise ValueError("Duplicate paired sample")
    groups = defaultdict(list)
    for matched, altered in zip(matched_rows, altered_rows):
        if any(matched[key] != altered[key] for key in
               ("sample_id", "dataset", "task_category", "task_id", "answer_mode", "candidates")):
            raise ValueError("Paired output identity/candidate set changed")
        candidates = matched["candidates"]
        item = {"prediction_changed": int(matched["prediction"] != altered["prediction"]),
                "has_candidates": int(bool(candidates))}
        scores = [row["candidate_scores"] for row in (matched, altered)]
        if candidates:
            if any(value is None or len(value) != len(candidates)
                   or not all(math.isfinite(float(v)) for v in value) for value in scores):
                raise ValueError("Invalid paired candidate scores")
            indices = [max(range(len(candidates)), key=lambda i: value[i]) for value in scores]
            gaps = [sorted(value, reverse=True)[0] - sorted(value, reverse=True)[1]
                    if len(value) > 1 else 0.0 for value in scores]
            item.update(winner_changed=int(indices[0] != indices[1]),
                        mean_abs_score_change=sum(abs(a - b) for a, b in zip(*scores))
                        / len(candidates), top_two_margin_change=gaps[1] - gaps[0])
        elif any(value is not None for value in scores):
            raise ValueError("Unexpected candidate scores for generation")
        for kind, key in (("overall", "all"), ("answer_mode", matched["answer_mode"]),
                          ("dataset", matched["dataset"]), ("dataset_task",
                           matched["dataset"] + "::" + matched["task_category"])):
            groups[(kind, key)].append(item)

    def aggregate(items):
        candidate_items = [item for item in items if item["has_candidates"]]
        changed = sum(item["prediction_changed"] for item in items)
        return {"sample_count": len(items), "raw_prediction_changed_count": changed,
                "raw_prediction_changed_rate": changed / len(items),
                "candidate_sample_count": len(candidate_items),
                "candidate_winner_changed_count": sum(item["winner_changed"]
                                                      for item in candidate_items),
                **{key: (sum(item[source] for item in candidate_items) / len(candidate_items)
                         if candidate_items else None) for key, source in (
                    ("candidate_winner_changed_rate", "winner_changed"),
                    ("mean_sample_absolute_candidate_score_change", "mean_abs_score_change"),
                    ("mean_top_two_margin_change", "top_two_margin_change"))}}

    result = {"definition": "Raw prediction and candidate-score sensitivity; no references read"}
    for (kind, key), values in sorted(groups.items()):
        if kind == "overall":
            result[kind] = aggregate(values)
        else:
            result.setdefault("by_" + kind, {})[key] = aggregate(values)
    return result
