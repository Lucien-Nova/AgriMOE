"""Isolated training contracts and differentiable loss diagnostics; no gold at inference."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

import torch
from torch.nn import functional as F

from agrimoe.data import AgriculturalSemantics
from agrimoe.evaluation.formal_vlm import build_formal_prompt, normalize_vqa_answer

MODE_WEIGHTS = {
    "generation": 1.0,
    "short": 1.5,
    "choice": 1.5,
    "numeric": 1.25,
    "numeric_range": 1.25,
}


def preserve_prompted_sample(sample, instruction: str):
    """Minimal historical-wrapper fix: change only the question, not sample metadata."""
    question = sample.question.rstrip()
    if instruction not in question:
        question += "\n" + instruction
    return replace(sample, question=question)


def contracted_sample(sample, contract):
    """Build exactly one formal prompt from the original question, keeping choice fields."""
    if contract.answer_mode not in MODE_WEIGHTS:
        raise ValueError("Unregistered answer mode")
    prompt = build_formal_prompt(
        contract.question,
        answer_mode=contract.answer_mode,
        options=contract.options,
        valid_letters=contract.valid_letters,
    )
    answer = sample.answer.strip()
    if contract.answer_mode == "choice":
        answer = answer.upper()
        if answer not in contract.valid_letters:
            raise ValueError("Choice Train target does not match the registered options")
    semantics = sample.stage2.semantics
    stage2 = replace(
        sample.stage2,
        semantics=AgriculturalSemantics(
            task_id=semantics.task_id, task_description=semantics.task_description
        ),
    )
    return replace(
        sample,
        stage2=stage2,
        question=prompt.user,
        answer=answer,
        answer_mode=contract.answer_mode,
        options=tuple(contract.options),
        valid_letters=tuple(contract.valid_letters),
    )


def majority_train_surfaces(
    canonical: tuple[str, ...], train_answers: list[str]
) -> tuple[str, ...]:
    """Per-candidate exact surface majority on Train-fit only, stable lexical tie-break."""
    normalized = [normalize_vqa_answer(value) for value in canonical]
    if not canonical or any(not v for v in normalized) or len(set(normalized)) != len(canonical):
        raise ValueError("Candidate meanings must be nonempty and unique")
    counts = {key: Counter() for key in normalized}
    for answer in train_answers:
        surface = answer.strip()
        key = normalize_vqa_answer(surface)
        if key in counts:
            counts[key][surface] += 1
    return tuple(
        min(counts[key], key=lambda s: (-counts[key][s], s)) if counts[key] else value
        for value, key in zip(canonical, normalized)
    )


def align_target(answer: str, candidates: tuple[str, ...]) -> str:
    key = normalize_vqa_answer(answer)
    matches = [value for value in candidates if normalize_vqa_answer(value) == key]
    if len(matches) > 1:
        raise ValueError("Ambiguous canonical target mapping")
    return matches[0] if matches else answer


def supervised_content_length(ids: list[int], mode: str, eos_id: int) -> int:
    """Retain the native generation prefix, never truncate a structured training target."""
    if mode not in MODE_WEIGHTS or not ids or eos_id in ids:
        raise ValueError("Invalid mode or empty/embedded-EOS training target")
    if len(ids) > 128 and mode != "generation":
        raise ValueError("Structured training target exceeds the native token limit")
    return min(len(ids), 128)


def token_loss_parts(logits: torch.Tensor, labels: torch.Tensor, eos_id: int):
    """Differentiable batch-one content/EOS CE with the exact frozen reduction."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2] or len(labels) != 1:
        raise ValueError("Token diagnosis requires batch one")
    targets = labels[:, 1:]
    valid = targets != -100
    positions = valid[0].nonzero().flatten()
    if len(positions) < 2 or positions.tolist() != list(
        range(int(positions[0]), int(positions[-1]) + 1)
    ):
        raise ValueError("Nonempty contiguous answer plus EOS required")
    ids = targets[valid]
    if int(ids[-1]) != eos_id or bool((ids[:-1] == eos_id).any()):
        raise ValueError("Expected exactly one terminal EOS")
    losses = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    )
    losses = losses.reshape_as(targets)
    chosen = losses[valid]
    if not torch.isfinite(chosen).all():
        raise FloatingPointError("Nonfinite answer CE")
    return {
        "gold_ce": (losses * valid).sum() / valid.sum(),
        "content_ce": chosen[:-1].mean(),
        "eos_ce": chosen[-1],
        "first_token_ce": chosen[0],
        "content_tokens": len(chosen) - 1,
    }


def weighted_objective(
    parts,
    *,
    mode: str,
    stage2_loss,
    moe_loss,
    auxiliary_weight: float,
    ranking_loss,
    gold_ce_weight: float,
    ranking_weight: float,
    has_candidates: bool,
):
    if mode not in MODE_WEIGHTS:
        raise ValueError("Missing source answer mode")
    response = (
        gold_ce_weight * parts["gold_ce"] + ranking_weight * ranking_loss
        if has_candidates
        else parts["gold_ce"]
    )
    stage2_contribution = auxiliary_weight * stage2_loss
    unweighted = response + stage2_contribution + moe_loss
    total = MODE_WEIGHTS[mode] * unweighted
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite weighted training objective")
    audit = {k: float(v.detach()) if isinstance(v, torch.Tensor) else v for k, v in parts.items()}
    audit.update(
        mode_weight=MODE_WEIGHTS[mode],
        ranking_loss=float(ranking_loss.detach()),
        stage2_raw=float(stage2_loss.detach()),
        stage2_contribution=float(stage2_contribution.detach()),
        moe_contribution=float(moe_loss.detach()),
        unweighted_total=float(unweighted.detach()),
        optimized_total=float(total.detach()),
        used_candidate_ranking=int(has_candidates),
    )
    return total, audit


def role_gradient_norms(model, role_of):
    squared = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.grad is None:
            continue
        if not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"Nonfinite gradient in {name}")
        role = role_of(name)
        squared[role] = squared.get(role, 0.0) + float(parameter.grad.float().square().sum())
    return {str(role): math.sqrt(value) for role, value in squared.items()}
