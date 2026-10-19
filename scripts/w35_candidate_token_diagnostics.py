"""Label-blind candidate score decomposition; no model or decoder mutation."""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch
from torch.nn import functional as F

CASINGS = ("canonical", "initial_upper", "upper")
SCORES = ("with_eos_mean", "content_mean", "content_sum", "first_token", "eos_only")


def case_variants(answer: str) -> dict[str, str]:
    if not answer or answer != answer.strip():
        raise ValueError("Expected a nonempty canonical candidate without outer whitespace")
    return {
        "canonical": answer,
        "initial_upper": answer[:1].upper() + answer[1:],
        "upper": answer.upper(),
    }


def split_token_scores(logits: torch.Tensor, labels: torch.Tensor, eos_id: int) -> dict:
    """Use exactly the frozen causal CE, then separate the final EOS by position."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2] or labels.shape[0] != 1:
        raise ValueError("Diagnosis preserves the registered batch size of one")
    shifted = labels[:, 1:]
    valid = shifted != -100
    losses = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        shifted.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(shifted)
    ids = shifted[valid].detach().cpu().tolist()
    if len(ids) < 2 or ids[-1] != eos_id or eos_id in ids[:-1]:
        raise ValueError("Expected nonempty answer content followed by exactly one EOS")
    positions = valid[0].nonzero().flatten().tolist()
    if positions != list(range(positions[0], positions[-1] + 1)):
        raise ValueError("Answer supervision must be contiguous")
    logps = (-losses[valid]).detach().cpu().tolist()
    if not all(math.isfinite(v) for v in logps):
        raise ValueError("Nonfinite token score")
    n = len(ids) - 1
    total = float((-(losses * valid).sum(dim=1) / valid.sum(dim=1))[0].cpu())
    content_sum = sum(logps[:-1])
    return {
        "token_ids": ids,
        "token_logps": logps,
        "content_token_count": n,
        "with_eos_mean": total,
        "content_mean": content_sum / n,
        "content_sum": content_sum,
        "first_token": logps[0],
        "eos_only": logps[-1],
        "content_contribution": content_sum / (n + 1),
        "eos_contribution": logps[-1] / (n + 1),
        "eos_token_weight": 1 / (n + 1),
    }


def select_index(entries: list[dict], score: str) -> int:
    if score not in SCORES or not entries:
        raise ValueError("Invalid score or empty candidates")
    if not all(math.isfinite(entry[score]) for entry in entries):
        raise ValueError("Nonfinite candidate score")
    return max(range(len(entries)), key=lambda i: entries[i][score])


def validate_replay(entries: list[dict], frozen_scores: list[float], tolerance: float) -> float:
    if len(entries) != len(frozen_scores) or not entries:
        raise ValueError("Replay candidate count differs")
    if not all(math.isfinite(v) for v in frozen_scores):
        raise ValueError("Nonfinite frozen score")
    delta = max(abs(entry["with_eos_mean"] - old) for entry, old in zip(entries, frozen_scores))
    if delta > tolerance or select_index(entries, "with_eos_mean") != max(
        range(len(frozen_scores)), key=lambda i: frozen_scores[i]
    ):
        raise ValueError(f"Frozen canonical score/rank replay failed: max_abs_error={delta}")
    return delta


@torch.no_grad()
def score_variants(model, batch, canonical: tuple[str, ...]) -> dict:
    """No references accepted; retain the frozen visual and MoE routing context."""
    if len(batch.questions) != 1 or any(batch.answers) or batch.stage2.concept_mask.any():
        raise ValueError("Diagnosis requires one label-blind inference sample")
    normalized = model._normalize_candidate_answers(batch, (canonical,))[0]
    if tuple(normalized) != canonical:
        raise ValueError("Candidate normalization changed the registered dictionary")
    strings = [case_variants(value) for value in canonical]
    predictions = model.stage2_model(batch.stage2)["predictions"]
    visual, mask = model._prepare_visual_prefix(predictions)
    cache = {}
    variants = {}
    for casing in CASINGS:
        entries = []
        for candidate, forms in zip(canonical, strings):
            answer = forms[casing]
            if answer not in cache:
                inputs, attention, labels = model._language_inputs(
                    visual, mask, batch.questions, (answer,)
                )
                context = (
                    nullcontext()
                    if model.moe_controller is None
                    else model.moe_controller.route(
                        batch.stage2,
                        predictions["pooled_query"],
                        decoder_visual_summary=model._decoder_visual_summary(batch, predictions),
                        decoder_expert_features=model._decoder_expert_features(batch, predictions),
                    )
                )
                with context:
                    output = model.language_model(
                        inputs_embeds=inputs, attention_mask=attention, use_cache=False
                    )
                scores = split_token_scores(output.logits, labels, model.tokenizer.eos_token_id)
                expected = model.tokenizer.encode(answer, add_special_tokens=False)
                if scores["token_ids"] != expected + [model.tokenizer.eos_token_id]:
                    raise ValueError("Candidate truncation or tokenizer drift")
                cache[answer] = {
                    **scores,
                    "tokens": model.tokenizer.convert_ids_to_tokens(scores["token_ids"]),
                }
                del output, inputs, labels
            entries.append({"canonical": candidate, "surface": answer, **cache[answer]})
        variants[casing] = entries
    return {
        "variants": variants,
        "stage2_forwards": 1,
        "language_forwards": len(cache),
        "reused_surface_scores": len(canonical) * 3 - len(cache),
    }
