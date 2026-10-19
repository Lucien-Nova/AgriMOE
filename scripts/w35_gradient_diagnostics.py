"""Train-only contract and gradient geometry diagnostics without optimizer updates."""

from __future__ import annotations

import math

import torch


def choice_contract(record: dict) -> dict:
    sample = record["sample"]
    if sample.answer_mode != "choice":
        raise ValueError("Choice sample required")
    letters, options = tuple(sample.valid_letters), tuple(sample.options)
    if (not letters or len(letters) != len(options) or len(set(letters)) != len(letters)
            or any(len(v) != 1 or not v.isalpha() or v != v.upper() for v in letters)):
        raise ValueError("Invalid option/letter bijection")
    if sample.answer not in letters or tuple(record["candidates"]) != letters:
        raise ValueError("Choice target/candidate order differs from source contract")
    block = "Options:\n" + "\n".join(f"{v}. {o}" for v, o in zip(letters, options))
    if sample.question.count("Options:\n") != 1 or sample.question.count(block) != 1:
        raise ValueError("Choice options missing, duplicated, or reordered in prompt")
    if sample.question.count("Answer with only one uppercase option letter.") != 1:
        raise ValueError("Choice output instruction differs")
    return {"target_letter": sample.answer, "target_option_index": letters.index(sample.answer),
            "option_count": len(options), "options_and_candidates_order_verified": True}


def diagnostic_indices(parts: dict) -> list[int]:
    """All existing Train-fit choice records plus fixed non-choice fit probes."""
    probe_ids = {r["sample"].stage2.sample_id for r in parts["fit_probe"]}
    selected = [i for i, r in enumerate(parts["fit"])
                if r["sample"].answer_mode == "choice" or r["sample"].stage2.sample_id in probe_ids]
    ids = [parts["fit"][i]["sample"].stage2.sample_id for i in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate diagnostic sample identity")
    return selected


def gradient_vector(loss: torch.Tensor, parameters: list, *, retain_graph: bool) -> torch.Tensor:
    """Autograd only: no .backward(), .grad accumulation, clipping or optimizer step."""
    if loss.numel() != 1 or not torch.isfinite(loss):
        raise FloatingPointError("Finite scalar objective required")
    if not parameters or any(not p.requires_grad for p in parameters):
        raise ValueError("Explicit nonempty trainable parameter list required")
    gradients = (
        torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
        if loss.requires_grad else (None,) * len(parameters)
    )
    chunks = []
    for parameter, grad in zip(parameters, gradients):
        value = (torch.zeros(parameter.numel()) if grad is None
                 else grad.detach().reshape(-1).float().cpu())
        if not torch.isfinite(value).all():
            raise FloatingPointError("Nonfinite component gradient")
        chunks.append(value)
    return torch.cat(chunks)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float | None:
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Aligned flat vectors required")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise FloatingPointError("Nonfinite vector")
    aa, bb = float(torch.dot(a, a)), float(torch.dot(b, b))
    if aa == 0 or bb == 0:
        return None
    return max(-1.0, min(1.0, float(torch.dot(a, b)) / math.sqrt(aa * bb)))


def component_geometry(gold: torch.Tensor, rank: torch.Tensor, auxiliary: torch.Tensor) -> dict:
    total = gold + rank + auxiliary
    return {
        "gold_norm": float(gold.norm()), "ranking_norm": float(rank.norm()),
        "auxiliary_norm": float(auxiliary.norm()), "total_norm": float(total.norm()),
        "gold_vs_ranking_cosine": cosine(gold, rank),
        "gold_vs_auxiliary_cosine": cosine(gold, auxiliary),
        "gold_vs_total_cosine": cosine(gold, total),
        "gold_dot_total": float(torch.dot(gold, total)),
    }
