"""Reference-free fixed-variant predictions and strict diagnostic checkpoint identity."""

from __future__ import annotations

import math
from contextlib import nullcontext

from scripts.w35_complete_monitor_audit import TOKEN_LIMITS
from scripts.w35_structured_output_audit import VARIANTS

RESOURCE_ONLY_FIELDS = {
    "registered_at", "audit_output", "output", "logdir", "gpu_lock", "cuda_memory_fraction",
    "minimum_free_mib_at_launch", "implementation", "resource_amendment", "policy",
}


def validate_plan_rebinding(original_training: dict, current_training: dict) -> None:
    changed = {k for k in original_training.keys() | current_training.keys()
               if original_training.get(k) != current_training.get(k)}
    if changed - RESOURCE_ONLY_FIELDS:
        raise ValueError("A scientific field changed; old monitor plan cannot be rebound")


def validate_delta_header(delta: dict, case: dict, training_sha: str, parent: dict) -> None:
    expected = {"format_version": 1, "config_sha256": training_sha, "parent": parent,
                "arm": case["name"], "optimizer_updates": case["optimizer_updates"]}
    if any(delta.get(k) != v for k, v in expected.items()) or not delta.get("model_state"):
        raise ValueError("Diagnostic delta does not match the bound case identity")


def predict_public_variants(model, batch, plan: dict, *, score_context=nullcontext):
    """No reference input or per-sample variant selection; emit every registered variant."""
    if "reference" in plan or "answer" in plan or "prediction" in plan:
        raise ValueError("Inference plan must contain public inputs only")
    mode = plan["answer_mode"]
    if (mode not in TOKEN_LIMITS or plan["max_new_tokens"] != TOKEN_LIMITS[mode]
            or set(plan["candidates"]) != set(VARIANTS)
            or batch.answer_modes != (mode,) or any(batch.answers)
            or batch.stage2.concept_mask.any()):
        raise ValueError("Inference mode/length/reference/concept contract changed")
    values = {v: tuple(plan["candidates"][v]) for v in VARIANTS}
    if mode == "generation" and any(values.values()):
        raise ValueError("Generation tasks must not use answer candidates")
    for candidates in values.values():
        if len(candidates) != len(set(candidates)) or any(not v for v in candidates):
            raise ValueError("Empty or duplicate candidate surface")
    calls = {"generation_calls": 0, "candidate_score_calls": 0}
    generated = None
    if any(not candidates for candidates in values.values()):
        predictions = model.generate(batch, max_new_tokens=plan["max_new_tokens"])
        if len(predictions) != 1 or not isinstance(predictions[0], str):
            raise ValueError("Native generation must return one string")
        generated = predictions[0]
        calls["generation_calls"] += 1
    cache, outputs = {}, {}
    for variant in VARIANTS:
        candidates = values[variant]
        if candidates and candidates not in cache:
            with score_context():
                scored = model.score_candidate_answers(batch, (candidates,))
            if len(scored) != 1 or len(scored[0]) != len(candidates):
                raise ValueError("Candidate score shape differs")
            scores = [float(v) for v in scored[0]]
            if not all(math.isfinite(v) for v in scores):
                raise ValueError("Nonfinite candidate score")
            cache[candidates] = scores
            calls["candidate_score_calls"] += 1
        scores = cache.get(candidates)
        answer = (candidates[max(range(len(candidates)), key=lambda j: scores[j])]
                  if candidates else generated)
        outputs[variant] = {"prediction": answer, "candidates": list(candidates),
                            "candidate_scores": scores, "decoder_variant": variant}
    return outputs, calls
