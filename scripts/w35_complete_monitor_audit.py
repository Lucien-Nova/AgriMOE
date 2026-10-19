"""Public-only five-mode monitor inputs and a fixed common-step comparison policy."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from scripts.evaluate_w35_label_blind_development import inference_batch
from scripts.w35_lr_control import ARMS
from scripts.w35_structured_output_audit import VARIANTS, public_candidates

TOKEN_LIMITS = {"generation": 96, "short": 32, "choice": 4, "numeric": 16, "numeric_range": 16}
COMMON_STEP = 10


def public_monitor_plan(sample, metadata: dict, dictionaries: dict) -> dict:
    """Only public inputs; sample.answer and record.candidates must never be consulted."""
    mode = sample.answer_mode
    if mode not in TOKEN_LIMITS:
        raise ValueError("Unregistered monitor answer mode")
    plans = {
        variant: () if mode == "generation" else public_candidates(
            dataset=metadata["dataset"], task_id=metadata["task_id"], answer_mode=mode,
            valid_letters=tuple(sample.valid_letters), dictionaries=dictionaries, variant=variant,
        ) for variant in VARIANTS
    }
    return {"sample_id": sample.stage2.sample_id, "dataset": metadata["dataset"],
            "task_category": metadata["task_category"], "task_id": metadata["task_id"],
            "answer_mode": mode, "question": sample.question,
            "options": list(sample.options), "valid_letters": list(sample.valid_letters),
            "max_new_tokens": TOKEN_LIMITS[mode],
            "candidates": {v: list(values) for v, values in plans.items()}}


def blind_monitor_batch(sample, collator):
    if sample.answer_mode not in TOKEN_LIMITS:
        raise ValueError("Unregistered monitor answer mode")
    prompt = SimpleNamespace(
        user=sample.question, answer_mode=sample.answer_mode,
        options=tuple(sample.options), valid_letters=tuple(sample.valid_letters),
    )
    batch = inference_batch(sample, prompt, collator)
    if any(batch.answers) or batch.stage2.concept_mask.any():
        raise ValueError("Reference/concept information crossed the inference boundary")
    return batch


def common_step_cases(training: dict, config_sha: str, output: Path) -> list[dict]:
    """Bind all predeclared cases after terminal training, never pick unequal last steps."""
    if (training.get("status") != "TRAIN_LR_ONLY_CONTROLLED_COMPLETED"
            or training.get("config_sha256") != config_sha
            or training.get("development_forwards") != 0 or training.get("test_forwards") != 0
            or training.get("automatic_model_replacement") is not False
            or set(training.get("arms", {})) != set(ARMS)):
        raise ValueError("Matching terminal LR-only training result required")
    cases = [{"name": "parent", "optimizer_updates": 0, "delta": None}]
    for arm in ARMS:
        result = training["arms"][arm]
        snapshots = result["snapshots"]
        steps = [v["step"] for v in snapshots]
        if len(steps) != len(set(steps)) or 0 not in steps or COMMON_STEP not in steps:
            raise ValueError("Unique parent and common-step snapshots required")
        if result["optimizer_updates"] < COMMON_STEP:
            raise ValueError("Arm did not reach the registered common step")
        snap = next(v for v in snapshots if v["step"] == COMMON_STEP)
        path = output / f"{arm}_step_{COMMON_STEP:04d}_delta.pt"
        if Path(snap["path"]).resolve() != path.resolve():
            raise ValueError("Snapshot path is not the registered common-step delta")
        digest = snap["sha256"]
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("Snapshot digest is malformed")
        if not result["checks"]["frozen_parameters_unchanged"]:
            raise ValueError("Training changed frozen parameters")
        cases.append({"name": arm, "optimizer_updates": COMMON_STEP,
                      "delta": {"path": str(path.resolve()), "sha256": digest},
                      "scope": "Common-step diagnostic only; CE rejection cannot be overridden"})
    return cases
