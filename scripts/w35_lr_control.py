"""Fixed LR-only contrast; data, optimizer roles and batch remain common."""

from __future__ import annotations

import copy

ARMS = ("recent_diagnostic_lr", "original_adapter_lr")
RECENT = {
    "w25_summary_adapter": 2e-5, "bridge": 2e-5, "residual": 2e-5,
    "lora": 1e-5, "expert_adapter": 2e-5,
}
ORIGINAL = {
    "w25_summary_adapter": 2e-5, "bridge": 2e-6, "residual": 2e-6,
    "lora": 1e-6, "expert_adapter": 2e-6,
}


def phase_for_arm(phase: dict, arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError("Unregistered LR arm")
    if (phase["learning_rates"] != RECENT or set(phase["train_roles"]) != set(RECENT)
            or phase["top_decoder_layer_count"] != 0):
        raise PermissionError("Source train phase differs from registered adapter-only control")
    result = copy.deepcopy(phase)
    result["learning_rates"] = dict(RECENT if arm == ARMS[0] else ORIGINAL)
    return result


def paired_train_pack(pack: dict, source_sha: str, config_sha: str) -> dict:
    if pack["config_sha256"] != source_sha:
        raise ValueError("Source Train-pack registration changed")
    # Both arms deliberately share the exact same payload; no option augmentation.
    source = pack["arms"]["format_aligned"]
    return {"config_sha256": config_sha, "context": pack["context"],
            "arms": {arm: source for arm in ARMS}}
