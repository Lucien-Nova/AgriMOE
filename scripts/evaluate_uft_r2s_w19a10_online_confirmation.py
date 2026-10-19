#!/usr/bin/env python3
"""Run W19-A10 with deterministic question-embedding reconstruction."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from scripts import evaluate_uft_r2s_w19a6_online_confirmation as base


EXPECTED_STATUS = "W19A10_THREE_D3_SEED_ONLINE_CONFIRMATION_PREREGISTERED"
_ORIGINAL_BUILD_UNIFIED_MODEL = base.build_unified_model


class ReconstructedQuestionEmbeddingCollator:
    """Inject the same Qwen mean embedding used by the frozen training caches."""

    def __init__(self, base_collator: Any, bridge: torch.nn.Module) -> None:
        self.base_collator = base_collator
        self.bridge = bridge
        self.expected_dim = int(
            bridge.stage2_model.query_model.text_projection.in_features
        )

    def __call__(self, samples: list[Any]) -> Any:
        if any(sample.stage2.text_embedding is not None for sample in samples):
            raise ValueError("reconstructed confirmation samples must not carry cached text")
        questions = [sample.question for sample in samples]
        embeddings = self.bridge.encode_questions(questions)
        if embeddings.shape != (len(samples), self.expected_dim):
            raise ValueError("reconstructed Qwen question embedding shape differs")
        enriched = [
            replace(
                sample,
                stage2=replace(sample.stage2, text_embedding=embeddings[index]),
            )
            for index, sample in enumerate(samples)
        ]
        return self.base_collator(enriched)


class FinalOnlineCollatorProxy:
    """Expose only fields consumed by the preserved W19-A6 main loop."""

    def __init__(self, revision3_collator: Any, bridge: torch.nn.Module) -> None:
        # The actual online RGB tokens receive the frozen R3 adapter in make_online_batch.
        # Therefore the language-side reconstruction intentionally uses the base collator.
        self.base_collator = ReconstructedQuestionEmbeddingCollator(
            revision3_collator.base_collator, bridge
        )
        self.rgb_adapter = revision3_collator.rgb_adapter


def build_unified_model_compatible(
    protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, Any, dict[str, Any]]:
    """Translate the legacy seed and install deterministic text reconstruction."""

    compatible = dict(protocol)
    compatible["execution"] = dict(protocol["execution"])
    compatible["execution"]["seed"] = int(protocol["execution"]["model_seed"])
    bridge, revision3_collator, audit = _ORIGINAL_BUILD_UNIFIED_MODEL(
        compatible, device
    )
    collator = FinalOnlineCollatorProxy(revision3_collator, bridge)
    audit = dict(audit)
    audit["question_embedding_reconstruction"] = {
        "method": "Qwen token-embedding attention-mask mean pooling",
        "source": "loaded frozen bridge.encode_questions",
        "embedding_dim": collator.base_collator.expected_dim,
        "model_or_parameter_change": False,
    }
    return bridge, collator, audit


def main() -> None:
    base.EXPECTED_STATUS = EXPECTED_STATUS
    base.build_unified_model = build_unified_model_compatible
    base.main()


if __name__ == "__main__":
    main()
