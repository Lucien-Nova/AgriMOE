"""Qwen bridge for Stage 3 Revision 5 spectral-aware training."""

from __future__ import annotations

from typing import Any

from agrimoe.data import VisionLanguageBatch

from .qwen_bridge import per_sample_causal_language_loss
from .qwen_revision4_bridge import QwenRevision4VisionLanguageBridge


class QwenRevision5VisionLanguageBridge(QwenRevision4VisionLanguageBridge):
    """Expose answer logits while retaining R5 context for auxiliary routing loss."""

    def forward_with_answer_logits(
        self, batch: VisionLanguageBatch
    ) -> dict[str, Any]:
        """Run one labeled forward and evaluate every R5 loss before context cleanup."""

        stage2_output = self.stage2_model(batch.stage2)
        predictions = stage2_output["predictions"]
        visual_queries, query_mask = self._prepare_visual_prefix(predictions)
        inputs, attention_mask, labels = self._language_inputs(
            visual_queries,
            query_mask,
            batch.questions,
            batch.answers,
        )
        if labels is None:
            raise RuntimeError("R5 distillation requires answer labels")
        if self.moe_controller is None:
            raise RuntimeError("R5 bridge requires an installed MoE controller")
        with self.moe_controller.route(
            batch.stage2,
            predictions["pooled_query"],
            decoder_visual_summary=self._decoder_visual_summary(batch, predictions),
            decoder_expert_features=self._decoder_expert_features(batch, predictions),
        ):
            language_output = self.language_model(
                inputs_embeds=inputs,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
            # Revision 2+ task-MI uses the active batch context. Computing this after
            # route() exits silently turns the full auxiliary objective into exact zero.
            moe_loss = self.moe_controller.auxiliary_loss().float()
        language_loss = language_output.loss.float()
        per_sample_language_loss = per_sample_causal_language_loss(
            language_output.logits, labels
        )
        total_loss = (
            language_loss
            + self.auxiliary_weight * stage2_output["losses"]["total"]
            + moe_loss
        )
        return {
            "loss": total_loss,
            "language_loss": language_loss,
            "per_sample_language_loss": per_sample_language_loss,
            "stage2_loss": stage2_output["losses"]["total"],
            "moe_loss": moe_loss,
            "moe_diagnostics": self.moe_controller.diagnostics(),
            "stage2_output": stage2_output,
            "answer_logits": language_output.logits,
            "answer_labels": labels,
        }


__all__ = ["QwenRevision5VisionLanguageBridge"]
