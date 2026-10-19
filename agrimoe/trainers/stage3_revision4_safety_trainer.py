"""Token-distilled Group-DRO trainer for Stage 3 Revision 4."""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from agrimoe.models.language.qwen_revision4_bridge import (
    QwenRevision4VisionLanguageBridge,
)
from agrimoe.models.moe.qwen_revision4 import QwenRevision4MoEController

from .objective_aligned_vlm_trainer import objective_aligned_loss
from .stage3_objective_aligned_trainer import Stage3ObjectiveAlignedTrainer


@dataclass(frozen=True)
class AnswerTokenDistribution:
    """Compressed Teacher categories for answer-token vocabulary distillation."""

    support_ids: torch.Tensor
    support_mask: torch.Tensor
    category_probabilities: torch.Tensor
    gold_ids: torch.Tensor
    sample_indices: torch.Tensor
    batch_size: int


def compress_answer_token_distribution(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    top_k: int = 32,
) -> AnswerTokenDistribution:
    """Compress Teacher logits into Top-K, gold, and residual-mass categories."""

    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("logits and labels must have shapes [B, S, V] and [B, S]")
    if top_k <= 0 or top_k >= logits.shape[-1]:
        raise ValueError("top_k must be positive and smaller than vocabulary size")
    shifted_logits = logits[:, :-1].float()
    shifted_labels = labels[:, 1:]
    valid = shifted_labels != -100
    if not valid.any():
        raise ValueError("distillation batch contains no answer tokens")
    flat_logits = shifted_logits[valid]
    gold_ids = shifted_labels[valid]
    sample_grid = torch.arange(logits.shape[0], device=logits.device)[:, None]
    sample_indices = sample_grid.expand_as(shifted_labels)[valid]

    top_values, top_ids = flat_logits.topk(top_k, dim=-1)
    log_normalizer = torch.logsumexp(flat_logits, dim=-1, keepdim=True)
    top_probabilities = (top_values - log_normalizer).exp()
    gold_values = flat_logits.gather(1, gold_ids[:, None])
    gold_probabilities = (gold_values - log_normalizer).exp()
    gold_is_duplicate = (top_ids == gold_ids[:, None]).any(dim=-1, keepdim=True)
    gold_mask = ~gold_is_duplicate
    support_ids = torch.cat((top_ids, gold_ids[:, None]), dim=-1)
    support_mask = torch.cat(
        (torch.ones_like(top_ids, dtype=torch.bool), gold_mask), dim=-1
    )
    support_probabilities = torch.cat((top_probabilities, gold_probabilities), dim=-1)
    support_probabilities = support_probabilities * support_mask
    other_probability = (1.0 - support_probabilities.sum(dim=-1, keepdim=True)).clamp_min(
        1e-9
    )
    categories = torch.cat((support_probabilities, other_probability), dim=-1)
    categories = categories / categories.sum(dim=-1, keepdim=True)
    return AnswerTokenDistribution(
        support_ids=support_ids.detach(),
        support_mask=support_mask.detach(),
        category_probabilities=categories.detach(),
        gold_ids=gold_ids.detach(),
        sample_indices=sample_indices.detach(),
        batch_size=logits.shape[0],
    )


def answer_token_logit_distillation(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher: AnswerTokenDistribution,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return mean token KL, per-sample KL, and individual token risks."""

    if student_logits.ndim != 3 or labels.shape != student_logits.shape[:2]:
        raise ValueError("student logits and labels have incompatible shapes")
    shifted_logits = student_logits[:, :-1].float()
    shifted_labels = labels[:, 1:]
    valid = shifted_labels != -100
    flat_logits = shifted_logits[valid]
    gold_ids = shifted_labels[valid]
    if flat_logits.shape[0] != teacher.support_ids.shape[0]:
        raise ValueError("Teacher and Student answer-token counts differ")
    if not torch.equal(gold_ids, teacher.gold_ids):
        raise ValueError("Teacher and Student gold answer tokens differ")

    log_normalizer = torch.logsumexp(flat_logits, dim=-1, keepdim=True)
    support_values = flat_logits.gather(1, teacher.support_ids)
    support_probabilities = (support_values - log_normalizer).exp()
    support_probabilities = support_probabilities * teacher.support_mask
    other_probability = (1.0 - support_probabilities.sum(dim=-1, keepdim=True)).clamp_min(
        1e-9
    )
    student_categories = torch.cat((support_probabilities, other_probability), dim=-1)
    student_categories = student_categories / student_categories.sum(
        dim=-1, keepdim=True
    )
    teacher_categories = teacher.category_probabilities.to(student_categories.dtype)
    token_kl = (
        teacher_categories
        * (
            teacher_categories.clamp_min(1e-9).log()
            - student_categories.clamp_min(1e-9).log()
        )
    ).sum(dim=-1)

    per_sample_sum = token_kl.new_zeros(teacher.batch_size)
    per_sample_count = token_kl.new_zeros(teacher.batch_size)
    per_sample_sum.scatter_add_(0, teacher.sample_indices, token_kl)
    per_sample_count.scatter_add_(
        0, teacher.sample_indices, torch.ones_like(token_kl)
    )
    per_sample = per_sample_sum / per_sample_count.clamp_min(1.0)
    return token_kl.mean(), per_sample, token_kl


class GroupDROCVaRState:
    """Track exponentiated task weights for upper-tail non-regression risk."""

    def __init__(self, num_groups: int, *, alpha: float = 0.25, eta: float = 0.05) -> None:
        if num_groups <= 0 or not 0 < alpha <= 1 or eta <= 0:
            raise ValueError("invalid Group-DRO/CVaR configuration")
        self.num_groups = num_groups
        self.alpha = alpha
        self.eta = eta
        self.weights = torch.full((num_groups,), 1.0 / num_groups)

    def loss(
        self, per_sample_risk: torch.Tensor, task_ids: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if per_sample_risk.ndim != 1 or task_ids.shape != per_sample_risk.shape:
            raise ValueError("per-sample risk and task IDs must have shape [B]")
        risks: dict[int, torch.Tensor] = {}
        for group in range(self.num_groups):
            values = per_sample_risk[task_ids == group]
            if values.numel() == 0:
                continue
            tail_count = max(1, math.ceil(self.alpha * values.numel()))
            risks[group] = values.topk(tail_count).values.mean()
        if not risks:
            raise ValueError("batch contains no registered Group-DRO task")

        with torch.no_grad():
            for group, risk in risks.items():
                self.weights[group] *= torch.exp(
                    torch.tensor(self.eta) * risk.detach().float().cpu()
                )
            self.weights /= self.weights.sum().clamp_min(1e-9)
        present = torch.tensor(sorted(risks), device=per_sample_risk.device)
        active_weights = self.weights[present.cpu()].to(per_sample_risk.device)
        active_weights = active_weights / active_weights.sum().clamp_min(1e-9)
        active_risks = torch.stack([risks[int(group)] for group in present.tolist()])
        loss = (active_weights * active_risks).sum()
        return loss, {
            "group_risks": {
                str(group): float(risk.detach().cpu()) for group, risk in risks.items()
            },
            "weights": self.weights.tolist(),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "num_groups": self.num_groups,
            "alpha": self.alpha,
            "eta": self.eta,
            "weights": self.weights.clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            state["num_groups"] != self.num_groups
            or state["alpha"] != self.alpha
            or state["eta"] != self.eta
        ):
            raise ValueError("Group-DRO state does not match the R4 protocol")
        weights = state["weights"].float().cpu()
        if weights.shape != self.weights.shape or not torch.isfinite(weights).all():
            raise ValueError("invalid Group-DRO weights")
        self.weights = weights / weights.sum().clamp_min(1e-9)


class Stage3Revision4SafetyTrainer(Stage3ObjectiveAlignedTrainer):
    """Train only R4 semantic parameters against an in-place frozen M2 Teacher."""

    def __init__(
        self,
        *args: Any,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        token_distillation_weight: float = 1.0,
        group_cvar_weight: float = 1.0,
        distillation_top_k: int = 32,
        checkpoint_interval_steps: int = 500,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if min(
            token_distillation_weight,
            group_cvar_weight,
            distillation_top_k,
            checkpoint_interval_steps,
        ) <= 0:
            raise ValueError("R4 safety weights and intervals must be positive")
        if not isinstance(self.model, QwenRevision4VisionLanguageBridge):
            raise TypeError("R4 trainer requires QwenRevision4VisionLanguageBridge")
        controller = getattr(self.model, "moe_controller", None)
        if not isinstance(controller, QwenRevision4MoEController):
            raise TypeError("R4 trainer requires QwenRevision4MoEController")
        self.scheduler = scheduler
        self.token_distillation_weight = token_distillation_weight
        self.group_cvar_weight = group_cvar_weight
        self.distillation_top_k = distillation_top_k
        self.checkpoint_interval_steps = checkpoint_interval_steps
        self.group_dro = GroupDROCVaRState(6, alpha=0.25, eta=0.05)
        self.global_optimizer_step = 0

    def _disable_frozen_dropout(self) -> None:
        # Frozen stochastic layers would appear as false Teacher–Student disagreement.
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.eval()

    def _save_resumable(self, epoch: int, next_batch_index: int) -> None:
        trainable = {
            name: tensor.detach().cpu()
            for name, tensor in self.model.state_dict().items()
            if name in self.checkpoint_parameter_names
            or any(
                name.startswith(f"{prefix}.")
                for prefix in self.checkpoint_parameter_names
            )
        }
        payload = {
            "format_version": 1,
            "trainable_model": trainable,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "group_dro": self.group_dro.state_dict(),
            "epoch": epoch,
            "next_batch_index": next_batch_index,
            "global_optimizer_step": self.global_optimizer_step,
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "cuda_random_state": torch.cuda.get_rng_state_all(),
        }
        path = self.output_dir / (
            f"resumable_step_{self.global_optimizer_step:06d}.pt"
        )
        torch.save(payload, path)
        torch.save(payload, self.output_dir / "resumable_latest.pt")

    def _train_epoch(self, loader: Any, epoch: int) -> dict[str, float]:
        self.model.train()
        self._disable_frozen_dropout()
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)
        self.optimizer.zero_grad(set_to_none=True)
        totals = {
            "loss": 0.0,
            "answer_ce": 0.0,
            "token_logit_kd": 0.0,
            "group_dro_cvar": 0.0,
            "teacher_sample_nll": 0.0,
            "student_sample_nll": 0.0,
            "stage2_loss": 0.0,
            "moe_loss": 0.0,
            "router_kl": 0.0,
        }
        batch_count = 0
        controller = self.model.moe_controller
        auxiliary_weight = float(self.model.auxiliary_weight)
        for batch_index, batch in enumerate(loader):
            batch = batch.to(self.device)
            controller.set_training_progress(1.0)
            with controller.teacher_routing(), torch.no_grad(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.config.amp and self.device.type == "cuda",
            ):
                teacher_output = self.model.forward_with_answer_logits(batch)
            teacher_targets = compress_answer_token_distribution(
                teacher_output["answer_logits"],
                teacher_output["answer_labels"],
                top_k=self.distillation_top_k,
            )
            teacher_nll = teacher_output["per_sample_language_loss"].detach()
            controller.capture_teacher_routes()
            del teacher_output

            try:
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.config.amp and self.device.type == "cuda",
                ):
                    output = self.model.forward_with_answer_logits(batch)
                    base_loss, answer_ce = objective_aligned_loss(
                        output,
                        objective=self.language_objective,
                        auxiliary_weight=auxiliary_weight,
                    )
                    token_kd, per_sample_kd, _ = answer_token_logit_distillation(
                        output["answer_logits"],
                        output["answer_labels"],
                        teacher_targets,
                    )
                    group_cvar, _ = self.group_dro.loss(
                        per_sample_kd, batch.stage2.task_ids
                    )
                    total_loss = (
                        base_loss
                        + self.token_distillation_weight * token_kd
                        + self.group_cvar_weight * group_cvar
                    )
                    scaled_loss = total_loss / self.config.accumulation_steps
            finally:
                controller.clear_teacher_routes()

            self.scaler.scale(scaled_loss).backward()
            should_step = (batch_index + 1) % self.config.accumulation_steps == 0 or (
                batch_index + 1 == len(loader)
            )
            if should_step:
                self.scaler.unscale_(self.optimizer)
                trainable = [
                    parameter
                    for parameter in self.model.parameters()
                    if parameter.requires_grad
                ]
                torch.nn.utils.clip_grad_norm_(trainable, self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.global_optimizer_step += 1
                if self.global_optimizer_step % self.checkpoint_interval_steps == 0:
                    self._save_resumable(epoch, batch_index + 1)

            router_kl = torch.stack(
                [layer.last_router_kl.detach().float() for layer in controller.layers]
            ).mean()
            values = {
                "loss": total_loss,
                "answer_ce": answer_ce,
                "token_logit_kd": token_kd,
                "group_dro_cvar": group_cvar,
                "teacher_sample_nll": teacher_nll.mean(),
                "student_sample_nll": output["per_sample_language_loss"].mean(),
                "stage2_loss": output["stage2_loss"],
                "moe_loss": output["moe_loss"],
                "router_kl": router_kl,
            }
            for name, value in values.items():
                totals[name] += float(value.detach().item())
            batch_count += 1
            logging.info(
                "stage3-r4 epoch=%d batch=%d/%d loss=%.6f kd=%.6f cvar=%.6f",
                epoch,
                batch_index + 1,
                len(loader),
                total_loss.item(),
                token_kd.item(),
                group_cvar.item(),
            )
            del output, teacher_targets
        return {name: value / batch_count for name, value in totals.items()}


__all__ = [
    "AnswerTokenDistribution",
    "GroupDROCVaRState",
    "Stage3Revision4SafetyTrainer",
    "answer_token_logit_distillation",
    "compress_answer_token_distribution",
]
