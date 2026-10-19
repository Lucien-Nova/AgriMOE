"""Trainer and generation metrics for the Stage 2 Qwen visual-language bridge."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from rouge_score.rouge_scorer import RougeScorer

from agrimoe.evaluation import (
    concept_expert_mutual_information,
    expert_load_statistics,
    group_expert_mutual_information,
)


@dataclass(frozen=True)
class VisionLanguageTrainerConfig:
    output_dir: str
    epochs: int = 3
    accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    amp: bool = True
    generation_samples: int = 64
    max_new_tokens: int = 64
    evaluate_each_epoch: bool = True
    evaluate_final: bool = True

    def __post_init__(self) -> None:
        if min(self.epochs, self.accumulation_steps, self.generation_samples) <= 0:
            raise ValueError("epochs, accumulation_steps, and generation_samples must be positive")


def _answer_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def has_alphanumeric_text(text: str) -> bool:
    """Treat any Unicode letter or number as semantic generation content."""
    return any(character.isalnum() for character in text)


def answer_token_f1(prediction: str, reference: str) -> float:
    predicted = Counter(_answer_tokens(prediction))
    target = Counter(_answer_tokens(reference))
    overlap = sum((predicted & target).values())
    if not predicted or not target:
        return float(predicted == target)
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(target.values())
    return 2 * precision * recall / max(precision + recall, 1e-12)


def normalized_exact_match(prediction: str, reference: str) -> float:
    return float(_answer_tokens(prediction) == _answer_tokens(reference))


class VisionLanguageTrainer:
    """Train Query-Former, visual projector, and optional Qwen LoRA parameters."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        config: VisionLanguageTrainerConfig,
        device: torch.device,
        run_config: dict[str, Any] | None = None,
        evaluation_groups: Sequence[tuple[str, int]] | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.evaluation_groups = tuple(evaluation_groups or ())
        self.evaluation_epoch = 0
        # Router parameters may be intentionally frozen during the StableMoE-style final phase.
        # Remember the initial trainable set so the final checkpoint still contains those weights.
        self.checkpoint_parameter_names = {
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=config.amp and device.type == "cuda"
        )
        (self.output_dir / "run_config.json").write_text(
            json.dumps(
                {"trainer": asdict(config), "run": run_config or {}},
                indent=2,
                default=str,
            )
            + "\n"
        )

    def fit(self, train_loader: Any, val_loader: Any) -> list[dict[str, Any]]:
        history = []
        for epoch in range(self.config.epochs):
            train_metrics = self._train_epoch(train_loader, epoch)
            should_evaluate = self.config.evaluate_each_epoch or (
                self.config.evaluate_final and epoch + 1 == self.config.epochs
            )
            self.evaluation_epoch = epoch + 1
            val_metrics = self.evaluate(val_loader) if should_evaluate else {"deferred": True}
            record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
            history.append(record)
            with (self.output_dir / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            self.save_trainable_checkpoint(epoch + 1)
        return history

    def _train_epoch(self, loader: Any, epoch: int) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        totals = {
            "loss": 0.0,
            "language_loss": 0.0,
            "stage2_loss": 0.0,
            "moe_loss": 0.0,
        }
        batch_count = 0
        for batch_index, batch in enumerate(loader):
            batch = batch.to(self.device)
            controller = getattr(self.model, "moe_controller", None)
            if controller is not None:
                total_steps = self.config.epochs * len(loader)
                current_step = epoch * len(loader) + batch_index
                controller.set_training_progress(current_step / max(total_steps - 1, 1))
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.config.amp and self.device.type == "cuda",
            ):
                output = self.model(batch)
                scaled_loss = output["loss"] / self.config.accumulation_steps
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
            for name in totals:
                totals[name] += float(output[name].detach().item())
            batch_count += 1
            logging.info(
                "vlm epoch=%d batch=%d/%d loss=%.6f",
                epoch,
                batch_index + 1,
                len(loader),
                output["loss"].item(),
            )
        return {name: value / batch_count for name, value in totals.items()}

    @torch.no_grad()
    def evaluate(self, loader: Any) -> dict[str, Any]:
        self.model.eval()
        loss_sum = 0.0
        batch_count = 0
        predictions: list[str] = []
        references: list[str] = []
        routing_loads: list[torch.Tensor] = []
        routing_tasks: list[torch.Tensor] = []
        routing_modalities: list[torch.Tensor] = []
        routing_concepts: list[torch.Tensor] = []
        routing_concept_masks: list[torch.Tensor] = []
        group_loss_sum: Counter[str] = Counter()
        group_loss_count: Counter[str] = Counter()
        generated_groups: list[tuple[str, int]] = []
        sample_offset = 0
        for batch in loader:
            batch = batch.to(self.device)
            output = self.model(batch)
            loss_sum += float(output["loss"].item())
            batch_count += 1
            batch_size = len(batch.answers)
            batch_groups = self.evaluation_groups[
                sample_offset : sample_offset + batch_size
            ]
            if self.evaluation_groups:
                if len(batch_groups) != batch_size:
                    raise ValueError("evaluation group count does not match loader samples")
                group_keys = {f"{dataset}::task_{task_id}" for dataset, task_id in batch_groups}
                if len(group_keys) != 1:
                    raise ValueError(
                        "formal evaluation batches must not cross dataset-task buckets"
                    )
                group_key = group_keys.pop()
                group_loss_sum[group_key] += float(output["loss"].item()) * batch_size
                group_loss_count[group_key] += batch_size
            diagnostics = output.get("moe_diagnostics")
            if diagnostics is not None and diagnostics["layers"]:
                layer_loads = torch.tensor(
                    [layer["per_sample_load"] for layer in diagnostics["layers"]]
                ).mean(dim=0)
                routing_loads.append(layer_loads)
                routing_tasks.append(
                    batch.stage2.task_ids.masked_fill(~batch.stage2.task_mask, -1).cpu()
                )
                routing_concepts.append(batch.stage2.concept_targets.cpu())
                routing_concept_masks.append(batch.stage2.concept_mask.cpu())
                # One language sample can contain mixed visual tokens. The dominant valid
                # modality is used only as the group label for modality-expert MI.
                dominant_modalities = []
                for modality_ids, visual_mask in zip(
                    batch.stage2.modality_ids, batch.stage2.visual_mask
                ):
                    valid_ids = modality_ids[visual_mask]
                    dominant_modalities.append(
                        int(valid_ids.mode().values) if valid_ids.numel() else -1
                    )
                routing_modalities.append(torch.tensor(dominant_modalities))
            remaining = self.config.generation_samples - len(predictions)
            if remaining > 0:
                generated = self.model.generate(
                    batch, max_new_tokens=self.config.max_new_tokens
                )
                take = min(remaining, len(generated))
                predictions.extend(generated[:take])
                references.extend(batch.answers[:take])
                generated_groups.extend(batch_groups[:take])
            sample_offset += batch_size
        if self.evaluation_groups and sample_offset != len(self.evaluation_groups):
            raise ValueError("evaluation loader did not consume every registered group")
        if not predictions:
            raise ValueError("VLM evaluation produced no generated answers")
        rouge = RougeScorer(["rougeL"], use_stemmer=True)
        token_f1 = [
            answer_token_f1(prediction, reference)
            for prediction, reference in zip(predictions, references)
        ]
        exact = [
            normalized_exact_match(prediction, reference)
            for prediction, reference in zip(predictions, references)
        ]
        rouge_l = [
            rouge.score(reference, prediction)["rougeL"].fmeasure
            for prediction, reference in zip(predictions, references)
        ]
        records = []
        for index, (prediction, reference) in enumerate(zip(predictions, references)):
            record: dict[str, Any] = {
                "prediction": prediction,
                "reference": reference,
            }
            if generated_groups:
                dataset, task_id = generated_groups[index]
                record.update({"dataset": dataset, "task_id": task_id})
            records.append(record)
        generation_content = json.dumps(records, indent=2) + "\n"
        (self.output_dir / "generation_samples.json").write_text(generation_content)
        (self.output_dir / f"generation_samples_epoch_{self.evaluation_epoch:03d}.json").write_text(
            generation_content
        )
        metrics: dict[str, Any] = {
            "loss": loss_sum / batch_count,
            "exact_match": sum(exact) / len(exact),
            "token_f1": sum(token_f1) / len(token_f1),
            "rouge_l": sum(rouge_l) / len(rouge_l),
            "nonempty_rate": sum(has_alphanumeric_text(text) for text in predictions)
            / len(predictions),
            "generation_sample_count": len(predictions),
        }
        if self.evaluation_groups:
            if len(generated_groups) != len(self.evaluation_groups):
                raise ValueError(
                    "formal macro metrics require generation for all development samples"
                )
            bucket_f1: dict[str, list[float]] = {}
            for group, value in zip(generated_groups, token_f1):
                key = f"{group[0]}::task_{group[1]}"
                bucket_f1.setdefault(key, []).append(value)
            bucket_metrics = {
                key: {
                    "token_f1": sum(values) / len(values),
                    "loss": group_loss_sum[key] / group_loss_count[key],
                    "sample_count": len(values),
                }
                for key, values in sorted(bucket_f1.items())
            }
            metrics["dataset_task_metrics"] = bucket_metrics
            metrics["macro_dataset_task_token_f1"] = sum(
                item["token_f1"] for item in bucket_metrics.values()
            ) / len(bucket_metrics)
            metrics["macro_dataset_task_loss"] = sum(
                item["loss"] for item in bucket_metrics.values()
            ) / len(bucket_metrics)
        if routing_loads:
            per_sample_load = torch.cat(routing_loads)
            routing_metrics = {
                **expert_load_statistics(per_sample_load.mean(dim=0)),
                "task_expert_mutual_information": group_expert_mutual_information(
                    torch.cat(routing_tasks), per_sample_load
                ),
                "modality_expert_mutual_information": group_expert_mutual_information(
                    torch.cat(routing_modalities), per_sample_load
                ),
                "concept_expert_mutual_information": concept_expert_mutual_information(
                    torch.cat(routing_concepts),
                    torch.cat(routing_concept_masks),
                    per_sample_load,
                ),
            }
            metrics["routing"] = routing_metrics
            (self.output_dir / "routing_evaluation.json").write_text(
                json.dumps(routing_metrics, indent=2) + "\n"
            )
            epoch_routing_path = self.output_dir / (
                f"routing_evaluation_epoch_{self.evaluation_epoch:03d}.json"
            )
            epoch_routing_path.write_text(json.dumps(routing_metrics, indent=2) + "\n")
            # Preserve raw, aligned per-sample traces so intervention and stability metrics can
            # be recomputed offline without another expensive Qwen forward pass.
            trace = {
                "per_sample_load": per_sample_load,
                "task_ids": torch.cat(routing_tasks),
                "modality_ids": torch.cat(routing_modalities),
                "concept_targets": torch.cat(routing_concepts),
                "concept_mask": torch.cat(routing_concept_masks),
            }
            torch.save(trace, self.output_dir / "router_trace.pt")
            torch.save(
                trace,
                self.output_dir / f"router_trace_epoch_{self.evaluation_epoch:03d}.pt",
            )
        return metrics

    def save_trainable_checkpoint(self, next_epoch: int) -> None:
        # Frozen Qwen base weights already live in the model directory. Saving only trainable
        # tensors keeps each experiment checkpoint small and independently reproducible.
        trainable_names = self.checkpoint_parameter_names
        state = {
            name: value.detach().cpu()
            for name, value in self.model.state_dict().items()
            if name in trainable_names
            or any(name.startswith(f"{prefix}.") for prefix in trainable_names)
        }
        payload = {"trainable_model": state, "next_epoch": next_epoch}
        torch.save(payload, self.output_dir / f"checkpoint_epoch_{next_epoch:03d}.pt")
        torch.save(payload, self.output_dir / "checkpoint_trainable.pt")
