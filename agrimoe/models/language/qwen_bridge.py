"""Qwen causal-language bridge driven by Stage 2 visual Query prefixes."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen2ForCausalLM
from transformers.generation.logits_process import LogitsProcessor

from agrimoe.data import VisionLanguageBatch
from agrimoe.models.moe import QwenSemanticMoEController, SemanticMoEConfig
from agrimoe.models.query_former import Stage2TrainingModel

from .answer_mode_router import answer_mode_spec


def per_sample_causal_language_loss(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Average next-token cross entropy independently for each unpadded answer."""

    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("logits and labels must have shapes [B, S, V] and [B, S]")
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    token_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(shift_labels)
    valid = shift_labels != -100
    return (token_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)


class RequireAlphanumericFirstToken(LogitsProcessor):
    """Prevent greedy decoding from terminating with punctuation-only output."""

    def __init__(self, allowed_token_ids: tuple[int, ...]) -> None:
        if not allowed_token_ids:
            raise ValueError("at least one alphanumeric token ID is required")
        self.allowed_token_ids = allowed_token_ids
        self.is_first_step = True

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        del input_ids
        if not self.is_first_step:
            return scores
        self.is_first_step = False
        allowed = torch.zeros(scores.shape[-1], dtype=torch.bool, device=scores.device)
        valid_ids = [token_id for token_id in self.allowed_token_ids if token_id < len(allowed)]
        allowed[valid_ids] = True
        return scores.masked_fill(~allowed.unsqueeze(0), -torch.inf)


class PredictedConceptLanguageResidual(nn.Module):
    """Inject soft predicted crop/disease semantics into existing visual-prefix slots."""

    def __init__(
        self,
        language_model: nn.Module,
        tokenizer: Any,
        category_terms: dict[str, tuple[str, ...]],
        category_slices: dict[str, tuple[int, int]],
        *,
        top_k: int = 5,
        temperature: float = 0.5,
    ) -> None:
        super().__init__()
        if set(category_terms) != {"crop", "disease"}:
            raise ValueError("predicted concept residual requires crop and disease terms")
        if set(category_slices) != set(category_terms):
            raise ValueError("category terms and slices must have identical keys")
        if top_k <= 0 or temperature <= 0:
            raise ValueError("top_k and temperature must be positive")
        self.category_names = ("crop", "disease")
        self.category_slices = {
            name: tuple(int(value) for value in category_slices[name])
            for name in self.category_names
        }
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.gates = nn.Parameter(torch.zeros(len(self.category_names)))
        embedding_layer = language_model.get_input_embeddings()
        for name in self.category_names:
            start, end = self.category_slices[name]
            terms = category_terms[name]
            if start < 0 or end <= start or end - start != len(terms):
                raise ValueError(f"invalid {name} concept slice")
            vectors = []
            for term in terms:
                token_ids = tokenizer.encode(
                    term.replace("_", " "), add_special_tokens=False
                )
                if not token_ids:
                    raise ValueError(f"concept term has no language tokens: {term}")
                ids = torch.tensor(
                    token_ids,
                    dtype=torch.long,
                    device=embedding_layer.weight.device,
                )
                vectors.append(embedding_layer(ids).detach().float().mean(dim=0))
            self.register_buffer(
                f"{name}_language_embeddings",
                torch.stack(vectors),
                persistent=True,
            )

    def forward(
        self,
        visual_queries: torch.Tensor,
        query_mask: torch.Tensor,
        concept_logits: torch.Tensor,
    ) -> torch.Tensor:
        if visual_queries.ndim != 3 or query_mask.shape != visual_queries.shape[:2]:
            raise ValueError("visual queries and query mask do not align")
        if concept_logits.ndim != 2 or len(concept_logits) != len(visual_queries):
            raise ValueError("concept_logits must have shape [B, C]")
        if visual_queries.shape[1] < len(self.category_names):
            raise ValueError("predicted concept residual requires two visual-prefix slots")
        output = visual_queries.clone()
        for slot, name in enumerate(self.category_names):
            start, end = self.category_slices[name]
            if end > concept_logits.shape[1]:
                raise ValueError(f"{name} concept slice exceeds logits")
            scores = concept_logits[:, start:end].float() / self.temperature
            selected_count = min(self.top_k, scores.shape[1])
            values, indices = scores.topk(selected_count, dim=-1)
            weights = values.softmax(dim=-1)
            embeddings = getattr(self, f"{name}_language_embeddings")
            semantic = (embeddings[indices] * weights[:, :, None]).sum(dim=1)
            confidence = scores.softmax(dim=-1).amax(dim=-1, keepdim=True).detach()
            residual = (
                torch.tanh(self.gates[slot])
                * confidence
                * semantic.to(visual_queries.dtype)
            )
            residual = residual.masked_fill(~query_mask[:, slot : slot + 1], 0.0)
            output[:, slot] = output[:, slot] + residual
        return output


class PredictedConceptPrefix(nn.Module):
    """Prepend explicit crop/disease tag and soft-prediction tokens to Qwen."""

    def __init__(
        self,
        language_model: nn.Module,
        tokenizer: Any,
        category_terms: dict[str, tuple[str, ...]],
        category_slices: dict[str, tuple[int, int]],
        *,
        top_k: int = 5,
        temperature: float = 0.5,
    ) -> None:
        super().__init__()
        if set(category_terms) != {"crop", "disease"}:
            raise ValueError("predicted concept prefix requires crop and disease terms")
        if set(category_slices) != set(category_terms):
            raise ValueError("category terms and slices must have identical keys")
        if top_k <= 0 or temperature <= 0:
            raise ValueError("top_k and temperature must be positive")
        self.category_names = ("crop", "disease")
        self.category_slices = {
            name: tuple(int(value) for value in category_slices[name])
            for name in self.category_names
        }
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        # Unit initialization avoids the V3 failure where a zero gate stayed near 5e-4.
        self.log_scales = nn.Parameter(torch.zeros(len(self.category_names)))
        embedding_layer = language_model.get_input_embeddings()
        for name in self.category_names:
            start, end = self.category_slices[name]
            terms = category_terms[name]
            if start < 0 or end <= start or end - start != len(terms):
                raise ValueError(f"invalid {name} concept slice")
            vectors = []
            for term in terms:
                token_ids = tokenizer.encode(
                    term.replace("_", " "), add_special_tokens=False
                )
                if not token_ids:
                    raise ValueError(f"concept term has no language tokens: {term}")
                ids = torch.tensor(
                    token_ids,
                    dtype=torch.long,
                    device=embedding_layer.weight.device,
                )
                vectors.append(embedding_layer(ids).detach().float().mean(dim=0))
            tag_ids = tokenizer.encode(f"{name}:", add_special_tokens=False)
            if not tag_ids:
                raise ValueError(f"category tag has no language tokens: {name}")
            tag_tensor = torch.tensor(
                tag_ids,
                dtype=torch.long,
                device=embedding_layer.weight.device,
            )
            self.register_buffer(
                f"{name}_language_embeddings",
                torch.stack(vectors),
                persistent=True,
            )
            self.register_buffer(
                f"{name}_tag_embedding",
                embedding_layer(tag_tensor).detach().float().mean(dim=0),
                persistent=True,
            )

    def forward(
        self,
        visual_queries: torch.Tensor,
        query_mask: torch.Tensor,
        concept_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if visual_queries.ndim != 3 or query_mask.shape != visual_queries.shape[:2]:
            raise ValueError("visual queries and query mask do not align")
        if concept_logits.ndim != 2 or len(concept_logits) != len(visual_queries):
            raise ValueError("concept_logits must have shape [B, C]")
        prefix_parts = []
        for category_index, name in enumerate(self.category_names):
            start, end = self.category_slices[name]
            if end > concept_logits.shape[1]:
                raise ValueError(f"{name} concept slice exceeds logits")
            scores = concept_logits[:, start:end].float() / self.temperature
            selected_count = min(self.top_k, scores.shape[1])
            values, indices = scores.topk(selected_count, dim=-1)
            weights = values.softmax(dim=-1)
            embeddings = getattr(self, f"{name}_language_embeddings")
            semantic = (embeddings[indices] * weights[:, :, None]).sum(dim=1)
            scale = self.log_scales[category_index].clamp(-2.0, 2.0).exp()
            tag = getattr(self, f"{name}_tag_embedding").expand_as(semantic)
            prefix_parts.extend((tag, scale * semantic))
        prefix = torch.stack(prefix_parts, dim=1).to(visual_queries.dtype)
        prefix_mask = torch.ones(
            prefix.shape[:2], dtype=torch.bool, device=query_mask.device
        )
        return (
            torch.cat((prefix, visual_queries), dim=1),
            torch.cat((prefix_mask, query_mask), dim=1),
        )


class QwenVisionLanguageBridge(nn.Module):
    """Project Query-Former outputs into a Qwen soft visual prefix."""

    SYSTEM_PROMPT = (
        "You are an agricultural plant-disease expert. Answer the user's question "
        "from the visual evidence and be concise."
    )

    def __init__(
        self,
        stage2_model: Stage2TrainingModel,
        language_model: nn.Module,
        tokenizer: Any,
        query_output_dim: int,
        *,
        auxiliary_weight: float = 0.2,
        max_answer_tokens: int = 128,
        max_sequence_tokens: int = 1024,
    ) -> None:
        super().__init__()
        if query_output_dim <= 0 or auxiliary_weight < 0:
            raise ValueError("query_output_dim must be positive and auxiliary_weight non-negative")
        if max_answer_tokens <= 0 or max_sequence_tokens <= 0:
            raise ValueError("token limits must be positive")
        if max_answer_tokens >= max_sequence_tokens:
            raise ValueError("max_answer_tokens must be smaller than max_sequence_tokens")
        self.stage2_model = stage2_model
        self.language_model = language_model
        self.tokenizer = tokenizer
        hidden_size = int(language_model.config.hidden_size)
        self.visual_to_language = nn.Sequential(
            nn.LayerNorm(query_output_dim),
            nn.Linear(query_output_dim, hidden_size),
        )
        self.auxiliary_weight = auxiliary_weight
        self.max_answer_tokens = int(max_answer_tokens)
        self.max_sequence_tokens = int(max_sequence_tokens)
        self.moe_controller: QwenSemanticMoEController | None = None
        self.predicted_concept_residual: PredictedConceptLanguageResidual | None = None
        self.predicted_concept_prefix: PredictedConceptPrefix | None = None
        self.decoder_visual_summary_adapter: nn.Module | None = None
        self.decoder_expert_feature_adapter: nn.Module | None = None
        self.use_vision_boundaries = False
        self._suppress_visual_prefix = False
        tokens = tokenizer.convert_ids_to_tokens(range(len(tokenizer)))
        self.alphanumeric_token_ids = tuple(
            token_id
            for token_id, token in enumerate(tokens)
            if token is not None and any(character.isalnum() for character in token)
        )
        if tokenizer.eos_token_id is None:
            raise ValueError("Qwen tokenizer requires an EOS token")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

    @classmethod
    def from_pretrained(
        cls,
        stage2_model: Stage2TrainingModel,
        model_path: str | Path,
        query_output_dim: int,
        *,
        use_lora: bool = True,
        lora_rank: int = 8,
        auxiliary_weight: float = 0.2,
        dtype: torch.dtype = torch.bfloat16,
        max_answer_tokens: int = 128,
        max_sequence_tokens: int = 1024,
    ) -> QwenVisionLanguageBridge:
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        # Import the concrete Qwen class instead of AutoModelForCausalLM. Transformers 4.54
        # otherwise scans unrelated Gemma3n code that requires a newer, DOFA-incompatible timm.
        language_model = Qwen2ForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=dtype,
        )
        language_model.config.use_cache = False
        # The downloaded generation config contains sampling-only values. Greedy acceptance
        # decoding clears them explicitly to avoid misleading warnings and ensure determinism.
        language_model.generation_config.do_sample = False
        language_model.generation_config.temperature = None
        language_model.generation_config.top_p = None
        language_model.generation_config.top_k = None
        for parameter in language_model.parameters():
            parameter.requires_grad_(False)
        if use_lora:
            language_model = get_peft_model(
                language_model,
                LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=lora_rank,
                    lora_alpha=lora_rank * 2,
                    lora_dropout=0.05,
                    target_modules=("q_proj", "v_proj"),
                ),
            )
        return cls(
            stage2_model,
            language_model,
            tokenizer,
            query_output_dim,
            auxiliary_weight=auxiliary_weight,
            max_answer_tokens=max_answer_tokens,
            max_sequence_tokens=max_sequence_tokens,
        )

    def enable_semantic_moe(
        self,
        config: SemanticMoEConfig,
        *,
        layer_fraction: float = 1 / 3,
    ) -> None:
        """Replace Qwen's final FFNs after LoRA wrapping and retain their controller."""

        if self.moe_controller is not None:
            raise RuntimeError("semantic MoE has already been enabled")
        self.moe_controller = QwenSemanticMoEController.install(
            self.language_model,
            config,
            layer_fraction=layer_fraction,
        )

    def enable_predicted_concept_residual(
        self,
        category_terms: dict[str, tuple[str, ...]],
        category_slices: dict[str, tuple[int, int]],
        *,
        top_k: int = 5,
        temperature: float = 0.5,
    ) -> None:
        """Couple predicted entity distributions to Qwen without using target labels."""

        if self.predicted_concept_residual is not None:
            raise RuntimeError("predicted concept residual is already enabled")
        self.predicted_concept_residual = PredictedConceptLanguageResidual(
            self.language_model,
            self.tokenizer,
            category_terms,
            category_slices,
            top_k=top_k,
            temperature=temperature,
        )

    def enable_predicted_concept_prefix(
        self,
        category_terms: dict[str, tuple[str, ...]],
        category_slices: dict[str, tuple[int, int]],
        *,
        top_k: int = 5,
        temperature: float = 0.5,
    ) -> None:
        """Add dedicated predicted-entity slots without target-label conditioning."""

        if self.predicted_concept_prefix is not None:
            raise RuntimeError("predicted concept prefix is already enabled")
        self.predicted_concept_prefix = PredictedConceptPrefix(
            self.language_model,
            self.tokenizer,
            category_terms,
            category_slices,
            top_k=top_k,
            temperature=temperature,
        )

    def enable_decoder_visual_summary_adapter(self, adapter: nn.Module) -> None:
        """Install one optional decoder-only visual summary without changing Router input."""

        if getattr(self, "decoder_visual_summary_adapter", None) is not None:
            raise RuntimeError("decoder visual summary adapter is already enabled")
        self.decoder_visual_summary_adapter = adapter

    def _decoder_visual_summary(
        self,
        batch: VisionLanguageBatch,
        predictions: dict[str, torch.Tensor],
    ) -> torch.Tensor | None:
        adapter = getattr(self, "decoder_visual_summary_adapter", None)
        if adapter is None:
            return None
        return adapter(batch.stage2, predictions)

    def enable_decoder_expert_feature_adapter(self, adapter: nn.Module) -> None:
        """Install decoder-only atomic expert features without changing old summaries."""

        if getattr(self, "decoder_expert_feature_adapter", None) is not None:
            raise RuntimeError("decoder expert feature adapter is already enabled")
        self.decoder_expert_feature_adapter = adapter

    def _decoder_expert_features(
        self,
        batch: VisionLanguageBatch,
        predictions: dict[str, torch.Tensor],
    ) -> torch.Tensor | None:
        adapter = getattr(self, "decoder_expert_feature_adapter", None)
        if adapter is None:
            return None
        return adapter(batch.stage2, predictions)

    def _prepare_visual_queries(
        self, predictions: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        visual_queries = self.visual_to_language(predictions["projected_queries"])
        if self.predicted_concept_residual is not None:
            visual_queries = self.predicted_concept_residual(
                visual_queries,
                predictions["query_mask"],
                predictions["concept_logits"],
            )
        return visual_queries

    def _prepare_visual_prefix(
        self, predictions: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the complete predicted visual/entity prefix and its valid mask."""

        visual_queries = self._prepare_visual_queries(predictions)
        query_mask = predictions["query_mask"]
        if self.predicted_concept_prefix is not None:
            visual_queries, query_mask = self.predicted_concept_prefix(
                visual_queries,
                query_mask,
                predictions["concept_logits"],
            )
        if self._suppress_visual_prefix:
            # Keep the Stage 2 forward identical while removing every visual or
            # predicted-entity token from the actual Qwen input sequence.
            visual_queries = visual_queries[:, :0]
            query_mask = query_mask[:, :0]
        return visual_queries, query_mask

    @contextmanager
    def without_visual_prefix(self) -> Iterator[None]:
        """Temporarily evaluate the language decoder with a true text-only prompt."""

        previous = self._suppress_visual_prefix
        self._suppress_visual_prefix = True
        try:
            yield
        finally:
            self._suppress_visual_prefix = previous

    def encode_questions(self, questions: list[str] | tuple[str, ...]) -> torch.Tensor:
        """Mean Qwen token embeddings for Dynamic Text Query conditioning."""

        device = next(self.language_model.parameters()).device
        encoded = self.tokenizer(
            list(questions),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            embeddings = self.language_model.get_input_embeddings()(encoded.input_ids)
            mask = encoded.attention_mask.to(embeddings.dtype)[:, :, None]
            pooled = (embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return pooled.float().cpu()

    def _prompt_ids(self, question: str) -> list[int]:
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )

    def _bounded_prompt_ids(self, question: str) -> tuple[list[int], list[int]]:
        """Split a Qwen chat prompt at its native image placeholder inside the user turn."""

        placeholder = "<|vision_start|><|image_pad|><|vision_end|>"
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"{placeholder}\n{question}"},
        ]
        prompt_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        boundary_ids = [
            self.tokenizer.convert_tokens_to_ids(token)
            for token in ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
        ]
        positions = [
            index
            for index in range(len(prompt_ids) - len(boundary_ids) + 1)
            if prompt_ids[index : index + len(boundary_ids)] == boundary_ids
        ]
        if len(positions) != 1:
            raise RuntimeError("Qwen prompt must contain exactly one native image placeholder")
        position = positions[0]
        # Keep native start/end embeddings and replace only image_pad with visual queries.
        return prompt_ids[: position + 1], prompt_ids[position + 2 :]

    def _language_inputs(
        self,
        visual_queries: torch.Tensor,
        query_mask: torch.Tensor,
        questions: tuple[str, ...],
        answers: tuple[str, ...] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        embedding_layer = self.language_model.get_input_embeddings()
        sequences = []
        labels = []
        for index, question in enumerate(questions):
            valid_visual = visual_queries[index][query_mask[index]]
            if self.use_vision_boundaries:
                before_ids, after_ids = self._bounded_prompt_ids(question)
                before = embedding_layer(
                    torch.tensor(
                        before_ids, dtype=torch.long, device=visual_queries.device
                    )
                )
                after = embedding_layer(
                    torch.tensor(
                        after_ids, dtype=torch.long, device=visual_queries.device
                    )
                )
                sequence_parts = [
                    before,
                    valid_visual.to(before.dtype),
                    after,
                ]
                prefix_length = len(before) + len(valid_visual) + len(after)
            else:
                prompt_ids = torch.tensor(
                    self._prompt_ids(question),
                    dtype=torch.long,
                    device=visual_queries.device,
                )
                prompt_embeddings = embedding_layer(prompt_ids)
                sequence_parts = [
                    valid_visual.to(prompt_embeddings.dtype),
                    prompt_embeddings,
                ]
                prefix_length = len(valid_visual) + len(prompt_ids)
            sample_labels = [-100] * prefix_length
            if answers is not None:
                answer_ids = self.tokenizer.encode(
                    answers[index],
                    add_special_tokens=False,
                    truncation=True,
                    max_length=self.max_answer_tokens,
                ) + [self.tokenizer.eos_token_id]
                answer_tensor = torch.tensor(
                    answer_ids, dtype=torch.long, device=visual_queries.device
                )
                sequence_parts.append(embedding_layer(answer_tensor))
                sample_labels.extend(answer_ids)
            sequences.append(torch.cat(sequence_parts, dim=0))
            labels.append(sample_labels)

        max_length = max(len(sequence) for sequence in sequences)
        if max_length > self.max_sequence_tokens:
            raise ValueError(
                "visual-language sequence exceeds the registered maximum: "
                f"observed={max_length} maximum={self.max_sequence_tokens}"
            )
        hidden_size = sequences[0].shape[-1]
        inputs = sequences[0].new_zeros((len(sequences), max_length, hidden_size))
        attention_mask = torch.zeros(
            (len(sequences), max_length), dtype=torch.long, device=visual_queries.device
        )
        label_tensor = None
        if answers is not None:
            label_tensor = torch.full(
                (len(sequences), max_length),
                -100,
                dtype=torch.long,
                device=visual_queries.device,
            )
        for index, sequence in enumerate(sequences):
            length = len(sequence)
            inputs[index, :length] = sequence
            attention_mask[index, :length] = 1
            if label_tensor is not None:
                label_tensor[index, :length] = torch.tensor(
                    labels[index], dtype=torch.long, device=visual_queries.device
                )
        return inputs, attention_mask, label_tensor

    def forward(self, batch: VisionLanguageBatch) -> dict[str, Any]:
        answer_modes = getattr(batch, "answer_modes", ())
        if answer_modes:
            if len(answer_modes) != len(batch.answers):
                raise ValueError("answer mode count must match the language batch")
            options = getattr(batch, "options", ())
            valid_letters = getattr(batch, "valid_letters", ())
            if options and len(options) != len(answer_modes):
                raise ValueError("option groups must match the language batch")
            if valid_letters and len(valid_letters) != len(answer_modes):
                raise ValueError("valid-letter groups must match the language batch")
            contracts = []
            for index, mode in enumerate(answer_modes):
                contracts.append(
                    answer_mode_spec(
                        mode,
                        options=options[index] if options else (),
                        valid_letters=valid_letters[index] if valid_letters else (),
                        validate_candidates=bool(options or valid_letters),
                    )
                )
        else:
            contracts = []
        stage2_output = self.stage2_model(batch.stage2)
        predictions = stage2_output["predictions"]
        visual_queries, query_mask = self._prepare_visual_prefix(predictions)
        inputs, attention_mask, labels = self._language_inputs(
            visual_queries,
            query_mask,
            batch.questions,
            batch.answers,
        )
        if self.moe_controller is None:
            language_output = self.language_model(
                inputs_embeds=inputs,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
            moe_loss = language_output.loss.float() * 0.0
            moe_diagnostics = None
        else:
            with self.moe_controller.route(
                batch.stage2,
                predictions["pooled_query"],
                decoder_visual_summary=self._decoder_visual_summary(
                    batch, predictions
                ),
                decoder_expert_features=self._decoder_expert_features(
                    batch, predictions
                ),
            ):
                language_output = self.language_model(
                    inputs_embeds=inputs,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                )
            moe_loss = self.moe_controller.auxiliary_loss().float()
            moe_diagnostics = self.moe_controller.diagnostics()
        language_loss = language_output.loss.float()
        if labels is None:
            raise RuntimeError("training forward requires answer labels")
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
            "moe_diagnostics": moe_diagnostics,
            "answer_mode_specs": contracts,
            "stage2_output": stage2_output,
        }

    @torch.no_grad()
    def _normalize_candidate_answers(
        self,
        batch: VisionLanguageBatch,
        candidates: tuple[tuple[str, ...], ...],
    ) -> tuple[tuple[str, ...], ...]:
        if len(candidates) != len(batch.questions):
            raise ValueError("candidate groups must match the vision-language batch size")
        normalized = tuple(
            tuple(str(candidate).strip() for candidate in sample_candidates)
            for sample_candidates in candidates
        )
        if any(not sample_candidates for sample_candidates in normalized):
            raise ValueError("every sample requires at least one answer candidate")
        if any(
            not candidate
            for sample_candidates in normalized
            for candidate in sample_candidates
        ):
            raise ValueError("answer candidates must be non-empty")
        return normalized

    @torch.no_grad()
    def score_candidate_first_tokens(
        self,
        batch: VisionLanguageBatch,
        candidates: tuple[tuple[str, ...], ...],
    ) -> list[list[float]]:
        """Return next-token log-probabilities for single-token answer candidates."""

        normalized = self._normalize_candidate_answers(batch, candidates)
        token_ids = tuple(
            tuple(
                self.tokenizer.encode(candidate, add_special_tokens=False)
                for candidate in sample_candidates
            )
            for sample_candidates in normalized
        )
        if any(len(ids) != 1 for sample_candidates in token_ids for ids in sample_candidates):
            raise ValueError("first-token candidates must each encode to exactly one token")

        stage2_output = self.stage2_model(batch.stage2)
        predictions = stage2_output["predictions"]
        visual_queries, query_mask = self._prepare_visual_prefix(predictions)
        inputs, attention_mask, _ = self._language_inputs(
            visual_queries,
            query_mask,
            batch.questions,
            answers=None,
        )
        language_arguments = {
            "inputs_embeds": inputs,
            "attention_mask": attention_mask,
            "use_cache": False,
        }
        if self.moe_controller is None:
            language_output = self.language_model(**language_arguments)
        else:
            with self.moe_controller.route(
                batch.stage2,
                predictions["pooled_query"],
                decoder_visual_summary=self._decoder_visual_summary(
                    batch, predictions
                ),
                decoder_expert_features=self._decoder_expert_features(
                    batch, predictions
                ),
            ):
                language_output = self.language_model(**language_arguments)
        final_positions = attention_mask.sum(dim=1) - 1
        final_logits = language_output.logits[
            torch.arange(len(normalized), device=attention_mask.device), final_positions
        ].float()
        log_probabilities = final_logits.log_softmax(dim=-1)
        return [
            [float(log_probabilities[index, ids[0]].cpu()) for ids in sample_candidates]
            for index, sample_candidates in enumerate(token_ids)
        ]

    @torch.no_grad()
    def score_candidate_answers(
        self,
        batch: VisionLanguageBatch,
        candidates: tuple[tuple[str, ...], ...],
    ) -> list[list[float]]:
        """Return mean token log-likelihoods for each sample's answer candidates."""

        normalized = self._normalize_candidate_answers(batch, candidates)

        stage2_output = self.stage2_model(batch.stage2)
        predictions = stage2_output["predictions"]
        visual_queries, query_mask = self._prepare_visual_prefix(predictions)
        scores: list[list[float]] = [[] for _ in normalized]
        for candidate_index in range(max(len(group) for group in normalized)):
            # Keep the original batch shape so semantic Router context stays aligned. A
            # sample without this candidate position reuses its first candidate as a
            # discarded placeholder.
            answers = tuple(
                group[candidate_index] if candidate_index < len(group) else group[0]
                for group in normalized
            )
            inputs, attention_mask, labels = self._language_inputs(
                visual_queries,
                query_mask,
                batch.questions,
                answers,
            )
            if labels is None:
                raise RuntimeError("candidate scoring requires answer labels")
            language_arguments = {
                "inputs_embeds": inputs,
                "attention_mask": attention_mask,
                "use_cache": False,
            }
            if self.moe_controller is None:
                language_output = self.language_model(**language_arguments)
            else:
                with self.moe_controller.route(
                    batch.stage2,
                    predictions["pooled_query"],
                    decoder_visual_summary=self._decoder_visual_summary(
                        batch, predictions
                    ),
                    decoder_expert_features=self._decoder_expert_features(
                        batch, predictions
                    ),
                ):
                    language_output = self.language_model(**language_arguments)
            candidate_scores = -per_sample_causal_language_loss(
                language_output.logits, labels
            )
            for sample_index, group in enumerate(normalized):
                if candidate_index < len(group):
                    scores[sample_index].append(
                        float(candidate_scores[sample_index].float().cpu())
                    )
        return scores

    @torch.no_grad()
    def generate(
        self,
        batch: VisionLanguageBatch,
        max_new_tokens: int = 64,
        min_new_tokens: int = 2,
    ) -> list[str]:
        if not 0 < min_new_tokens <= max_new_tokens:
            raise ValueError("min_new_tokens must be positive and at most max_new_tokens")
        stage2_output = self.stage2_model(batch.stage2)
        predictions = stage2_output["predictions"]
        visual_queries, query_mask = self._prepare_visual_prefix(predictions)
        inputs, attention_mask, _ = self._language_inputs(
            visual_queries,
            query_mask,
            batch.questions,
            answers=None,
        )
        generation_arguments = {
            "inputs_embeds": inputs,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            # Prevent a punctuation-only first token from immediately terminating at EOS.
            "min_new_tokens": min_new_tokens,
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "logits_processor": [
                RequireAlphanumericFirstToken(self.alphanumeric_token_ids)
            ],
        }
        if self.moe_controller is None:
            generated = self.language_model.generate(**generation_arguments)
        else:
            # Generation invokes Qwen repeatedly for cached single-token steps, so router
            # context must remain active for the entire generate call rather than one forward.
            with self.moe_controller.route(
                batch.stage2,
                predictions["pooled_query"],
                decoder_visual_summary=self._decoder_visual_summary(
                    batch, predictions
                ),
                decoder_expert_features=self._decoder_expert_features(
                    batch, predictions
                ),
            ):
                generated = self.language_model.generate(**generation_arguments)
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)
