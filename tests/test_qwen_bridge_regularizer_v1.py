"""Offline CPU tests using a real tiny Qwen decoder and Revision 2 MoE."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
from agrimoe.models.language.qwen_bridge_regularizer_v1 import (
    QwenVisionLanguageBridgeRegularizerV1,
    install_regularizer_lifecycle_fix,
)
from agrimoe.models.moe.qwen_revision2 import QwenRevision2MoEController
from agrimoe.models.moe.semantic_revision2 import (
    Revision2SemanticMoEConfig,
    task_expert_mutual_information_loss,
)


class TinyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __len__(self):
        return 32

    def convert_ids_to_tokens(self, ids):
        return [f"token{i}" for i in ids]

    def apply_chat_template(self, messages, **kwargs):
        return [3, 4, 5]

    def encode(self, text, **kwargs):
        return [6, 7] if text == "leaf" else [8, 9, 10]

    def batch_decode(self, generated, **kwargs):
        return ["leaf" for _ in generated]


class TinyStage2(nn.Module):
    def __init__(self):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(2, 2, 8))

    def forward(self, batch):
        return {
            "predictions": {
                "projected_queries": self.queries,
                "query_mask": torch.ones(2, 2, dtype=torch.bool),
                "pooled_query": self.queries.mean(1),
            },
            "losses": {"total": self.queries.square().mean()},
        }


def make_model(cls=QwenVisionLanguageBridge, *, task_only=False):
    torch.manual_seed(17)
    lm = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=64, eos_token_id=2, pad_token_id=0,
        attention_dropout=0.0,
    ))
    model = cls(TinyStage2(), lm, TinyTokenizer(), 8,
                max_answer_tokens=8, max_sequence_tokens=32)
    config = Revision2SemanticMoEConfig(
        hidden_size=8, num_tasks=2, num_concepts=3, num_modalities=2,
        condition_dim=4, num_specialists=3, top_k=2,
        visual_feature_dim=8, router_noise=0.0, initialization_noise=0.0,
        balance_weight=0.0 if task_only else 0.01,
        z_loss_weight=0.0 if task_only else 0.001,
        task_mi_weight=0.5,
    )
    model.moe_controller = QwenRevision2MoEController.install(lm, config, layer_fraction=1)
    layer = model.moe_controller.layers[0]
    layer.router.set_semantic_progress(1.0)
    # Revision 2 starts semantic projections at zero; exercise nontrivial task MI.
    with torch.no_grad():
        layer.router.task_projection.weight.normal_(std=0.5)
    model.eval()
    return model


def make_batch():
    return SimpleNamespace(
        questions=("what?", "why?"), answers=("leaf", "disease"),
        stage2=SimpleNamespace(
            task_ids=torch.tensor([0, 1]), task_mask=torch.ones(2, dtype=torch.bool),
            concept_targets=torch.zeros(2, 3), concept_mask=torch.ones(2, 3, dtype=torch.bool),
            modality_ids=torch.tensor([[0, 1], [1, 0]]),
            visual_mask=torch.ones(2, 2, dtype=torch.bool),
        ),
    )


def assert_clean(model, controller):
    assert model.moe_controller is controller
    assert all(layer.context is None for layer in controller.layers)
    assert not any("regularizer" in key for key in model.state_dict())


@pytest.mark.parametrize("use_subclass", [False, True])
def test_real_forward_regularizer_and_router_gradient(use_subclass):
    old = make_model()
    old_result = old(make_batch())
    assert old_result["moe_loss"].item() == 0.0
    model = make_model(QwenVisionLanguageBridgeRegularizerV1 if use_subclass
                       else QwenVisionLanguageBridge)
    model.load_state_dict(old.state_dict(), strict=True)
    install_regularizer_lifecycle_fix(model)
    controller = model.moe_controller
    result = model(make_batch())
    assert torch.isfinite(result["moe_loss"])
    assert result["moe_loss"].item() > 0
    assert torch.allclose(result["language_loss"], old_result["language_loss"])
    assert torch.allclose(result["loss"], result["language_loss"]
                          + model.auxiliary_weight * result["stage2_loss"] + result["moe_loss"])
    result["moe_loss"].backward()
    grad = controller.layers[0].router.token_projection.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert_clean(model, controller)
    assert model.state_dict().keys() == old.state_dict().keys()


def test_task_mi_captured_before_context_exit():
    model = install_regularizer_lifecycle_fix(make_model(task_only=True))
    result = model(make_batch())
    layer = model.moe_controller.layers[0]
    batch = make_batch().stage2
    expected, mi = task_expert_mutual_information_loss(
        layer.router.last_probabilities, batch.task_ids, batch.task_mask, 2)
    assert mi.item() > 0
    assert torch.allclose(result["moe_loss"], expected * layer.config.task_mi_weight)
    assert torch.allclose(layer.last_task_mi, mi)
    result["moe_loss"].backward()
    grad = layer.router.task_projection.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_idempotent_install_continuous_forward_and_generate(monkeypatch):
    model = make_model()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    controller = model.moe_controller
    assert install_regularizer_lifecycle_fix(model) is model
    forward = model.forward
    assert install_regularizer_lifecycle_fix(model) is model
    assert model.forward is forward
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])
    first = model(make_batch())
    first["moe_loss"].backward()
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        controller.layers[0].router.task_projection.weight.zero_()
    calls = []
    auxiliary_loss = controller.auxiliary_loss

    def capture():
        calls.append(True)
        return auxiliary_loss()

    monkeypatch.setattr(controller, "auxiliary_loss", capture)
    assert model.generate(make_batch(), max_new_tokens=2, min_new_tokens=1) == ["leaf", "leaf"]
    assert calls == []
    assert_clean(model, controller)
    second = model(make_batch())
    assert len(calls) == 1
    assert second["moe_loss"] is not first["moe_loss"]
    assert not torch.allclose(second["moe_loss"], first["moe_loss"])
    second["moe_loss"].backward()
    assert_clean(model, controller)


@pytest.mark.parametrize("failure", ["language", "regularizer", "after_route"])
def test_exception_cleanup_and_fresh_retry(monkeypatch, failure):
    model = install_regularizer_lifecycle_fix(make_model())
    controller = model.moe_controller
    model(make_batch())["moe_loss"].backward()
    model.zero_grad(set_to_none=True)

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    original = model.language_model.forward
    with monkeypatch.context() as patch:
        if failure == "language":
            # Fail after the real MoE forward, while context is active.
            def fail_after_language(**kwargs):
                original(**kwargs)
                fail()

            patch.setattr(model.language_model, "forward", fail_after_language)
        elif failure == "regularizer":
            patch.setattr(controller, "auxiliary_loss", fail)
        else:
            patch.setattr(controller, "diagnostics", fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            model(make_batch())
    assert_clean(model, controller)
    retry = model(make_batch())
    retry["moe_loss"].backward()
    assert torch.isfinite(retry["moe_loss"]) and retry["moe_loss"].item() > 0
    assert_clean(model, controller)


def test_no_controller_passthrough():
    model = make_model()
    model.language_model.model.layers[0].mlp = nn.Linear(8, 8)
    model.moe_controller = None
    baseline = model(make_batch())
    install_regularizer_lifecycle_fix(model)
    fixed = model(make_batch())
    assert torch.allclose(baseline["loss"], fixed["loss"])
    assert fixed["moe_loss"].item() == 0
