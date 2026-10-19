import torch

from agrimoe.models.language.anchored_hierarchical_entity_probe import (
    AnchoredConditionalDiseaseResidual,
)


def make_model() -> AnchoredConditionalDiseaseResidual:
    return AnchoredConditionalDiseaseResidual(
        token_dim=8,
        crop_classes=3,
        disease_classes=5,
        question_task_classes=4,
        hidden_dim=16,
        context_dim=6,
        crop_adapter_rank=3,
        dropout=0.0,
        maximum_residual=1.5,
    )


def inputs() -> tuple[torch.Tensor, ...]:
    return (
        torch.randn(4, 7, 8),
        torch.ones(4, 7, dtype=torch.bool),
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([-1, 0, 2, 4]),
        torch.randn(4, 5),
        torch.tensor(
            [[0.2, 0.3, 0.5], [1.0, 0.0, 0.0], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]]
        ),
    )


def test_zero_initialized_residual_is_exact_frozen_baseline() -> None:
    model = make_model().eval()
    values = inputs()
    output = model(*values)
    base_logits = values[-2]

    assert torch.count_nonzero(output["residual_logits"]) == 0
    assert torch.allclose(output["disease_log_probs"], base_logits.log_softmax(-1))


def test_residual_is_bounded_and_probability_is_normalized() -> None:
    model = make_model().eval()
    torch.nn.init.normal_(model.residual_classifier.weight, std=0.5)
    output = model(*inputs())

    assert output["residual_logits"].abs().max() <= model.maximum_residual
    assert torch.allclose(
        output["disease_log_probs"].logsumexp(-1), torch.zeros(4), atol=1e-6
    )


def test_anchored_residual_has_finite_trainable_gradients() -> None:
    model = make_model().train()
    output = model(*inputs())
    loss = output["disease_log_probs"].square().mean()

    loss.backward()

    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
