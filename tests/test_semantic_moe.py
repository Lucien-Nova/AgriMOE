import torch
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from agrimoe.models.moe import (
    QwenSemanticMoEController,
    SemanticMoEConfig,
    SemanticRouterContext,
    SemanticSparseMoE,
)
from agrimoe.models.moe.semantic import modality_expert_mutual_information_loss


class TinyFFN(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size, bias=False),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.layers(hidden_states)


def make_config(**overrides: object) -> SemanticMoEConfig:
    values = {
        "hidden_size": 8,
        "num_tasks": 3,
        "num_concepts": 5,
        "num_modalities": 3,
        "condition_dim": 4,
        "num_specialists": 4,
        "top_k": 2,
        "router_noise": 0.0,
        "initialization_noise": 0.0,
    }
    values.update(overrides)
    return SemanticMoEConfig(**values)


def make_context(batch_size: int = 2) -> SemanticRouterContext:
    return SemanticRouterContext(
        task_ids=torch.tensor([0, 2][:batch_size]),
        task_mask=torch.ones(batch_size, dtype=torch.bool),
        concept_targets=torch.tensor(
            [[1, 0, 1, 0, 0], [0, 1, 0, 0, 0]], dtype=torch.float32
        )[:batch_size],
        concept_mask=torch.ones(batch_size, 5, dtype=torch.bool),
        modality_ids=torch.tensor([[0, 0, 1], [2, 2, -1]])[:batch_size],
        visual_mask=torch.tensor([[True, True, True], [True, True, False]])[:batch_size],
    )


def test_semantic_moe_preserves_dense_function_at_initialization() -> None:
    torch.manual_seed(4)
    dense = TinyFFN(8)
    reference = TinyFFN(8)
    reference.load_state_dict(dense.state_dict())
    moe = SemanticSparseMoE(dense, make_config())
    moe.set_context(make_context())
    hidden_states = torch.randn(2, 6, 8)

    output = moe(hidden_states)

    torch.testing.assert_close(output, reference(hidden_states), atol=1e-6, rtol=1e-6)
    assert moe.last_diagnostics is not None
    torch.testing.assert_close(moe.last_diagnostics.expert_load.sum(), torch.tensor(1.0))
    torch.testing.assert_close(
        moe.last_diagnostics.weighted_expert_load.sum(), torch.tensor(1.0)
    )
    torch.testing.assert_close(
        moe.last_diagnostics.per_sample_weighted_load.sum(dim=1), torch.ones(2)
    )


def test_route_zero_removes_only_specialist_residual_and_keeps_shared_dense() -> None:
    torch.manual_seed(8)
    dense = TinyFFN(8)
    moe = SemanticSparseMoE(
        dense,
        make_config(top_k=1, capacity_factor=10.0, initialization_noise=0.0),
    )
    moe.eval()
    moe.set_context(make_context(batch_size=1))
    hidden_states = torch.randn(1, 4, 8)
    with torch.no_grad():
        moe.router.projection.weight.zero_()
        moe.router.projection.bias.copy_(torch.tensor([4.0, 0.0, -1.0, -2.0]))
        moe.specialists[0].adapter[0].weight.fill_(0.1)
        moe.specialists[0].adapter[2].weight.fill_(0.2)

    baseline = moe(hidden_states)
    moe.router.zero_specialist_routes({0})
    zeroed = moe(hidden_states)

    assert not torch.equal(baseline, zeroed)
    torch.testing.assert_close(zeroed, dense(hidden_states), atol=1e-6, rtol=1e-6)


def test_weighted_load_distinguishes_tied_top_k_assignment_counts() -> None:
    router = SemanticSparseMoE(
        TinyFFN(8), make_config(capacity_factor=10.0)
    ).router
    with torch.no_grad():
        router.projection.weight.zero_()
        router.projection.bias.copy_(torch.tensor([3.0, 1.0, -1.0, -2.0]))
    hidden_states = torch.randn(2, 3, 8)
    condition = torch.zeros(2, 12)
    modality_ids = torch.zeros(2, 1, dtype=torch.long)
    visual_mask = torch.ones_like(modality_ids, dtype=torch.bool)

    _, _, diagnostics = router(hidden_states, condition, modality_ids, visual_mask)

    torch.testing.assert_close(diagnostics.expert_load[:2], torch.tensor([0.5, 0.5]))
    assert diagnostics.weighted_expert_load[0] > diagnostics.weighted_expert_load[1]
    torch.testing.assert_close(diagnostics.weighted_expert_load.sum(), torch.tensor(1.0))
    torch.testing.assert_close(
        diagnostics.per_sample_weighted_load.sum(dim=1), torch.ones(2)
    )


def test_semantic_moe_auxiliary_loss_backpropagates_to_router() -> None:
    moe = SemanticSparseMoE(TinyFFN(8), make_config())
    moe.set_context(make_context(batch_size=1))
    output = moe(torch.randn(1, 5, 8))
    loss = output.square().mean() + moe.auxiliary_loss()

    loss.backward()

    assert moe.router.projection.weight.grad is not None
    assert torch.isfinite(moe.router.projection.weight.grad).all()


def test_modality_mutual_information_prefers_separated_experts() -> None:
    modality_ids = torch.tensor([[0, 0], [1, 1]])
    visual_mask = torch.ones_like(modality_ids, dtype=torch.bool)
    separated = torch.tensor(
        [
            [[0.99, 0.01], [0.99, 0.01]],
            [[0.01, 0.99], [0.01, 0.99]],
        ]
    )
    uniform = torch.full_like(separated, 0.5)

    separated_loss, separated_mi = modality_expert_mutual_information_loss(
        separated, modality_ids, visual_mask, num_modalities=3
    )
    uniform_loss, uniform_mi = modality_expert_mutual_information_loss(
        uniform, modality_ids, visual_mask, num_modalities=3
    )

    assert separated_mi > 0.9
    assert separated_loss < uniform_loss
    assert uniform_mi == 0.0


def test_modality_mutual_information_is_zero_for_single_modality_batch() -> None:
    logits = torch.rand(2, 3, 4, requires_grad=True)
    probabilities = logits.softmax(dim=-1)
    modality_ids = torch.zeros(2, 2, dtype=torch.long)
    visual_mask = torch.ones_like(modality_ids, dtype=torch.bool)

    loss, mutual_information = modality_expert_mutual_information_loss(
        probabilities, modality_ids, visual_mask, num_modalities=3
    )
    loss.backward()

    assert loss == 0.0
    assert mutual_information == 0.0
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


class TinyDecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = TinyFFN(8)


class TinyQwen(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(TinyDecoderLayer() for _ in range(6))


def test_qwen_controller_replaces_only_final_third() -> None:
    model = TinyQwen()
    controller = QwenSemanticMoEController.install(model, make_config())

    assert controller.layer_indices == (4, 5)
    assert isinstance(model.model.layers[4].mlp, SemanticSparseMoE)
    assert isinstance(model.model.layers[5].mlp, SemanticSparseMoE)
    assert isinstance(model.model.layers[3].mlp, TinyFFN)


def test_router_lock_survives_training_progress_updates() -> None:
    model = TinyQwen()
    controller = QwenSemanticMoEController.install(model, make_config())

    controller.set_router_locked()
    controller.set_training_progress(0.5)

    assert controller.router_locked
    for layer in controller.layers:
        assert not any(
            parameter.requires_grad for parameter in layer.router.projection.parameters()
        )
        assert not any(
            parameter.requires_grad for parameter in layer.router.token_norm.parameters()
        )
        assert not any(
            parameter.requires_grad for parameter in layer.condition_encoder.parameters()
        )
        assert layer.router.active_noise == 0.0


def test_condition_only_router_is_invariant_to_token_hidden_states() -> None:
    router = SemanticSparseMoE(
        TinyFFN(8), make_config(use_token_condition=False, capacity_factor=10.0)
    ).router
    condition = torch.randn(2, 12)
    modality_ids = torch.zeros(2, 1, dtype=torch.long)
    visual_mask = torch.ones_like(modality_ids, dtype=torch.bool)

    first_indices, first_weights, _ = router(
        torch.randn(2, 3, 8), condition, modality_ids, visual_mask
    )
    second_indices, second_weights, _ = router(
        torch.randn(2, 3, 8) * 100, condition, modality_ids, visual_mask
    )

    torch.testing.assert_close(first_indices, second_indices)
    torch.testing.assert_close(first_weights, second_weights)


def test_condition_only_router_never_drops_sequence_routes() -> None:
    router = SemanticSparseMoE(
        TinyFFN(8), make_config(use_token_condition=False, capacity_factor=0.1)
    ).router
    hidden_states = torch.randn(3, 20, 8)
    condition = torch.zeros(3, 12)
    modality_ids = torch.zeros(3, 1, dtype=torch.long)
    visual_mask = torch.ones_like(modality_ids, dtype=torch.bool)

    _, weights, diagnostics = router(
        hidden_states, condition, modality_ids, visual_mask
    )

    assert diagnostics.dropped_fraction.item() == 0.0
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(3, 20))


def test_condition_only_random_routing_is_sample_level_not_token_level() -> None:
    router = SemanticSparseMoE(
        TinyFFN(8), make_config(use_token_condition=False, capacity_factor=10.0)
    ).router
    router.force_random = True
    hidden_states = torch.randn(3, 6, 8)
    condition = torch.randn(3, 12)
    modality_ids = torch.zeros(3, 1, dtype=torch.long)
    visual_mask = torch.ones_like(modality_ids, dtype=torch.bool)

    indices, weights, _ = router(hidden_states, condition, modality_ids, visual_mask)

    for sample_index in range(indices.shape[0]):
        torch.testing.assert_close(
            indices[sample_index], indices[sample_index, :1].expand_as(indices[sample_index])
        )
        torch.testing.assert_close(
            weights[sample_index], weights[sample_index, :1].expand_as(weights[sample_index])
        )


def test_forced_specialist_pair_has_equal_weight_and_restores_controller() -> None:
    controller = QwenSemanticMoEController.install(
        TinyQwen(), make_config(use_token_condition=False, capacity_factor=10.0)
    )
    router = controller.layers[0].router
    hidden_states = torch.randn(2, 3, 8)
    condition = torch.randn(2, 12)
    modality_ids = torch.zeros(2, 1, dtype=torch.long)
    visual_mask = torch.ones_like(modality_ids, dtype=torch.bool)

    with controller.force_specialist_pair(1, 3):
        indices, weights, diagnostics = router(
            hidden_states, condition, modality_ids, visual_mask
        )

    assert set(indices.unique().tolist()) == {1, 3}
    torch.testing.assert_close(weights, torch.full_like(weights, 0.5))
    torch.testing.assert_close(
        diagnostics.weighted_expert_load,
        torch.tensor([0.0, 0.5, 0.0, 0.5]),
    )
    assert router.forced_specialists is None


def test_visual_condition_is_zero_initialized_and_detached_from_stage2() -> None:
    controller = QwenSemanticMoEController.install(
        TinyQwen(),
        make_config(use_token_condition=False, visual_feature_dim=6),
    )
    context = make_context(batch_size=2)
    visual_summary = torch.randn(2, 6, requires_grad=True)
    targets = torch.full((2, 4), 0.25)

    loss = controller.router_utility_distillation_loss(
        context, targets, visual_summary
    )
    loss.backward()

    assert visual_summary.grad is None
    for layer in controller.layers:
        projection = layer.condition_encoder.visual_projection
        assert projection is not None
        assert projection[1].weight.grad is not None


def test_route_separates_detached_router_and_differentiable_decoder_summaries() -> None:
    controller = QwenSemanticMoEController.install(TinyQwen(), make_config())
    router_summary = torch.randn(2, 6, requires_grad=True)
    decoder_summary = torch.randn(2, 6, requires_grad=True)
    expert_features = torch.randn(2, 10, requires_grad=True)

    with controller.route(
        make_context(batch_size=2),
        router_summary,
        decoder_visual_summary=decoder_summary,
        decoder_expert_features=expert_features,
    ):
        context = controller.layers[0].context
        assert context is not None
        assert context.visual_summary is not None
        assert not context.visual_summary.requires_grad
        assert context.decoder_visual_summary is decoder_summary
        assert context.decoder_expert_features is expert_features


def test_layer_scoped_forced_pair_restores_selected_layers() -> None:
    controller = QwenSemanticMoEController.install(TinyQwen(), make_config())

    with controller.force_specialist_pair_in_layers({0}, 0, 2):
        assert controller.layers[0].router.forced_specialists == (0, 2)
        assert controller.layers[1].router.forced_specialists is None

    assert all(layer.router.forced_specialists is None for layer in controller.layers)


def test_router_calibration_loss_backpropagates_without_language_forward() -> None:
    model = TinyQwen()
    controller = QwenSemanticMoEController.install(model, make_config(modality_mi_weight=0.04))
    batch = make_context(batch_size=2)
    batch.modality_ids[0] = 0
    batch.modality_ids[1] = 1

    loss, diagnostics = controller.router_calibration_loss(batch)
    loss.backward()

    assert loss.requires_grad
    assert diagnostics["modality_expert_mi"] >= 0.0
    assert all(
        layer.router.projection.weight.grad is not None for layer in controller.layers
    )


def test_router_utility_distillation_follows_per_sample_expert_targets() -> None:
    controller = QwenSemanticMoEController.install(
        TinyQwen(), make_config(use_token_condition=False)
    )
    context = make_context(batch_size=2)
    targets = torch.tensor([[0.8, 0.1, 0.05, 0.05], [0.1, 0.8, 0.05, 0.05]])

    loss = controller.router_utility_distillation_loss(context, targets)
    loss.backward()

    assert torch.isfinite(loss)
    assert all(
        layer.router.projection.weight.grad is not None for layer in controller.layers
    )


def test_router_utility_distillation_accepts_distinct_layer_targets() -> None:
    controller = QwenSemanticMoEController.install(
        TinyQwen(), make_config(use_token_condition=False)
    )
    context = make_context(batch_size=2)
    targets = torch.full((len(controller.layers), 2, 4), 0.05)
    targets[0, :, 0] = 0.85
    targets[1, :, 1] = 0.85

    loss = controller.router_utility_distillation_loss(context, targets)

    assert torch.isfinite(loss)


def test_layer_scoped_route_zero_restores_only_selected_layers() -> None:
    controller = QwenSemanticMoEController.install(TinyQwen(), make_config())

    with controller.zero_specialist_routes_in_layers({0}, {2}):
        assert controller.layers[0].router.zeroed_specialists == {2}
        assert controller.layers[1].router.zeroed_specialists == set()

    assert all(not layer.router.zeroed_specialists for layer in controller.layers)


def test_route_preserving_zero_keeps_indices_and_removes_only_selected_weight() -> None:
    moe = SemanticSparseMoE(TinyFFN(8), make_config(router_noise=0.0))
    moe.eval()
    context = make_context(batch_size=1)
    condition = moe.condition_encoder(context)
    hidden = torch.randn(1, 4, 8)
    baseline_indices, baseline_weights, _ = moe.router(
        hidden, condition, context.modality_ids, context.visual_mask
    )
    selected = int(baseline_indices[0, 0, 0])

    moe.router.zero_specialist_routes({selected})
    zeroed_indices, zeroed_weights, _ = moe.router(
        hidden, condition, context.modality_ids, context.visual_mask
    )

    torch.testing.assert_close(zeroed_indices, baseline_indices)
    selected_routes = zeroed_indices == selected
    assert torch.equal(
        zeroed_weights[selected_routes],
        torch.zeros_like(zeroed_weights[selected_routes]),
    )
    torch.testing.assert_close(
        zeroed_weights[~selected_routes], baseline_weights[~selected_routes]
    )


def test_specialist_reset_makes_all_adapter_residuals_identical_and_zero() -> None:
    model = TinyQwen()
    controller = QwenSemanticMoEController.install(model, make_config())
    for layer in controller.layers:
        for index, expert in enumerate(layer.specialists):
            expert.adapter[0].weight.data.add_(float(index))
            expert.adapter[2].weight.data.fill_(float(index + 1))

    controller.reset_specialist_adapters()

    for layer in controller.layers:
        reference = layer.specialists[0].adapter[0].weight
        for expert in layer.specialists:
            torch.testing.assert_close(expert.adapter[0].weight, reference)
            assert torch.equal(
                expert.adapter[2].weight, torch.zeros_like(expert.adapter[2].weight)
            )


def test_missing_semantic_fields_produce_finite_routes() -> None:
    moe = SemanticSparseMoE(TinyFFN(8), make_config())
    context = SemanticRouterContext(
        task_ids=torch.tensor([-1]),
        task_mask=torch.tensor([False]),
        concept_targets=torch.zeros(1, 5),
        concept_mask=torch.zeros(1, 5, dtype=torch.bool),
        modality_ids=torch.tensor([[-1]]),
        visual_mask=torch.tensor([[False]]),
    )
    moe.set_context(context)

    output = moe(torch.randn(1, 2, 8))

    assert torch.isfinite(output).all()


def test_controller_runs_inside_real_qwen_decoder() -> None:
    language_model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    )
    config = make_config(hidden_size=16, specialist_adapter_rank=4)
    controller = QwenSemanticMoEController.install(language_model, config)
    input_ids = torch.randint(0, 32, (2, 5))

    with controller.route(make_context()):
        output = language_model(input_ids=input_ids, labels=input_ids, use_cache=False)
    total_loss = output.loss + controller.auxiliary_loss()
    total_loss.backward()

    assert controller.layer_indices == (2,)
    assert torch.isfinite(total_loss)
    assert controller.diagnostics()["moe_layer_count"] == 1


def test_controller_interventions_restore_experts_and_router() -> None:
    model = TinyQwen()
    controller = QwenSemanticMoEController.install(model, make_config())
    original_first = controller.layers[0].specialists[0]
    original_second = controller.layers[0].specialists[1]

    with controller.drop_specialists({0}):
        assert controller.layers[0].router.disabled_specialists == {0}
    with controller.random_routing():
        assert controller.layers[0].router.force_random
    with controller.swap_specialists(0, 1):
        assert controller.layers[0].specialists[0] is original_second

    assert controller.layers[0].router.disabled_specialists == set()
    assert not controller.layers[0].router.force_random
    assert controller.layers[0].specialists[0] is original_first


def test_router_warmup_freezes_then_unfreezes_projection() -> None:
    controller = QwenSemanticMoEController.install(TinyQwen(), make_config())

    controller.set_training_progress(0.0)
    assert not controller.layers[0].router.projection.weight.requires_grad
    controller.set_training_progress(0.5)
    assert controller.layers[0].router.projection.weight.requires_grad
    controller.set_training_progress(1.0)
    assert controller.layers[0].router.active_noise == 0.0


def test_router_final_phase_freezes_router_and_condition_encoder() -> None:
    controller = QwenSemanticMoEController.install(
        TinyQwen(),
        make_config(router_noise_end_fraction=0.7, router_freeze_fraction=0.75),
    )

    controller.set_training_progress(0.74)
    assert controller.layers[0].router.projection.weight.requires_grad
    assert controller.layers[0].condition_encoder.task_embedding.weight.requires_grad
    controller.set_training_progress(0.75)

    assert not controller.layers[0].router.projection.weight.requires_grad
    assert not controller.layers[0].condition_encoder.task_embedding.weight.requires_grad
    assert controller.layers[0].router.active_noise == 0.0
