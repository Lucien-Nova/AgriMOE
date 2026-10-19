import importlib.util
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

_spec = importlib.util.spec_from_file_location(
    "agrimoe_visual_path_probes_v1",
    Path(__file__).resolve().parents[1] / "scripts" / "agrimoe_visual_path_probes_v1.py",
)
_probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_probe)
LOGPROBS_KIND = _probe.LOGPROBS_KIND
STAGES = _probe.STAGES
js_divergence = _probe.js_divergence
probe_prefix = _probe.probe_prefix
tensor_distance = _probe.tensor_distance


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return [3, 4] if messages[-1]["content"] == "short" else [3, 5, 6, 4]


class Projector(nn.Module):
    def forward(self, tokens, mask):
        return tokens * 2


class Stage2(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_model = nn.Module()
        self.query_model.visual_projector = Projector()
        self.calls = 0
        self.fail = False

    def forward(self, batch):
        self.calls += 1
        projected = self.query_model.visual_projector(batch.visual_tokens, batch.visual_mask)
        if self.fail:
            raise RuntimeError("stage2 failure")
        queries = projected[:, :2]
        return {"predictions": {
            "query_tokens": queries,
            "projected_queries": queries + 1,
            "query_mask": batch.visual_mask[:, :2],
            "pooled_query": queries.mean(dim=1),
        }}


class Language(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=2)
        self.embedding = nn.Embedding(8, 2)
        with torch.no_grad():
            self.embedding.weight.fill_(1.)
            self.embedding.weight[4] = torch.tensor([3., 1.])
        self.calls = 0
        self.fail = False
        self.controller = None
        self.last_inputs = None

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, *, inputs_embeds, attention_mask, use_cache):
        assert use_cache is False
        if self.controller is not None:
            assert self.controller.active
        self.calls += 1
        self.last_inputs = (inputs_embeds, attention_mask)
        if self.fail:
            raise RuntimeError("decoder failure")
        logits = inputs_embeds.new_zeros((*inputs_embeds.shape[:2], 8))
        # Position-dependent scores expose sum(mask)-1 errors for left padding.
        logits[..., 1] = torch.arange(inputs_embeds.shape[1])
        logits[..., 2] = inputs_embeds[..., 0]
        return SimpleNamespace(logits=logits)


class Controller:
    def __init__(self):
        self.calls = []
        self.active = False

    @contextmanager
    def route(self, stage2, pooled_query, **kwargs):
        self.calls.append((stage2, pooled_query, kwargs))
        self.active = True
        try:
            yield
        finally:
            self.active = False



class TinyBridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage2_model = Stage2()
        self.language_model = Language()
        self.tokenizer = Tokenizer()
        self.moe_controller = None
        self.visual_to_language = nn.Linear(2, 2)
        with torch.no_grad():
            self.visual_to_language.weight.copy_(torch.eye(2))
            self.visual_to_language.bias.zero_()

    def _prepare_visual_prefix(self, predictions):
        return self.visual_to_language(predictions["projected_queries"]), predictions["query_mask"]

    def _language_inputs(self, visual_queries, query_mask, questions, answers):
        assert answers is None
        sequences = []
        for i, question in enumerate(questions):
            ids = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=True, add_generation_prompt=True,
            )
            text = self.language_model.embedding(torch.tensor(ids))
            sequences.append(torch.cat((visual_queries[i][query_mask[i]], text)))
        length = max(len(sequence) for sequence in sequences)
        inputs = visual_queries.new_zeros(len(questions), length, 2)
        mask = torch.zeros(len(questions), length, dtype=torch.long)
        for i, sequence in enumerate(sequences):
            inputs[i, :len(sequence)] = sequence
            mask[i, :len(sequence)] = 1
        return inputs, mask, None


def make_model(padding="right", controller=False):
    model = TinyBridge()
    model.eval().requires_grad_(False)
    original = model._language_inputs

    def pack(visual_queries, query_mask, questions, answers):
        assert answers is None
        inputs, mask, labels = original(visual_queries, query_mask, questions, answers)
        if padding == "left":
            shifted = torch.zeros_like(inputs)
            shifted_mask = torch.zeros_like(mask)
            for i in range(len(questions)):
                length = int(mask[i].sum())
                shifted[i, -length:] = inputs[i, :length]
                shifted_mask[i, -length:] = 1
            inputs, mask = shifted, shifted_mask
        return inputs, mask, labels

    model._language_inputs = pack
    if controller:
        model.moe_controller = Controller()
        model.language_model.controller = model.moe_controller
        model._decoder_visual_summary = lambda batch, predictions: predictions["pooled_query"] + 7
        model._decoder_expert_features = lambda batch, predictions: predictions["query_tokens"] + 9
    return model


def make_batch():
    return SimpleNamespace(
        questions=("short", "long"),
        stage2=SimpleNamespace(
            visual_tokens=torch.tensor([
                [[1., 2.], [99., 99.], [3., 4.]],
                [[5., 6.], [7., 8.], [99., 99.]],
            ]),
            visual_mask=torch.tensor([[True, False, True], [True, True, False]]),
        ),
    )


@pytest.mark.parametrize("padding", ["left", "right"])
@pytest.mark.parametrize("controller", [False, True])
def test_tiny_bridge_pack_route_and_last_valid_index(padding, controller):
    model, batch = make_model(padding, controller), make_batch()
    with torch.no_grad():
        result = probe_prefix(model, batch)
    assert model.stage2_model.calls == model.language_model.calls == 1
    assert not model.stage2_model.query_model.visual_projector._forward_hooks
    assert result["logprobs_kind"] == LOGPROBS_KIND
    assert result["logprobs"].shape == (2, 8)
    assert result["logprobs"].device.type == "cpu"
    assert result["logprobs"].dtype == torch.float32
    inputs, mask = model.language_model.last_inputs
    for i in range(2):
        last = int(mask[i].nonzero()[-1])
        expected = torch.zeros(8)
        expected[1] = last
        expected[2] = inputs[i, last, 0]
        torch.testing.assert_close(result["logprobs"][i], expected.log_softmax(-1))
        nquery = i + 1
        packed = inputs[i][mask[i].bool()]
        stats = result["prefix_stats"][i]
        assert stats["query_count"] == nquery
        assert stats["text_token_count"] == (2 if i == 0 else 4)
        assert stats["visual_rms"] == pytest.approx(
            float(packed[:nquery].double().square().mean().sqrt())
        )
        assert stats["text_embedding_rms"] == pytest.approx(
            float(packed[nquery:].double().square().mean().sqrt())
        )
        assert stats["ratio"] == pytest.approx(stats["visual_rms"] / stats["text_embedding_rms"])
        assert set(result["means"][i]) == set(result["rms"][i]) == set(STAGES)
        assert set(result["features"][i]) == set(STAGES[2:])
        for tensor in (*result["features"][i].values(), *result["means"][i].values()):
            assert tensor.device.type == "cpu" and tensor.dtype == torch.float32
            assert tensor.ndim == 1 and not tensor.requires_grad
    torch.testing.assert_close(result["means"][0]["input_visual"], torch.tensor([2., 3.]))
    torch.testing.assert_close(result["means"][0]["projector"], torch.tensor([4., 6.]))
    torch.testing.assert_close(result["features"][0]["query_tokens"], torch.tensor([2., 4.]))
    assert result["features"][1]["query_tokens"].numel() == 4
    if controller:
        assert len(model.moe_controller.calls) == 1
        stage2, pooled, kwargs = model.moe_controller.calls[0]
        assert stage2 is batch.stage2
        torch.testing.assert_close(kwargs["decoder_visual_summary"], pooled + 7)
        assert kwargs["decoder_expert_features"].shape == (2, 2, 2)
        assert not model.moe_controller.active


@pytest.mark.parametrize("failure", ["stage2", "decoder", "pack", "empty_mask"])
def test_hook_removed_on_failure(failure):
    model, batch = make_model(controller=True), make_batch()
    if failure == "stage2":
        model.stage2_model.fail = True
    elif failure == "decoder":
        model.language_model.fail = True
    elif failure == "pack":
        def fail(*args, **kwargs):
            raise RuntimeError("pack failure")
        model._language_inputs = fail
    else:
        original = model._language_inputs

        def empty(*args, **kwargs):
            inputs, mask, labels = original(*args, **kwargs)
            mask[0].zero_()
            return inputs, mask, labels
        model._language_inputs = empty
    with torch.no_grad(), pytest.raises((RuntimeError, ValueError)):
        probe_prefix(model, batch)
    assert not model.stage2_model.query_model.visual_projector._forward_hooks
    assert not model.moe_controller.active
    if failure == "empty_mask":
        assert model.language_model.calls == 0


def test_empty_visual_slots_and_invalid_padding_values_are_excluded():
    model, batch = make_model("left"), make_batch()
    batch.stage2.visual_mask[0].zero_()
    batch.stage2.visual_tokens[0].fill_(float("nan"))
    batch.stage2.visual_tokens[1, 2].fill_(float("nan"))
    with torch.no_grad():
        result = probe_prefix(model, batch)
    assert result["prefix_stats"][0]["query_count"] == 0
    assert result["prefix_stats"][0]["visual_rms"] == 0
    assert result["features"][0]["query_tokens"].numel() == 0
    assert result["means"][0]["projector"].eq(0).all()
    assert result["rms"][0]["projector"] == 0


def test_valid_nonfinite_features_rejected_and_hook_removed():
    model, batch = make_model(), make_batch()
    batch.stage2.visual_tokens[0, 0, 0] = float("nan")
    with torch.no_grad(), pytest.raises(ValueError, match="finite"):
        probe_prefix(model, batch)
    assert not model.stage2_model.query_model.visual_projector._forward_hooks


def test_distance_and_js_finite_and_identical():
    values = torch.tensor([1., 2., 3.])
    assert tensor_distance(values, values)["rel_l2"] == 0.
    assert tensor_distance(values, values)["cosine"] == pytest.approx(1.)
    zeros = torch.zeros(3)
    assert tensor_distance(zeros, zeros) == {"rel_l2": 0., "cosine": 1.}
    assert all(torch.isfinite(torch.tensor(v)) for v in tensor_distance(zeros, values).values())
    logp, logq = torch.tensor([0., -10000.]), torch.tensor([-10000., 0.])
    assert js_divergence(logp, logp) == 0.
    assert js_divergence(logp, logq) == pytest.approx(float(torch.log(torch.tensor(2.))))
    assert js_divergence(logp, logq) == js_divergence(logq, logp)
    assert js_divergence(logp + 1000., logp) == 0.
    batched = torch.stack([logp, logq])
    assert js_divergence(batched, batched.flip(0)) == pytest.approx(js_divergence(logp, logq))


@pytest.mark.parametrize("function", [tensor_distance, js_divergence])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_metrics_reject_nonfinite(function, bad):
    with pytest.raises(ValueError, match="finite"):
        function(torch.tensor([bad, 0.]), torch.zeros(2))
    with pytest.raises(ValueError, match="finite"):
        function(torch.zeros(2), torch.tensor([0., bad]))


@pytest.mark.parametrize("function", [tensor_distance, js_divergence])
def test_metrics_reject_shape_mismatch_and_empty(function):
    with pytest.raises(ValueError, match="shapes"):
        function(torch.ones(2), torch.ones(1, 2))
    with pytest.raises(ValueError, match="nonempty"):
        function(torch.empty(0), torch.empty(0))


def test_noncontiguous_mask_uses_actual_last_valid_position():
    model, batch = make_model(), make_batch()
    original = model._language_inputs

    def with_gap(*args, **kwargs):
        inputs, mask, labels = original(*args, **kwargs)
        mask[1, 2] = 0
        return inputs, mask, labels

    model._language_inputs = with_gap
    with torch.no_grad():
        result = probe_prefix(model, batch)
    inputs, mask = model.language_model.last_inputs
    last = int(mask[1].nonzero()[-1])
    assert last != int(mask[1].sum()) - 1
    expected = torch.zeros(8)
    expected[1] = last
    expected[2] = inputs[1, last, 0]
    torch.testing.assert_close(result["logprobs"][1], expected.log_softmax(-1))


@pytest.mark.parametrize("bad", [0.5, float("nan"), float("inf")])
def test_invalid_attention_mask_is_rejected_before_decoder(bad):
    model, batch = make_model(), make_batch()
    original = model._language_inputs

    def invalid(*args, **kwargs):
        inputs, mask, labels = original(*args, **kwargs)
        mask = mask.float()
        mask[0, 0] = bad
        return inputs, mask, labels

    model._language_inputs = invalid
    with torch.no_grad(), pytest.raises(ValueError, match="zero/one"):
        probe_prefix(model, batch)
    assert model.language_model.calls == 0
    assert not model.stage2_model.query_model.visual_projector._forward_hooks
