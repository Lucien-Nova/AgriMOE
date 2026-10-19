from types import SimpleNamespace

from agrimoe.trainers import external_upper


def test_llava_upper_training_dispatches_to_shared_loop(monkeypatch):
    """Guard against a silent return before the formal continuation loop."""

    sentinel = {"status": "TRAINING_DISPATCHED"}

    class StubBuilder:
        def __init__(self, components, *, max_length, max_answer_tokens):
            self.components = components
            self.max_length = max_length
            self.max_answer_tokens = max_answer_tokens

    class StubCollator:
        def __init__(self, builder, fitted_answers):
            self.builder = builder
            self.fitted_answers = fitted_answers

    monkeypatch.setattr(
        "agrimoe.trainers.track_b_llava.LlavaTrackBSequenceBuilder", StubBuilder
    )
    monkeypatch.setattr(external_upper, "LlavaTrackBCollator", StubCollator)
    monkeypatch.setattr(
        external_upper,
        "_train_continuation",
        lambda *args, **kwargs: sentinel,
    )

    result = external_upper.train_llava_upper_continuation(
        SimpleNamespace(model=object()),
        {"CDDM": []},
        {"sample": "answer"},
        max_length=1024,
        max_answer_tokens=256,
    )

    assert result is sentinel
