from __future__ import annotations

from pathlib import Path

from agrimoe.data.formal import FormalEvaluationSample
from scripts import evaluate_uft_r2s_w34_w28_retained as runner


def sample(
    sample_id: str,
    *,
    dataset: str = "AgroMind",
    mode: str = "short",
    options: tuple[str, ...] = (),
    letters: tuple[str, ...] = (),
) -> FormalEvaluationSample:
    return FormalEvaluationSample(
        sample_id=sample_id,
        question_id=sample_id,
        dataset=dataset,
        split="SC",
        task_category="SC",
        question="What is shown?",
        answer="answer",
        image_paths=(Path("/tmp/fixture.png"),),
        answer_mode=mode,
        options=options,
        valid_letters=letters,
    )


def test_decoder_dispatch_and_budget_segments() -> None:
    sources = [
        sample("choice", mode="choice", options=("yes", "no"), letters=("A", "B")),
        sample("multi", mode="multi_choice", options=("yes", "no"), letters=("A", "B")),
        sample("bbox", mode="bbox"),
        sample("short", mode="short"),
    ]
    assert runner.decoder_plan(sources[0], {}) == ("constrained_first_token", None)
    assert runner.decoder_plan(sources[1], {}) == ("greedy_generation", None)
    segments = runner.decoder_segments(sources, {})
    assert sum(len(positions) for _, positions in segments) == len(sources)
    assert {key[2] for key, _ in segments} == {None, 16, 32}


def test_progress_identity_is_order_and_marker_bound() -> None:
    identity = runner.progress_identity(
        protocol_sha256="p",
        dataset_key="agromind_sc",
        manifest_sha256="m",
        checkpoint_sha256="c",
        w28_result_sha256="w",
        sample_ids=["a", "b"],
        decoder_rows=["a\tchoice", "b\tgreedy_generation"],
        batch_size=4,
        marker_sha256="marker",
    )
    assert identity["sample_count"] == 2
    state = runner.empty_progress(identity)
    runner.validate_progress(state, identity)
    state["rows"]["0"] = {"sample_id": "a"}
    state["next_sequence_index"] = 1
    runner.validate_progress(state, identity)
    state["identity"] = {**identity, "batch_size": 1}
    try:
        runner.validate_progress(state, identity)
    except ValueError as error:
        assert "identity" in str(error)
    else:
        raise AssertionError("changed progress identity was accepted")


def test_protocol_does_not_authorize_consumed_sets() -> None:
    protocol = Path("../实验方案/AgriMoE_UFT-R2-S_W34_W28未消费Retained正式评测预注册协议_v5.json")
    if not protocol.is_file():
        protocol = Path("../../实验方案/AgriMoE_UFT-R2-S_W34_W28未消费Retained正式评测预注册协议_v5.json")
    assert protocol.is_file()
    import json

    payload = json.loads(protocol.read_text())
    assert set(payload["manifests"]) == {
        "agmmu_decodable_eval",
        "agromind_ar",
        "agromind_bd",
        "agromind_ctr",
        "agromind_sc_visual",
        "agromind_sl",
        "agromind_sr",
    }
    assert not set(payload["manifests"]) & set(payload["prohibited"]["already_consumed_dataset_keys"])
