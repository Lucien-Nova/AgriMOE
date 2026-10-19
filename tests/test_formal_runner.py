from __future__ import annotations

from pathlib import Path

from agrimoe.evaluation import formal_runner
from agrimoe.evaluation.formal_runner import FormalRunnerSample, run_calibration


class ReferenceBlindAdapter:
    model_id = "fixture"
    native_multi_image = True

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, sample, prompt) -> str:
        assert not hasattr(sample, "reference")
        assert prompt.answer_mode == sample.answer_mode
        self.calls += 1
        return "healthy"


def test_calibration_is_reference_blind_and_resumable(
    tmp_path: Path, monkeypatch
) -> None:
    image = tmp_path / "leaf.jpg"
    image.write_bytes(b"image")
    samples = [
        FormalRunnerSample(
            sample_id=f"sample-{index}",
            question_id=f"q-{index}",
            dataset="Fixture",
            split="calibration",
            task_category="health",
            question="Is the leaf healthy?",
            reference="healthy",
            image_paths=(image,),
            answer_mode="short",
        )
        for index in range(2)
    ]
    monkeypatch.setattr(
        formal_runner,
        "score_formal_runner_rows",
        lambda rows, **kwargs: {"sample_count": len(rows)},
    )
    adapter = ReferenceBlindAdapter()

    report = run_calibration(
        adapter,
        samples,
        output_dir=tmp_path / "output",
        bertscore_model=tmp_path,
        nltk_data_root=tmp_path,
        metric_device="cpu",
    )
    assert adapter.calls == 2
    assert report["sealed_test_forward_count"] == 0

    resumed = ReferenceBlindAdapter()
    run_calibration(
        resumed,
        samples,
        output_dir=tmp_path / "output",
        bertscore_model=tmp_path,
        nltk_data_root=tmp_path,
        metric_device="cpu",
    )
    assert resumed.calls == 0
