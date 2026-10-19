from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/aggregate_track_v_native_reconstruction_development.py"
)
SPEC = importlib.util.spec_from_file_location("aggregate_track_v_native", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_native_metric_text_includes_bootstrap_interval() -> None:
    rendered = MODULE.metric_text({"mean": 0.2, "lower": 0.1, "upper": 0.3})

    assert rendered == "0.2 [0.1, 0.3]"


def test_native_markdown_forbids_cross_model_ranking() -> None:
    report = {
        "dataset": "bigearthnet",
        "modality": "rgb",
        "model_code": "V1",
        "sample_count": 1,
        "metrics": {
            name: {"mean": 0.2, "lower": 0.1, "upper": 0.3}
            for name in ("mse", "psnr", "ssim")
        },
    }

    markdown = MODULE.render_markdown([report])

    assert "不进行跨模型名次判定" in markdown
    assert "Common Decoder" in markdown
