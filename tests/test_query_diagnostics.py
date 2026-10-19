from pathlib import Path

import torch

from agrimoe.evaluation import export_attention_snapshot


def test_attention_snapshot_exports_json_and_svg(tmp_path: Path) -> None:
    snapshot = {
        "cross_attention": torch.rand(2, 4, 6, 8),
        "modality_attention": torch.rand(2, 3),
        "query_type_mask": torch.zeros(2, 6, dtype=torch.long),
        "sample_ids": ("sample-a", "sample-b"),
    }
    source = tmp_path / "snapshot.pt"
    output = tmp_path / "rendered"
    torch.save(snapshot, source)
    summary = export_attention_snapshot(source, output, sample_index=1)

    assert summary["attention_shape"] == [2, 4, 6, 8]
    assert (output / "attention_summary.json").is_file()
    assert "sample-b" in (output / "attention_heatmap.svg").read_text()
