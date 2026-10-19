"""Serializable summaries and dependency-free SVG rendering for Query attention."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import torch


def summarize_attention_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Convert one trainer attention snapshot into compact JSON-compatible statistics."""

    attention = snapshot["cross_attention"].float()
    modality_attention = snapshot["modality_attention"].float()
    if attention.ndim != 4:
        raise ValueError("cross_attention must have shape [B, heads, queries, tokens]")
    if modality_attention.shape != (attention.shape[0], 3):
        raise ValueError("modality_attention must have shape [B, 3]")
    return {
        "sample_ids": list(snapshot["sample_ids"]),
        "attention_shape": list(attention.shape),
        "mean_attention_by_query": attention.mean(dim=(0, 1, 3)).tolist(),
        "mean_modality_attention": modality_attention.mean(dim=0).tolist(),
        "query_type_mask": snapshot["query_type_mask"].tolist(),
    }


def render_attention_svg(
    attention: torch.Tensor,
    sample_id: str,
    output_path: str | Path,
) -> None:
    """Render a query-by-token heatmap as plain SVG without plotting dependencies."""

    if attention.ndim != 3:
        raise ValueError("attention must have shape [heads, queries, tokens]")
    heatmap = attention.float().mean(dim=0)
    maximum = heatmap.max().clamp_min(1e-12)
    normalized = heatmap / maximum
    cell = 10
    label_height = 30
    width = heatmap.shape[1] * cell
    height = heatmap.shape[0] * cell + label_height
    rectangles = []
    for query_index in range(heatmap.shape[0]):
        for token_index in range(heatmap.shape[1]):
            intensity = int(normalized[query_index, token_index].item() * 255)
            color = f"rgb({255 - intensity},{255 - intensity},255)"
            rectangles.append(
                f'<rect x="{token_index * cell}" y="{query_index * cell + label_height}" '
                f'width="{cell}" height="{cell}" fill="{color}" />'
            )
    title = html.escape(sample_id)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
        f'<text x="2" y="20" font-size="14">{title}</text>'
        + "".join(rectangles)
        + "</svg>\n"
    )
    Path(output_path).write_text(svg)


def export_attention_snapshot(
    snapshot_path: str | Path,
    output_dir: str | Path,
    sample_index: int = 0,
) -> dict[str, Any]:
    snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    summary = summarize_attention_snapshot(snapshot)
    if not 0 <= sample_index < len(summary["sample_ids"]):
        raise IndexError("sample_index is outside the attention snapshot")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "attention_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    render_attention_svg(
        snapshot["cross_attention"][sample_index],
        summary["sample_ids"][sample_index],
        output_dir / "attention_heatmap.svg",
    )
    return summary
