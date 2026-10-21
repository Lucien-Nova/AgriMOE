"""Train-only supervision; no changes to generation inputs, logits, or processors."""
from __future__ import annotations

import math
from pathlib import Path

from scripts.agrimoe_prefix_probe_protocol_v1 import require


def build_spec(metadata, tokenizer):
    require(len(metadata) == 64, "Train target row count")
    require(len({r["sample_id"] for r in metadata}) == 64, "Duplicate Train identity")
    sources = sorted({r["source"] for r in metadata})
    require(sources == ["cddm", "plantexpertvqa"], "Train sources")
    classes, token_ids = {}, {}
    for source in sources:
        rows = [r for r in metadata if r["source"] == source]
        names = sorted({r["entity"] for r in rows})
        require(
            len(names) == 8
            and all(sum(r["entity"] == n for r in rows) == 4 for n in names),
            "Eight classes, four Train rows per class required",
        )
        classes[source] = names
        token_ids[source] = [
            tokenizer.encode(n, add_special_tokens=False) for n in names
        ]
        require(
            all(
                ids and all(type(i) is int and i >= 0 for i in ids)
                for ids in token_ids[source]
            ),
            "Empty/invalid semantic token IDs",
        )
    return {"classes": classes, "token_ids": token_ids}


def build_tables(spec, embedding_rows):
    import torch
    from torch.nn import functional as F

    tables = {}
    for source, groups in spec["token_ids"].items():
        values = torch.stack([embedding_rows(ids).float().mean(0) for ids in groups])
        require(
            values.ndim == 2
            and values.shape[0] == 8
            and bool(torch.isfinite(values).all())
            and bool((values.norm(dim=-1) > 1e-6).all()),
            "Invalid semantic embeddings",
        )
        tables[source] = F.normalize(values, dim=-1, eps=1e-6).detach().cpu()
    return tables


def alignment_loss(visual, mask, prototypes, target):
    import torch
    from torch.nn import functional as F

    require(
        visual.ndim == 3 and mask.shape == visual.shape[:2] and visual.shape[0] == 1,
        "Alignment visual/mask shape",
    )
    require(
        mask.dtype == torch.bool and bool(mask.any(-1).all()),
        "Empty/invalid prefix mask",
    )
    require(
        prototypes.shape == (8, visual.shape[-1]) and not prototypes.requires_grad,
        "Frozen semantic table shape",
    )
    require(type(target) is int and 0 <= target < 8, "Semantic target index")
    pooled = (visual.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    similarities = F.normalize(pooled, dim=-1, eps=1e-6) @ prototypes.float().T / 0.1
    return F.cross_entropy(similarities, torch.tensor([target], device=visual.device))


def audit_components(components, reports, weight):
    require(len(components) == 512 and len(reports) == 128, "Component counts")
    losses = [loss for report in reports for loss in report["micro_losses"]]
    for row, recorded in zip(components, losses):
        require(
            set(row) == {"ce", "auxiliary", "weight", "total"}
            and row["weight"] == weight
            and all(
                isinstance(v, (int, float)) and math.isfinite(v) and v >= 0
                for v in row.values()
            ),
            "Loss component values",
        )
        # Runtime sum is float32; JSON components are separately rounded float32.
        require(
            math.isclose(
                row["total"],
                row["ce"] + weight * row["auxiliary"],
                rel_tol=2e-6,
                abs_tol=2e-6,
            )
            and row["total"] == recorded,
            "Loss component reconstruction",
        )


def audit_targets(config, pack, out):
    """Recreate tokenizer IDs and exact prototype rows from pinned CPU safetensors."""
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from scripts import agrimoe_bounded_checkpoint_v2 as shared

    source = shared.read(shared.legacy.checked(config["bindings"]["source_config"]))
    qwen = source["qwen"]
    root = Path(qwen["path"])
    for name, sha in qwen["files"].items():
        shared.legacy.checked({"path": str(root / name), "sha256": sha})
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    spec = build_spec(pack["metadata"]["train"], tokenizer)
    index = shared.read(root / "model.safetensors.index.json")
    shard = index["weight_map"]["model.embed_tokens.weight"]
    require(shard in qwen["files"], "Unpinned embedding shard")
    saved = torch.load(
        out / "private_semantic_targets.pt", map_location="cpu", weights_only=False
    )
    require(saved["spec"] == spec, "Train-only semantic specification differs")
    with safe_open(str(root / shard), framework="pt", device="cpu") as handle:
        rows = handle.get_slice("model.embed_tokens.weight")
        expected = build_tables(spec, lambda ids: torch.stack([rows[i] for i in ids]))
    require(
        set(saved["tables"]) == set(expected)
        and all(torch.equal(saved["tables"][s], expected[s]) for s in expected),
        "Semantic targets differ from frozen original embeddings",
    )
