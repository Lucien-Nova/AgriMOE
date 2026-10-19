#!/usr/bin/env python3
"""Evaluate one frozen UFT Seed on the sealed paired RGB/MSI holdout."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from agrimoe.data import (AgriculturalSemantics, ConceptVocabulary,
                          OnlineVisionLanguageCollator, OnlineVisionLanguageSample,
                          SENTINEL2_WAVELENGTHS_NM, UnifiedAgriSample)
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation import expert_load_statistics
from agrimoe.models.language.online_bridge import OnlineVisionLanguageBridge
from agrimoe.models.language.revision3_transfer import (
    build_frozen_revision3_rgb_adapter, load_revision3_checkpoint_state)
from agrimoe.trainers.vision_language_trainer import answer_token_f1
from scripts.train_stage2_vlm_acceptance import build_visual_tokenizer, encode_qwen_questions
from scripts.train_uft_cached_seed import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--generation-samples", type=int, default=64)
    return parser.parse_args()


def build_views(manifest: dict[str, Any], embedding: torch.Tensor) -> dict[str, list[OnlineVisionLanguageSample]]:
    root = Path(manifest["extracted_root"])
    band_order = tuple(SENTINEL2_WAVELENGTHS_NM)
    wavelengths = torch.tensor([SENTINEL2_WAVELENGTHS_NM[band] for band in band_order])
    views = {"rgb": [], "msi": []}
    for record in manifest["records"]:
        paths = {item["band"]: root / item["relative_path"] for item in record["bands"]}
        aligned = []
        for band in band_order:
            with rasterio.open(paths[band]) as source:
                tensor = torch.from_numpy(source.read(1).copy()).float()[None, None]
            if tensor.shape[-2:] != (120, 120):
                tensor = F.interpolate(tensor, size=(120, 120), mode="bilinear", align_corners=False)
            aligned.append(tensor[0, 0])
        msi = (torch.stack(aligned) / 10000.0).clamp_(0, 1)
        indices = {band: index for index, band in enumerate(band_order)}
        rgb = msi[[indices["B04"], indices["B03"], indices["B02"]]]
        answer = ", ".join(record["labels"])
        question = "Which land-cover classes are present in this multispectral patch?"
        semantics = AgriculturalSemantics(6, "multispectral land-cover description")
        pair_id = record["pair_id"]
        for domain, image in (
            ("rgb", UnifiedAgriSample(record["patch_id"], rgb=rgb, sensor_id="Sentinel-2-derived-RGB", pair_id=pair_id)),
            ("msi", UnifiedAgriSample(record["patch_id"], msi=msi, wavelengths={"msi": wavelengths}, sensor_id="Sentinel-2-MSI-L2A", pair_id=pair_id)),
        ):
            views[domain].append(OnlineVisionLanguageSample(
                image, semantics, embedding.clone(), question, answer,
                f"uft-holdout:{domain}:{record['patch_id']}", pair_id,
                "UFT-Spectral-Independent-Holdout", 6,
            ))
    return views


def load_model(args: argparse.Namespace, device: torch.device) -> tuple[OnlineVisionLanguageBridge, dict[str, Any]]:
    bridge, _, initialization = build_model(args, device)
    run = json.loads((args.r6_run_dir / "run_config.json").read_text())
    stage2_info = run["run"]["parent_load"]["stage2"]
    stage2_state = load_revision3_checkpoint_state(Path(stage2_info["path"]), expected_sha256=stage2_info["sha256"])
    visual = build_visual_tokenizer(SimpleNamespace(
        stage1_checkpoint=args.stage1_checkpoint,
        dofa_checkpoint=args.dofa_checkpoint,
        dofa_source_root=args.dofa_source_root,
    ), device)
    model = OnlineVisionLanguageBridge(
        visual, bridge, unfrozen_visual_blocks=4,
        rgb_adapter=build_frozen_revision3_rgb_adapter(stage2_state, bottleneck_dim=128).to(device),
    ).to(device)
    payload = torch.load(args.u2_checkpoint, map_location="cpu", weights_only=False)
    state = payload["trainable_model"]
    target = model.state_dict()
    absent = sorted(set(state).difference(target))
    mismatched = sorted(name for name, value in state.items() if name in target and value.shape != target[name].shape)
    if absent or mismatched:
        raise ValueError(f"U2 checkpoint mismatch: absent={absent[:4]} shape={mismatched[:4]}")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected U2 tensors: {incompatible.unexpected_keys[:4]}")
    model.requires_grad_(False).eval()
    return model, {
        "initialization": initialization,
        "u2_checkpoint": str(args.u2_checkpoint.resolve()),
        "u2_checkpoint_sha256": sha256_file(args.u2_checkpoint),
        "loaded_tensor_count": len(state),
    }


@torch.no_grad()
def evaluate(
    model: OnlineVisionLanguageBridge,
    samples: list[OnlineVisionLanguageSample],
    collator: OnlineVisionLanguageCollator,
    device: torch.device,
    batch_size: int,
    generation_samples: int,
    intervention: Callable[[], Any],
    seed: int,
) -> dict[str, Any]:
    loader = DataLoader(samples, batch_size=batch_size, shuffle=False, collate_fn=collator)
    losses, loads, predictions, references = [], [], [], []
    torch.manual_seed(seed)
    with intervention():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch)
            losses.append(float(output["loss"].detach().float().cpu()))
            layer_load = torch.tensor([
                layer.get("per_sample_weighted_load", layer["per_sample_load"])
                for layer in output["moe_diagnostics"]["layers"]
            ]).mean(dim=0)
            loads.append(layer_load)
            remaining = generation_samples - len(predictions)
            if remaining > 0:
                generated = model.generate(batch, max_new_tokens=40)
                take = min(remaining, len(generated))
                predictions.extend(generated[:take]); references.extend(batch.answers[:take])
    load = torch.cat(loads).mean(dim=0)
    return {
        "loss": float(np.mean(losses)),
        "token_f1": float(np.mean([answer_token_f1(p, r) for p, r in zip(predictions, references)])) if predictions else None,
        "exact_match": float(np.mean([p.strip().lower() == r.strip().lower() for p, r in zip(predictions, references)])) if predictions else None,
        "generation_samples": len(predictions),
        "routing": expert_load_statistics(load),
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite holdout result: {args.output}")
    if sha256_file(args.manifest) != args.manifest_sha256 or sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("sealed manifest or evaluation protocol SHA mismatch")
    protocol = json.loads(args.protocol.read_text())
    expected = protocol["checkpoints"][str(args.seed)]
    if expected != sha256_file(args.u2_checkpoint):
        raise ValueError("U2 checkpoint is not authorized by the final evaluation protocol")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda")
    question = "Which land-cover classes are present in this multispectral patch?"
    embedding = encode_qwen_questions([question], args.qwen_model, device)[0]
    gc.collect(); torch.cuda.empty_cache()
    manifest = json.loads(args.manifest.read_text())
    views = build_views(manifest, embedding)
    model, load_audit = load_model(args, device)
    collator = OnlineVisionLanguageCollator(ConceptVocabulary.load(args.concept_vocabulary))
    controller = model.bridge.moe_controller
    conditions = {
        "baseline": contextlib.nullcontext,
        "zero_e3": lambda: controller.zero_specialist_routes({3}),
        "random_routing": controller.random_routing,
        "swap_e3_e0": lambda: controller.swap_specialists(3, 0),
        "swap_e3_e1": lambda: controller.swap_specialists(3, 1),
        "swap_e3_e2": lambda: controller.swap_specialists(3, 2),
    }
    results = {}
    for condition, factory in conditions.items():
        results[condition] = {
            domain: evaluate(model, samples, collator, device, args.batch_size,
                             args.generation_samples if condition == "baseline" else 0,
                             factory, args.seed)
            for domain, samples in views.items()
        }
    baseline, zero = results["baseline"], results["zero_e3"]
    zero_rgb_delta = zero["rgb"]["loss"] - baseline["rgb"]["loss"]
    zero_msi_delta = zero["msi"]["loss"] - baseline["msi"]["loss"]
    rgb_load = np.asarray(baseline["rgb"]["routing"]["expert_load"])
    msi_load = np.asarray(baseline["msi"]["routing"]["expert_load"])
    report = {
        "format_version": 1,
        "scope": "one-time UFT spectral independent holdout",
        "seed": args.seed,
        "record_count": manifest["record_count"],
        "manifest_sha256": args.manifest_sha256,
        "model_load": load_audit,
        "results": results,
        "causal": {
            "zero_e3_rgb_loss_delta": zero_rgb_delta,
            "zero_e3_msi_loss_delta": zero_msi_delta,
            "zero_e3_specificity": zero_msi_delta - zero_rgb_delta,
            "e3_routing_shift_msi_minus_rgb": float(msi_load[3] - rgb_load[3]),
        },
        "checks": {
            "zero_e3_increases_msi_loss": zero_msi_delta > 0,
            "zero_e3_is_spectral_specific": zero_msi_delta > zero_rgb_delta,
            "e3_has_positive_msi_routing_shift": bool(msi_load[3] > rgb_load[3]),
            "random_routing_increases_msi_loss": results["random_routing"]["msi"]["loss"] > baseline["msi"]["loss"],
        },
        "test_forward_count": 256 * 2 * len(conditions),
    }
    atomic_write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
