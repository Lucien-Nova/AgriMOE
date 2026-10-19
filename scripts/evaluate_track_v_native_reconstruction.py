#!/usr/bin/env python3
"""Evaluate released native reconstruction decoders on locked Track V splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader

from agrimoe.data import (
    BigEarthNetMSIPatchDataset,
    ExternalHSISpatialDataset,
    TrackAReconstructionDataset,
    collate_track_a_reconstruction,
    deterministic_reconstruction_mask,
)
from agrimoe.evaluation import (
    LockedOutputDirectory,
    aggregate_sample_metrics,
    file_sha256,
    reconstruction_sample_metrics,
    require_file_sha256,
)
from agrimoe.evaluation.linear_probe import ordered_ids_sha256
from agrimoe.models.backbones.external_track_a import (
    SENTINEL2_12_MEAN_DN,
    SENTINEL2_12_STD_DN,
    _isolated_source_import,
    _legacy_numpy_float,
    _load_source_module,
    _replace_legacy_timm_block,
    _select_wavelength_channels,
    _sentinel_reflectance_to_unit,
    _spectral_resample,
    _strict_load,
)
from agrimoe.models.pretraining import DOFAUnifiedStage1Model

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from scripts.train_track_a_common_decoder import build_datasets  # noqa: E402

SATMAE_SOURCE_INDICES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 11)
SATMAE_WAVELENGTHS_NM = (490.0, 560.0, 665.0, 705.0, 740.0, 783.0, 842.0, 865.0, 1610.0, 2190.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("bigearthnet", "salinas", "indian_pines"),
        required=True,
    )
    parser.add_argument("--modality", choices=("rgb", "msi", "hsi"), required=True)
    parser.add_argument("--model", choices=("V1", "V3", "V4", "V5", "V7"), required=True)
    parser.add_argument("--split", choices=("development", "formal_test"), required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=PROJECT.parent)
    parser.add_argument("--comparison-lock", type=Path)
    parser.add_argument("--comparison-lock-sha256")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def load_torch_state(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"native checkpoint is not a dictionary: {path}")
    state = checkpoint.get("model", checkpoint)
    if not isinstance(state, dict):
        raise TypeError(f"native checkpoint has no state dictionary: {path}")
    return state


def batch_seed(base_seed: int, split: str, sample_ids: tuple[str, ...]) -> int:
    serialized = f"{base_seed}:{split}:" + "\n".join(sample_ids)
    return int.from_bytes(hashlib.sha256(serialized.encode()).digest()[:8], "big") % (2**31)


def seed_native_mask(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def native_weight_paths(
    model_code: str,
    registry: dict[str, Any],
    workspace: Path,
) -> list[Path]:
    registered = registry["models"][model_code]["weights"]
    records = registered if isinstance(registered, list) else [registered]
    paths = []
    for index, record in enumerate(records):
        path = (workspace / record["path"]).resolve()
        require_file_sha256(
            path,
            str(record["sha256"]),
            label=f"{model_code} native weight {index}",
        )
        paths.append(path)
    return paths


def build_gfm_native(weight_path: Path, workspace: Path) -> nn.Module:
    source_root = workspace / "Geospatial_Foundation_Models"
    sys.path.insert(0, str(source_root))
    try:
        from models.simmim import SimMIM, SwinTransformerForSimMIM

        encoder = SwinTransformerForSimMIM(
            img_size=192,
            patch_size=4,
            in_chans=3,
            num_classes=0,
            embed_dim=128,
            depths=[2, 2, 18, 2],
            num_heads=[4, 8, 16, 32],
            window_size=6,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_path_rate=0.0,
            ape=False,
            patch_norm=True,
            use_checkpoint=False,
        )
        model = SimMIM(encoder=encoder, encoder_stride=32)
    finally:
        sys.path.pop(0)
    state = {
        key.removeprefix("module."): value
        for key, value in load_torch_state(weight_path).items()
        if not key.removeprefix("module.").startswith(("teacher.", "projector."))
    }
    model.load_state_dict(state, strict=True)
    return model.eval()


def build_satmae_native(weight_path: Path, workspace: Path) -> nn.Module:
    root = workspace / "third_party/baselines/stage1_visual/satmae"
    with _isolated_source_import(root), _legacy_numpy_float():
        module = _load_source_module("agrimoe_native_satmae", root / "models_mae_group_channels.py")
        _replace_legacy_timm_block(module)
        model = module.mae_vit_base_patch16_dec512d8b(
            img_size=96,
            patch_size=8,
            in_chans=10,
            channel_groups=((0, 1, 2, 6), (3, 4, 5, 7), (8, 9)),
        )
    from safetensors.torch import load_file

    _strict_load(model, load_file(str(weight_path), device="cpu"))
    return model.eval()


def build_spectralgpt_native(weight_path: Path, workspace: Path) -> nn.Module:
    root = workspace / "third_party/baselines/stage1_visual/spectralgpt"
    logging_stub = ModuleType("util.logging")
    logging_stub.master_print = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    with _isolated_source_import(
        root, injected_modules={"util.logging": logging_stub}
    ), _legacy_numpy_float():
        module = _load_source_module("agrimoe_native_spectralgpt", root / "models_mae_spectral.py")
        model = module.mae_vit_base_patch8_128()
    _strict_load(model, load_torch_state(weight_path))
    return model.eval()


def build_hypersigma_native(weight_path: Path, workspace: Path) -> nn.Module:
    root = workspace / "third_party/baselines/stage1_visual/hypersigma/Pretrain"
    mmengine = ModuleType("mmengine")
    mmengine_dist = ModuleType("mmengine.dist")
    mmengine_dist.get_dist_info = lambda: (0, 1)  # type: ignore[attr-defined]
    mmengine.dist = mmengine_dist  # type: ignore[attr-defined]
    arguments = SimpleNamespace(image_size=64, use_ckpt="False", num_tokens=100)
    injected = {"mmengine": mmengine, "mmengine.dist": mmengine_dist}
    with _isolated_source_import(root, injected_modules=injected), _legacy_numpy_float():
        module = _load_source_module("agrimoe_native_hypersigma", root / "models_mae_Spat.py")
        model = module.spat_mae_b(arguments, inchannels=100)
    _strict_load(
        model,
        load_torch_state(weight_path),
        allowed_unexpected=("fpn1.0.weight", "fpn1.0.bias"),
    )
    return model.eval()


def build_agrimoe_native(
    weight_path: Path,
    registry: dict[str, Any],
    workspace: Path,
) -> nn.Module:
    dofa_record = registry["models"]["V2"]["weights"]
    dofa_path = (workspace / dofa_record["path"]).resolve()
    require_file_sha256(dofa_path, str(dofa_record["sha256"]), label="V7 base DOFA weight")
    model = DOFAUnifiedStage1Model(
        msi_channels=12,
        hsi_channels=270,
        checkpoint_path=str(dofa_path),
        source_root=str(workspace / "DOFA"),
        frozen_backbone=True,
    )
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()


def expand_patch_mask(mask: torch.Tensor, patch_size: int, channels: int) -> torch.Tensor:
    grid_size = int(mask.shape[-1] ** 0.5)
    if grid_size * grid_size != mask.shape[-1]:
        raise ValueError("native patch mask is not square")
    pixels = mask.reshape(mask.shape[0], grid_size, grid_size)
    pixels = pixels.repeat_interleave(patch_size, 1).repeat_interleave(patch_size, 2)
    return pixels[:, None].expand(-1, channels, -1, -1).bool()


def unpatchify_square(patches: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Invert standard square image patches without relying on third-party helper bugs."""

    if patches.ndim != 3 or patch_size <= 0:
        raise ValueError("native patches must have shape [N, L, patch_values]")
    grid_size = int(patches.shape[1] ** 0.5)
    patch_area = patch_size**2
    if grid_size * grid_size != patches.shape[1] or patches.shape[2] % patch_area:
        raise ValueError("native patches do not describe one square image grid")
    channels = patches.shape[2] // patch_area
    values = patches.reshape(
        patches.shape[0],
        grid_size,
        grid_size,
        patch_size,
        patch_size,
        channels,
    )
    values = torch.einsum("nhwpqc->nchpwq", values)
    return values.reshape(
        patches.shape[0],
        channels,
        grid_size * patch_size,
        grid_size * patch_size,
    )


def native_forward(
    model_code: str,
    model: nn.Module,
    batch: Any,
    *,
    modality: str,
    mask_ratio: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images = batch.images
    seed_native_mask(seed)
    if model_code == "V1":
        target = functional.interpolate(
            images, size=(192, 192), mode="bilinear", align_corners=False
        )
        mean = target.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        standard_deviation = target.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        normalized = (target - mean) / standard_deviation
        coarse = deterministic_reconstruction_mask(
            batch.sample_ids,
            split="native",
            mask_seed=seed,
            grid_size=(6, 6),
            patch_size=1,
            mask_ratio=mask_ratio,
        ).to(images.device)
        token_mask = coarse[:, 0].repeat_interleave(8, 1).repeat_interleave(8, 2)
        prediction = model.decoder(model.encoder(normalized, token_mask))
        prediction = prediction * standard_deviation + mean
        pixel_mask = token_mask.repeat_interleave(4, 1).repeat_interleave(4, 2)
        return prediction, target, pixel_mask[:, None]
    if model_code == "V3":
        if batch.wavelengths is None:
            raise ValueError("SatMAE native MSI requires registered wavelengths")
        target = _select_wavelength_channels(
            images,
            batch.wavelengths,
            None,
            SATMAE_WAVELENGTHS_NM,
        )
        target = functional.interpolate(target, size=(96, 96), mode="bilinear", align_corners=False)
        mean = tuple(SENTINEL2_12_MEAN_DN[index] for index in SATMAE_SOURCE_INDICES)
        standard_deviation = tuple(
            SENTINEL2_12_STD_DN[index] for index in SATMAE_SOURCE_INDICES
        )
        target = _sentinel_reflectance_to_unit(target, mean, standard_deviation)
        _, prediction_patches, group_mask = model(target, mask_ratio=mask_ratio)
        prediction_patches = prediction_patches.permute(0, 2, 1, 3).reshape(
            len(target), prediction_patches.shape[2], -1
        )
        prediction = model.unpatchify(prediction_patches, 8, 10)
        channel_mask = torch.zeros(
            len(target), 10, group_mask.shape[-1], dtype=torch.bool, device=target.device
        )
        for group_index, group in enumerate(model.channel_groups):
            channel_mask[:, group] = group_mask[:, group_index, None].bool()
        patch_mask = channel_mask.permute(0, 2, 1)[:, :, :, None].expand(-1, -1, -1, 64)
        pixel_mask = model.unpatchify(
            patch_mask.reshape(len(target), group_mask.shape[-1], -1), 8, 10
        )
        return prediction, target, pixel_mask.bool()
    if model_code == "V4":
        target = functional.interpolate(
            images, size=(128, 128), mode="bilinear", align_corners=False
        )
        target = _sentinel_reflectance_to_unit(
            target, SENTINEL2_12_MEAN_DN, SENTINEL2_12_STD_DN
        )
        latent, mask, ids_restore = model.forward_encoder(target, mask_ratio)
        prediction_patches = model.forward_decoder(latent, ids_restore)
        model.patchify(target.unsqueeze(1))
        prediction = model.unpatchify(prediction_patches).squeeze(1)
        patch_mask = mask[:, :, None].expand_as(prediction_patches)
        pixel_mask = model.unpatchify(patch_mask).squeeze(1).bool()
        return prediction, target, pixel_mask
    if model_code == "V5":
        target = functional.interpolate(images, size=(64, 64), mode="bilinear", align_corners=False)
        target = _spectral_resample(target, 100, None, None)
        _, prediction_patches, mask = model(target, mask_ratio=mask_ratio)
        prediction = unpatchify_square(prediction_patches, 8)
        return prediction, target, expand_patch_mask(mask, 8, 100)
    if model_code == "V7":
        if modality == "rgb":
            wavelengths = images.new_tensor((0.665, 0.560, 0.490))[None].expand(
                len(images), -1
            )
        elif batch.wavelengths is not None:
            wavelengths = batch.wavelengths
        else:
            raise ValueError("AgriMoE native MSI requires registered wavelengths")
        padding_mask = torch.zeros_like(wavelengths, dtype=torch.bool)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        _, prediction, pixel_mask = model._masked_modality(  # noqa: SLF001
            modality,
            images,
            wavelengths,
            padding_mask,
            generator=generator,
        )
        return prediction, model._resize(images), pixel_mask  # noqa: SLF001
    raise ValueError(f"unsupported native model: {model_code}")


def main() -> None:
    args = parse_args()
    if args.workers < 0:
        raise ValueError("worker count cannot be negative")
    workspace = args.workspace.expanduser().resolve()
    protocol_path = (
        args.protocol.expanduser().resolve()
        if args.protocol.is_absolute()
        else (PROJECT / args.protocol).resolve()
    )
    protocol_sha256 = require_file_sha256(
        protocol_path, args.protocol_sha256, label="native-reconstruction protocol"
    )
    protocol = load_json(protocol_path)
    task = [args.dataset, args.modality, args.model]
    if task not in protocol["task_groups"]:
        raise ValueError(f"native reconstruction task is not preregistered: {task}")
    require_file_sha256(
        Path(__file__),
        str(protocol["code_sha256"]["evaluator"]),
        label="native-reconstruction evaluator",
    )
    scorer_path = PROJECT / "agrimoe/evaluation/track_a.py"
    scorer_sha256 = require_file_sha256(
        scorer_path,
        str(protocol["code_sha256"]["scorer"]),
        label="native-reconstruction scorer",
    )
    registry_path = (workspace / protocol["model_registry"]).resolve()
    require_file_sha256(
        registry_path,
        str(protocol["model_registry_sha256"]),
        label="native-reconstruction registry",
    )
    registry = load_json(registry_path)
    training_protocol_path = PROJECT / protocol["data_protocol"]
    require_file_sha256(
        training_protocol_path,
        str(protocol["data_protocol_sha256"]),
        label="native-reconstruction data protocol",
    )
    training_protocol = load_json(training_protocol_path)
    lock_audit = None
    if args.split == "development":
        if args.comparison_lock is not None or args.comparison_lock_sha256 is not None:
            raise ValueError("Development native evaluation must not receive a sealed lock")
        train_dataset, dataset, _, data_audit = build_datasets(
            args.dataset,
            args.modality,
            training_protocol["data"][args.dataset],
            workspace,
        )
        del train_dataset
    else:
        if args.comparison_lock is None or args.comparison_lock_sha256 is None:
            raise PermissionError("formal-test native evaluation requires the comparison lock")
        lock_path = args.comparison_lock.expanduser().resolve()
        lock_sha256 = require_file_sha256(
            lock_path, args.comparison_lock_sha256, label="Stage 1 comparison lock"
        )
        lock = load_json(lock_path)
        if lock.get("status") != "frozen-sealed-test-authorized" or not lock.get(
            "sealed_test_allowed"
        ):
            raise PermissionError("comparison lock does not authorize native sealed test")
        if lock.get("native_protocol_sha256") != protocol_sha256:
            raise RuntimeError("comparison lock and native protocol hashes differ")
        data_config = training_protocol["data"][args.dataset]
        manifest_path = (workspace / data_config["manifest"]).resolve()
        require_file_sha256(
            manifest_path,
            str(data_config["manifest_sha256"]),
            label="native formal-test manifest",
        )
        if args.dataset == "bigearthnet":
            source = BigEarthNetMSIPatchDataset(
                manifest_path,
                "test",
                include_derived_rgb=args.modality == "rgb",
            )
        else:
            source = ExternalHSISpatialDataset(str(manifest_path), "formal_test")
        dataset = TrackAReconstructionDataset(source, args.modality)
        data_audit = {"manifest_path": str(manifest_path), "split": "formal_test"}
        lock_audit = {"path": str(lock_path), "sha256": lock_sha256}

    weights = native_weight_paths(args.model, registry, workspace)
    if args.model == "V1":
        model = build_gfm_native(weights[0], workspace)
    elif args.model == "V3":
        model = build_satmae_native(weights[0], workspace)
    elif args.model == "V4":
        model = build_spectralgpt_native(weights[0], workspace)
    elif args.model == "V5":
        model = build_hypersigma_native(weights[0], workspace)
    else:
        model = build_agrimoe_native(weights[0], registry, workspace)
    device = torch.device(args.device)
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    batch_size = int(protocol["batch_size"][args.model][args.modality])
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_track_a_reconstruction,
    )
    rows = []
    ordered_ids: list[str] = []
    mask_ratio = float(protocol["mask_ratio"][args.model])
    base_seed = int(protocol["mask_seed"])
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device, non_blocking=device.type == "cuda")
            seed = batch_seed(base_seed, args.split, batch.sample_ids)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                prediction, target, mask = native_forward(
                    args.model,
                    model,
                    batch,
                    modality=args.modality,
                    mask_ratio=mask_ratio,
                    seed=seed,
                )
            rows.extend(
                reconstruction_sample_metrics(
                    prediction,
                    target,
                    mask,
                    batch.sample_ids,
                    include_spectral=args.modality in {"msi", "hsi"},
                )
            )
            ordered_ids.extend(batch.sample_ids)
            if (batch_index + 1) % int(protocol["log_every_batches"]) == 0:
                print(
                    f"{args.model}/{args.modality} "
                    f"batch={batch_index + 1}/{len(loader)}",
                    flush=True,
                )
    metric_names = ("mse", "psnr", "ssim")
    if args.modality in {"msi", "hsi"}:
        metric_names += ("sam", "sid")
    metrics = aggregate_sample_metrics(
        rows,
        metric_names,
        confidence=float(protocol["bootstrap"]["confidence"]),
        resamples=int(protocol["bootstrap"]["resamples"]),
        seed=int(protocol["bootstrap"]["seed"]),
    )
    report = {
        "schema_version": 1,
        "scope": "Stage 1 Track V native reconstruction reference",
        "evidence_level": "A-sealed" if args.split == "formal_test" else "B-development",
        "formal_result": args.split == "formal_test",
        "dataset": args.dataset,
        "modality": args.modality,
        "model_code": args.model,
        "split": args.split,
        "sample_count": len(rows),
        "ordered_sample_ids_sha256": ordered_ids_sha256(ordered_ids),
        "native_input_domain": protocol["native_input_domain"][args.model],
        "mask_ratio": mask_ratio,
        "metrics": metrics,
        "weights": [{"path": str(path), "sha256": file_sha256(path)} for path in weights],
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_sha256,
        "scorer_sha256": scorer_sha256,
        "data_audit": data_audit,
        "sealed_lock": lock_audit,
        "sealed_test_forward_count": len(rows) if args.split == "formal_test" else 0,
    }
    output_dir = args.output_dir.expanduser().resolve()
    with LockedOutputDirectory(output_dir) as temporary:
        rows_path = temporary / "per_sample.jsonl"
        with rows_path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        report_path = temporary / "report.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        (temporary / "artifact_sha256.json").write_text(
            json.dumps(
                {
                    "report.json": file_sha256(report_path),
                    "per_sample.jsonl": file_sha256(rows_path),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
