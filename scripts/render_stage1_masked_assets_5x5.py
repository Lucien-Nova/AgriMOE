#!/usr/bin/env python3
"""Render the Stage 1 masked-input illustrations with a coarse 5x5 mask.

The formal Stage 1 encoder still uses its native spatial token mask.  This
utility only creates presentation assets for the architecture figure: it
applies a deterministic coarse spatial mask to the real validation samples and
does not run inference or change any checkpoint, training, or evaluation
artifact.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import cm
from matplotlib.patches import Rectangle
from torch.nn import functional as F

from agrimoe.data import BigEarthNetMSIPatchDataset, WHUHiPatchDataset


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
OUTPUT_DIR = PROJECT / "outputs/stage1_reconstructed_outputs_v1"
BIG_MANIFEST = WORKSPACE / "datasets/BigEarthNet-S2/manifests/stage1_formal_v1.json"
HSI_MANIFEST = WORKSPACE / "datasets/whu_hi/manifests/longkou_stage1_formal_train_v1.json"

DISPLAY_GRID = 5
IMAGE_SIZE = 224
SPATIAL_MASK_RATIO = 0.5
MASK_SEEDS = {
    "rgb": 2026090201,
    "msi": 2026090202,
    "hsi": 2026090203,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_numpy(value: torch.Tensor) -> np.ndarray:
    """Convert one dataset tensor to a detached CPU array."""

    return value.detach().cpu().numpy().astype(np.float32, copy=False)


def resize_to_model(image: np.ndarray) -> np.ndarray:
    """Match the Stage 1 model's bilinear resize to its 224-pixel canvas."""

    tensor = torch.from_numpy(image).unsqueeze(0)
    return F.interpolate(
        tensor, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
    )[0].numpy()


def make_visual_mask(seed: int) -> np.ndarray:
    """Return an exact-count deterministic mask over the 5x5 display grid."""

    cell_count = DISPLAY_GRID * DISPLAY_GRID
    masked_count = round(cell_count * SPATIAL_MASK_RATIO)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    selected = torch.randperm(cell_count, generator=generator)[:masked_count]
    mask = torch.zeros(cell_count, dtype=torch.bool)
    mask[selected] = True
    return mask.reshape(DISPLAY_GRID, DISPLAY_GRID).numpy()


def apply_visual_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero the same coarse spatial cells in every spectral channel."""

    if image.ndim != 3 or image.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"expected [C, {IMAGE_SIZE}, {IMAGE_SIZE}] image, got {image.shape}")
    if mask.shape != (DISPLAY_GRID, DISPLAY_GRID):
        raise ValueError(f"expected {DISPLAY_GRID}x{DISPLAY_GRID} mask, got {mask.shape}")
    edges = np.linspace(0, IMAGE_SIZE, DISPLAY_GRID + 1, dtype=int)
    pixel_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    for row in range(DISPLAY_GRID):
        for column in range(DISPLAY_GRID):
            pixel_mask[
                edges[row] : edges[row + 1], edges[column] : edges[column + 1]
            ] = mask[row, column]
    masked = image.copy()
    masked[:, pixel_mask] = 0.0
    return masked


def stretch(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Apply the same per-channel percentile scale used by the existing assets."""

    channels = []
    for channel in range(image.shape[0]):
        low, high = np.percentile(reference[channel], [2, 98])
        channels.append(
            np.clip((image[channel] - low) / max(float(high - low), 1e-6), 0, 1)
        )
    return np.moveaxis(np.stack(channels), 0, -1)


def add_grid(ax: plt.Axes) -> None:
    """Draw only the five-by-five cell boundaries on a 224-pixel image."""

    edges = np.linspace(0, IMAGE_SIZE, DISPLAY_GRID + 1, dtype=int)
    for edge in edges[1:-1]:
        coordinate = edge - 0.5
        ax.axvline(coordinate, color="white", linewidth=0.9, alpha=0.9)
        ax.axhline(coordinate, color="white", linewidth=0.9, alpha=0.9)


def save_image_panel(image: np.ndarray, reference: np.ndarray, title: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(5, 5), dpi=240)
    axis.imshow(stretch(image, reference), interpolation="nearest")
    add_grid(axis)
    axis.set_title(title, fontsize=13)
    axis.axis("off")
    figure.savefig(path, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(figure)


def draw_hsi_cube(
    axis: plt.Axes,
    image: np.ndarray,
    reference: np.ndarray,
    wavelengths: np.ndarray,
) -> list[int]:
    """Draw six representative HSI planes and their coarse cell boundaries."""

    requested = (450.0, 550.0, 650.0, 700.0, 800.0, 900.0)
    indices = [int(np.argmin(np.abs(wavelengths - value))) for value in requested]
    height, width = image.shape[-2:]
    yy, xx = np.mgrid[0:height, 0:width]
    xx = xx / max(width - 1, 1)
    yy = yy / max(height - 1, 1)
    for depth, index in enumerate(indices):
        low, high = np.percentile(reference[index], [2, 98])
        plane = np.clip((image[index] - low) / max(float(high - low), 1e-6), 0, 1)
        z_value = depth / max(len(indices) - 1, 1)
        z = np.full_like(xx, z_value, dtype=np.float32)
        axis.plot_surface(
            xx,
            yy,
            z,
            facecolors=cm.turbo(plane),
            rstride=1,
            cstride=1,
            linewidth=0,
            antialiased=False,
            shade=False,
            alpha=0.9,
        )
        # Explicitly draw the 5x5 boundaries on each 3-D plane; using a
        # per-pixel surface edge would make the figure unreadably dense.
        for position in range(1, DISPLAY_GRID):
            coordinate = position / DISPLAY_GRID
            axis.plot(
                [coordinate, coordinate],
                [0, 1],
                [z_value, z_value],
                color="white",
                linewidth=0.55,
                alpha=0.8,
            )
            axis.plot(
                [0, 1],
                [coordinate, coordinate],
                [z_value, z_value],
                color="white",
                linewidth=0.55,
                alpha=0.8,
            )
    axis.set_xlabel("width")
    axis.set_ylabel("height")
    axis.set_zlabel("spectral position")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_zlim(0, 1)
    axis.view_init(elev=25, azim=-58)
    return indices


def save_hsi_panel(
    image: np.ndarray,
    reference: np.ndarray,
    wavelengths: np.ndarray,
    title: str,
    path: Path,
) -> list[float]:
    figure = plt.figure(figsize=(9.4, 7.2), dpi=240)
    axis = figure.add_axes((0.03, 0.08, 0.72, 0.80), projection="3d")
    indices = draw_hsi_cube(axis, image, reference, wavelengths)
    axis.set_title(title, pad=14, fontsize=13)

    # Keep labels outside the 3-D surfaces so they cannot be occluded by a
    # masked plane or by the perspective projection.
    legend = figure.add_axes((0.78, 0.20, 0.20, 0.55))
    legend.set_xlim(0, 1)
    legend.set_ylim(0, 1)
    legend.axis("off")
    legend.text(0.0, 1.02, "Displayed spectral slices", fontsize=10, weight="bold")
    for depth, index in enumerate(indices):
        y = 0.86 - depth * (0.72 / max(len(indices) - 1, 1))
        color = cm.turbo(depth / max(len(indices) - 1, 1))
        legend.add_patch(
            Rectangle(
                (0.0, y - 0.035),
                0.16,
                0.07,
                facecolor=color,
                edgecolor="black",
                linewidth=0.4,
            )
        )
        legend.text(
            0.23,
            y,
            f"{wavelengths[index]:.1f} nm",
            va="center",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "0.75", "pad": 2.2},
        )
    legend.text(0.0, -0.04, "Full output: 270 bands", fontsize=9, color="0.25")
    figure.savefig(path, bbox_inches="tight", pad_inches=0.10, facecolor="white")
    plt.close(figure)
    return [float(wavelengths[index]) for index in indices]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    big = BigEarthNetMSIPatchDataset(BIG_MANIFEST, "val", include_derived_rgb=True)
    hsi_dataset = WHUHiPatchDataset(HSI_MANIFEST, "val")
    big_sample = big[0]
    hsi_sample = hsi_dataset[0]

    rgb = resize_to_model(to_numpy(big_sample.rgb))
    msi = resize_to_model(to_numpy(big_sample.msi))
    hsi = resize_to_model(to_numpy(hsi_sample.hsi))
    wavelengths = to_numpy(hsi_sample.wavelengths["hsi"])

    masks = {name: make_visual_mask(seed) for name, seed in MASK_SEEDS.items()}
    masked_rgb = apply_visual_mask(rgb, masks["rgb"])
    masked_msi = apply_visual_mask(msi, masks["msi"])
    masked_hsi = apply_visual_mask(hsi, masks["hsi"])

    save_image_panel(
        masked_rgb,
        rgb,
        "Masked RGB input | 5x5 coarse spatial mask",
        OUTPUT_DIR / "01_masked_rgb.png",
    )
    display_channels = [big.bands.index(band) for band in ("B08", "B04", "B03")]
    save_image_panel(
        masked_msi[display_channels],
        msi[display_channels],
        "Masked MSI input\nB08/B04/B03 false color | 5x5 coarse spatial mask",
        OUTPUT_DIR / "03_masked_msi.png",
    )
    displayed_wavelengths = save_hsi_panel(
        masked_hsi,
        hsi,
        wavelengths,
        "Masked HSI input\nselected slices from 270 bands | 5x5 coarse spatial mask",
        OUTPUT_DIR / "02_masked_hsi_cube.png",
    )

    metadata_path = OUTPUT_DIR / "metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    metadata["visual_mask"] = {
        "grid": "5x5",
        "masked_cells": round(DISPLAY_GRID * DISPLAY_GRID * SPATIAL_MASK_RATIO),
        "total_cells": DISPLAY_GRID * DISPLAY_GRID,
        "nominal_spatial_mask_ratio": SPATIAL_MASK_RATIO,
        "actual_cell_ratio": round(DISPLAY_GRID * DISPLAY_GRID * SPATIAL_MASK_RATIO)
        / (DISPLAY_GRID * DISPLAY_GRID),
        "seeds": MASK_SEEDS,
        "patterns_row_major": {
            name: mask.astype(int).tolist() for name, mask in masks.items()
        },
        "semantics": (
            "Presentation-only coarse spatial mask applied to real validation samples; "
            "the formal model native spatial token grid remains 14x14 and no model "
            "forward or evaluation artifact was changed."
        ),
    }
    metadata["display_grid"] = (
        "5x5 coarse spatial mask for masked inputs; reconstruction figures retain "
        "their 5x5 presentation grid; model native spatial token grid remains 14x14"
    )
    metadata["hsi_cube_display_wavelength_nm"] = displayed_wavelengths
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    readme_path = OUTPUT_DIR / "README.md"
    readme_path.write_text(
        "# Stage 1 reconstruction and masked-input assets\n\n"
        "Six standalone figures are provided: one reconstructed output and one masked input "
        "for each RGB, HSI, and MSI modality.\n\n"
        "- `01_reconstructed_rgb.png` / `01_masked_rgb.png`\n"
        "- `02_reconstructed_hsi_cube.png` / `02_masked_hsi_cube.png`\n"
        "- `03_reconstructed_msi.png` / `03_masked_msi.png` (B08/B04/B03 false-color composite)\n\n"
        "The reconstruction panels are generated by a frozen Stage 1 checkpoint. The HSI cube "
        "shows selected slices from the full 270-band output. RGB/MSI use one paired "
        "BigEarthNet patch; HSI uses an independent WHU-Hi LongKou patch.\n\n"
        "The three masked-input illustrations now use a deterministic coarse `5x5` spatial "
        "mask with 12 of 25 cells masked (the nearest integer representation of the formal "
        "50% spatial-mask ratio). This is a presentation-only abstraction; the formal model "
        "still uses its native `14x14` spatial token mask, and no checkpoint or evaluation "
        "result is changed.\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "mask_grid": "5x5",
                "masked_cells": round(DISPLAY_GRID * DISPLAY_GRID * SPATIAL_MASK_RATIO),
                "files": {
                    name: (OUTPUT_DIR / name).stat().st_size
                    for name in (
                        "01_masked_rgb.png",
                        "02_masked_hsi_cube.png",
                        "03_masked_msi.png",
                    )
                },
                "manifest_sha256": {
                    "bigearthnet": sha256(BIG_MANIFEST),
                    "hsi": sha256(HSI_MANIFEST),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
