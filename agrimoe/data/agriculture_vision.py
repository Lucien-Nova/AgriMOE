"""Agriculture-Vision 2021 paired RGB-NIR segmentation dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .multimodal import UnifiedAgriSample

AGRICULTURE_VISION_CLASSES = (
    "double_plant",
    "drydown",
    "endrow",
    "nutrient_deficiency",
    "planter_skip",
    "storm_damage",
    "water",
    "waterway",
    "weed_cluster",
)


def _image_tensor(path: Path, mode: str) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert(mode), dtype=np.float32).copy()
    if array.ndim == 2:
        array = array[:, :, None]
    return torch.from_numpy(array).permute(2, 0, 1).contiguous() / 255.0


def _binary_mask(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.uint8).copy()
    return torch.from_numpy(array > 0)


class AgricultureVisionDataset(Dataset):
    """Load pixel-aligned RGB and NIR images with official anomaly masks."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        manifest_path: str | Path | None = None,
        nir_wavelength_nm: float = 800.0,
        load_segmentation: bool = True,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"unknown Agriculture-Vision split: {split}")
        if nir_wavelength_nm <= 0:
            raise ValueError("nir_wavelength_nm must be positive")
        self.root = Path(root)
        self.split = split
        self.split_root = self.root / split
        self.nir_wavelength_nm = float(nir_wavelength_nm)
        self.load_segmentation = load_segmentation
        manifest = (
            Path(manifest_path)
            if manifest_path is not None
            else self.root / "manifests" / f"{split}.txt"
        )
        if manifest.is_file():
            self.sample_ids = tuple(
                line.strip() for line in manifest.read_text().splitlines() if line.strip()
            )
        else:
            self.sample_ids = tuple(
                sorted(path.stem for path in (self.split_root / "images" / "rgb").glob("*.jpg"))
            )
        if not self.sample_ids:
            raise ValueError(f"no Agriculture-Vision samples found for split={split}")

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> UnifiedAgriSample:
        sample_id = self.sample_ids[index]
        rgb_path = self.split_root / "images" / "rgb" / f"{sample_id}.jpg"
        nir_path = self.split_root / "images" / "nir" / f"{sample_id}.jpg"
        rgb = _image_tensor(rgb_path, "RGB")
        nir = _image_tensor(nir_path, "L")
        if rgb.shape[1:] != nir.shape[1:]:
            raise ValueError(f"RGB/NIR spatial mismatch for {sample_id}")

        target = None
        metadata = {
            "split": self.split,
            "rgb_path": str(rgb_path),
            "nir_path": str(nir_path),
            # Agriculture-Vision does not publish one precise NIR center wavelength. The
            # configurable approximation is explicit so it is never mistaken for metadata.
            "nir_wavelength_source": "configured_approximation",
        }
        if self.load_segmentation:
            valid_mask = _binary_mask(self.split_root / "masks" / f"{sample_id}.png")
            boundary = _binary_mask(self.split_root / "boundaries" / f"{sample_id}.png")
            labels = None
            if self.split != "test":
                labels = torch.stack(
                    [
                        _binary_mask(
                            self.split_root
                            / "labels"
                            / class_name
                            / f"{sample_id}.png"
                        )
                        for class_name in AGRICULTURE_VISION_CLASSES
                    ]
                )
            if valid_mask.shape != rgb.shape[1:] or boundary.shape != rgb.shape[1:]:
                raise ValueError(f"mask/image spatial mismatch for {sample_id}")
            if labels is not None and labels.shape[1:] != rgb.shape[1:]:
                raise ValueError(f"label/image spatial mismatch for {sample_id}")
            target = {
                "labels": labels,
                "valid_mask": valid_mask,
                "boundary": boundary,
                "class_names": AGRICULTURE_VISION_CLASSES,
            }

        return UnifiedAgriSample(
            sample_id=f"agriculture-vision-{self.split}-{sample_id}",
            rgb=rgb,
            # The one NIR band is represented through the MSI contract so RGB and spectral
            # tokens remain separately identifiable by the Stage 3 modality router.
            msi=nir,
            wavelengths={"msi": torch.tensor([self.nir_wavelength_nm])},
            sensor_id="Agriculture-Vision-aerial-RGB-NIR",
            scale_id="512px-tile",
            pair_id=f"agriculture-vision:{sample_id}",
            target=target,
            metadata=metadata,
        )
