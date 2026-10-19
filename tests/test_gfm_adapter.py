from pathlib import Path

import pytest
import torch

from agrimoe.models.backbones import GFMBackboneAdapter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
GFM_ROOT = WORKSPACE_ROOT / "Geospatial_Foundation_Models"
CHECKPOINT = GFM_ROOT / "output" / "simmim_pretrain" / "gfm.pth"


@pytest.fixture(scope="module")
def adapter() -> GFMBackboneAdapter:
    if not CHECKPOINT.is_file():
        pytest.skip(f"GFM checkpoint unavailable: {CHECKPOINT}")
    return GFMBackboneAdapter(CHECKPOINT, gfm_source_root=GFM_ROOT)


def test_checkpoint_loads_without_unexpected_keys(adapter: GFMBackboneAdapter) -> None:
    assert adapter.load_report is not None
    assert adapter.load_report.unexpected_keys == ()


def test_forward_shapes_and_finite_values(adapter: GFMBackboneAdapter) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter.to(device).eval()
    images = torch.randn(1, 3, 256, 256, device=device)
    with torch.inference_mode():
        output = adapter(images, return_hidden_states=True)
    assert output["tokens"].shape == (1, 64, 1024)
    assert output["pooled"].shape == (1, 1024)
    assert output["spatial_shape"] == (8, 8)
    assert len(output["hidden_states"]) == 4
    assert torch.isfinite(output["tokens"]).all()
    assert torch.isfinite(output["pooled"]).all()


def test_freeze_and_selective_unfreeze(adapter: GFMBackboneAdapter) -> None:
    adapter.freeze_backbone()
    assert not any(parameter.requires_grad for parameter in adapter.backbone.parameters())
    adapter.unfreeze_last_blocks(0)
    assert not any(parameter.requires_grad for parameter in adapter.backbone.parameters())
    adapter.unfreeze_last_blocks(2)
    blocks = [block for layer in adapter.backbone.layers for block in layer.blocks]
    frozen_parameters = (parameter for block in blocks[:-2] for parameter in block.parameters())
    assert not any(parameter.requires_grad for parameter in frozen_parameters)
    assert all(parameter.requires_grad for block in blocks[-2:] for parameter in block.parameters())


@pytest.mark.parametrize(
    ("shape", "error"),
    [((1, 4, 256, 256), ValueError), ((1, 3, 224, 224), ValueError)],
)
def test_input_shape_checks(
    adapter: GFMBackboneAdapter, shape: tuple[int, ...], error: type[Exception]
) -> None:
    device = next(adapter.parameters()).device
    with pytest.raises(error):
        adapter(torch.randn(*shape, device=device))
