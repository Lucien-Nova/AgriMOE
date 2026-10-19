import torch
from torch import nn

from agrimoe.models.backbones.dofa_top_adapter import DOFATopBlockAdapterEncoder


class FakePatchEmbed(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(3, feature_dim, bias=False)

    def forward(self, image: torch.Tensor, wavelengths: torch.Tensor) -> tuple[torch.Tensor, None]:
        pooled = image.mean(dim=(-1, -2))
        token = self.projection(pooled)[:, None, :]
        return token.repeat(1, 4, 1), None


class FakeBlock(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(feature_dim, feature_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.projection(tokens)


class FakeBackbone(nn.Module):
    def __init__(self, feature_dim: int = 8) -> None:
        super().__init__()
        self.patch_embed = FakePatchEmbed(feature_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, 5, feature_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, feature_dim))
        self.blocks = nn.ModuleList(FakeBlock(feature_dim) for _ in range(4))
        self.norm = nn.LayerNorm(feature_dim)


class FakeEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = FakeBackbone()
        self.image_size = 8

    @staticmethod
    def normalize_wavelengths(wavelengths: torch.Tensor) -> torch.Tensor:
        return wavelengths


def reference_output(encoder: FakeEncoder, images: torch.Tensor) -> torch.Tensor:
    patch_tokens, _ = encoder.backbone.patch_embed(images, torch.ones(3))
    patch_tokens = patch_tokens + encoder.backbone.pos_embed[:, 1:, :]
    cls_token = encoder.backbone.cls_token + encoder.backbone.pos_embed[:, :1, :]
    tokens = torch.cat((cls_token, patch_tokens), dim=1)
    for block in encoder.backbone.blocks:
        tokens = block(tokens)
    return encoder.backbone.norm(tokens[:, 1:, :])


def test_zero_initialized_top_adapter_is_exact_base_encoder() -> None:
    encoder = FakeEncoder()
    model = DOFATopBlockAdapterEncoder(encoder, adapted_blocks=2, rank=3)
    images = torch.randn(1, 3, 8, 8)
    wavelengths = torch.ones(1, 3)

    output = model(images, wavelengths)

    assert torch.equal(output["tokens"], reference_output(encoder, images))
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    assert all(parameter.requires_grad for parameter in model.adapters.parameters())


def test_prefix_tail_matches_full_forward_and_receives_adapter_gradients() -> None:
    encoder = FakeEncoder()
    model = DOFATopBlockAdapterEncoder(encoder, adapted_blocks=2, rank=3)
    images = torch.randn(2, 3, 8, 8)
    wavelengths = torch.ones(2, 3)
    prefix = model.encode_prefix(images, wavelengths)

    full = model(images, wavelengths)["tokens"]
    tail = model.forward_from_prefix(prefix)["tokens"]
    tail.square().mean().backward()

    assert torch.equal(full, tail)
    gradients = [parameter.grad for parameter in model.adapters.parameters()]
    assert any(gradient is not None and torch.count_nonzero(gradient) for gradient in gradients)
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
