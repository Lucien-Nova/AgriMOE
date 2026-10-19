import pytest
import torch

from agrimoe.models.fusion.projector import MultimodalProjector
from agrimoe.models.fusion.projector_masked_v1 import install_mask_safe_projector


def inputs():
    torch.manual_seed(31)
    return torch.randn(1, 2, 4), torch.tensor([[True, False]]), torch.tensor([[1, -1]])


def test_old_forward_hides_nan_padding_but_backward_is_nonfinite():
    tokens, mask, ids = inputs()
    tokens[:, 1] = float("nan")
    old = MultimodalProjector(4, 6)
    output = old(tokens, mask, ids)
    assert torch.isfinite(output).all()
    output[:, 0].square().sum().backward()
    assert any(p.grad is not None and not torch.isfinite(p.grad).all() for p in old.parameters())


def test_fix_preserves_clean_output_and_gradients_with_nan_and_bad_padding_ids():
    tokens, mask, ids = inputs()
    old = MultimodalProjector(4, 6)
    fixed = MultimodalProjector(4, 6)
    fixed.load_state_dict(old.state_dict(), strict=True)
    install_mask_safe_projector(fixed)
    expected = old(tokens, mask, ids)
    damaged = tokens.clone()
    damaged[:, 1] = float("nan")
    damaged.requires_grad_()
    actual = fixed(damaged, mask, torch.tensor([[1, 999]]), torch.tensor([[0, 999]]))
    # Use identical valid token-type semantics in the comparator.
    expected = old(tokens, mask, ids, torch.tensor([[0, -1]]))
    assert torch.allclose(actual, expected)
    actual[:, 0].square().sum().backward()
    expected[:, 0].square().sum().backward()
    assert torch.isfinite(damaged.grad).all()
    assert damaged.grad[:, 1].eq(0).all()
    for (name, a), (other, b) in zip(old.named_parameters(), fixed.named_parameters()):
        assert name == other
        assert torch.isfinite(b.grad).all()
        assert torch.allclose(a.grad, b.grad)
    assert old.state_dict().keys() == fixed.state_dict().keys()


def test_valid_corruption_is_not_silently_sanitized():
    tokens, mask, ids = inputs()
    fixed = install_mask_safe_projector(MultimodalProjector(4, 6))
    bad = tokens.clone(); bad[:, 0] = float("nan")
    with pytest.raises(ValueError, match="valid visual tokens"):
        fixed(bad, mask, ids)
    with pytest.raises(ValueError, match="valid modality"):
        fixed(tokens, mask, torch.tensor([[999, -1]]))
    with pytest.raises(ValueError, match="valid token type"):
        fixed(tokens, mask, ids, torch.tensor([[999, -1]]))
    forward = fixed.forward
    assert install_mask_safe_projector(fixed) is fixed
    assert fixed.forward is forward
