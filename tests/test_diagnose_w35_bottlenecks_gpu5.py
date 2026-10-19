"""CPU-only checks for Development cohort selection and reversible ablation."""

from types import SimpleNamespace

import torch

from scripts.diagnose_w35_bottlenecks_gpu5 import (
    dense_decoder,
    diagnostic_positions,
    donor_indices,
    equal_optional,
)


def test_positions_depend_only_on_public_identity():
    rows = []
    for index in range(26):
        rows.extend(
            [
                dict(
                    dataset="D",
                    task_category=f"T{index}",
                    answer_mode="short",
                    sample_id=f"z{index}",
                    reference="yes",
                ),
                dict(
                    dataset="D",
                    task_category=f"T{index}",
                    answer_mode="short",
                    sample_id=f"a{index}",
                    reference="no",
                ),
            ]
        )
    assert diagnostic_positions(rows) == [
        2 * i + 1 for i in sorted(range(26), key=lambda x: f"T{x}")
    ]
    for row in rows:
        row["reference"] = "different reference"
    assert diagnostic_positions(rows) == [
        2 * i + 1 for i in sorted(range(26), key=lambda x: f"T{x}")
    ]


def test_same_layout_different_pair_donor():
    def sample(pid, n):
        return SimpleNamespace(
            stage2=SimpleNamespace(
                pair_id=pid,
                visual_tokens=torch.full((2, 3), float(n)),
                modality_ids=torch.zeros(2, dtype=torch.long),
                token_type_ids=None,
                token_wavelengths=None,
            )
        )

    samples = [sample("same", 0), sample("same", 1), sample("other", 2)]
    rows = [
        dict(dataset="D", task_category="T", answer_mode="short", sample_id=str(i))
        for i in range(3)
    ]
    assert donor_indices(samples, ["same", "same", "other"], rows, [0]) == {0: 2}
    assert equal_optional(None, None) and not equal_optional(None, torch.zeros(1))


def test_dense_restores_wrappers_after_failure():
    dense = torch.nn.Linear(3, 3)
    moe = SimpleNamespace(shared_expert=dense)
    wrapper = SimpleNamespace(base_ffn=moe)
    layer = SimpleNamespace(mlp=wrapper)
    base = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    model = SimpleNamespace(
        moe_controller=SimpleNamespace(layers=[moe], layer_indices=(0,)),
        language_model=SimpleNamespace(get_base_model=lambda: base),
    )
    try:
        with dense_decoder(model):
            assert layer.mlp is dense
            raise RuntimeError("inference failed")
    except RuntimeError:
        pass
    assert layer.mlp is wrapper


def test_nan_wavelength_sentinel_same_layout():
    a = torch.tensor([float("nan"), float("nan")], dtype=torch.float32)
    b = a.clone()
    assert equal_optional(a, b)
    assert not equal_optional(a, torch.tensor([1.0, 2.0]))


def test_sparse_only_bypass_preserves_outer_residual_and_restores_forward():
    from scripts.diagnose_w35_bottlenecks_gpu5_v2 import without_sparse_specialists

    class MoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_expert = torch.nn.Identity()

        def forward(self, x):
            return self.shared_expert(x) + 3

    class Wrapper(torch.nn.Module):
        def __init__(self, moe):
            super().__init__()
            self.base_ffn = moe

        def forward(self, x):
            return self.base_ffn(x) + 2

    moe = MoE()
    wrapper = Wrapper(moe)
    layer = SimpleNamespace(mlp=wrapper)
    base = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    model = SimpleNamespace(
        moe_controller=SimpleNamespace(layers=[moe], layer_indices=(0,)),
        language_model=SimpleNamespace(get_base_model=lambda: base),
    )
    x = torch.ones((1, 3))
    assert torch.equal(wrapper(x), x + 5)
    with without_sparse_specialists(model):
        assert torch.equal(wrapper(x), x + 2)
        assert layer.mlp is wrapper
    assert torch.equal(wrapper(x), x + 5)
    assert "forward" not in moe.__dict__
