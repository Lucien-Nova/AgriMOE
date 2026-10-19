from types import SimpleNamespace

import torch

from agrimoe.models.language.role_gated_hierarchical_entity_probe import (
    RoleGatedConditionalDiseaseResidual,
)
from scripts.evaluate_uft_r2s_w18d_confirmation import (
    build_confirmation_partition,
    predict_candidate_once,
)


def test_confirmation_partition_preserves_frozen_domains_and_roles() -> None:
    records = [
        {
            "question_id": "q-a",
            "image_sha256": "image-a",
            "crop": "wheat",
            "disease": "rust",
            "disease_evidence": None,
            "question_task_id": 1,
            "task_id": 3,
            "disease_role": "absent",
            "domain": "a",
            "stratum": "implicit_disease",
        },
        {
            "question_id": "q-b",
            "image_sha256": "image-b",
            "crop": "rice",
            "disease": "blight",
            "disease_evidence": "blight",
            "question_task_id": 2,
            "task_id": 3,
            "disease_role": "target",
            "domain": "b",
            "stratum": "explicit_target",
        },
    ]
    cache = {
        "records": records,
        "projected_visual": torch.zeros(2, 3, 4, dtype=torch.bfloat16),
        "visual_mask": torch.ones(2, 3, dtype=torch.bool),
        "policy": {"candidate_or_control_head_forwards": 0},
    }
    vocabulary = SimpleNamespace(
        categories={"crop": ("wheat", "rice"), "disease": ("rust", "blight")}
    )
    protocol = {
        "data": {
            "expected_count": 2,
            "expected_projected_shape": [2, 3, 4],
            "domains": ["a", "b"],
            "expected_domain_counts": {"a": 1, "b": 1},
        }
    }

    partition, domains, audit = build_confirmation_partition(cache, vocabulary, protocol)

    assert partition["sample_ids"] == ("w18d-confirm:q-a", "w18d-confirm:q-b")
    assert partition["disease_role_ids"].tolist() == [0, 1]
    assert partition["disease_evidence"].tolist() == [-1, 1]
    assert domains["a"].tolist() == [0]
    assert domains["b"].tolist() == [1]
    assert audit["unique_image_sha256"] == 2


def test_candidate_confirmation_reuses_unsafe_control_distribution() -> None:
    model = RoleGatedConditionalDiseaseResidual(
        token_dim=4,
        crop_classes=2,
        disease_classes=3,
        question_task_classes=4,
        hidden_dim=8,
        context_dim=4,
        crop_adapter_rank=2,
        dropout=0.0,
    ).eval()
    partition = {
        "count": 4,
        "projected_visual": torch.randn(4, 3, 4),
        "visual_mask": torch.ones(4, 3, dtype=torch.bool),
        "question_task_ids": torch.arange(4),
        "disease_role_ids": torch.tensor([0, 1, 2, 3]),
        "disease_evidence": torch.tensor([-1, 0, -1, -1]),
    }
    crop_logits = torch.randn(4, 2)
    disease_logits = torch.randn(4, 3)
    disease_logits[:, 2] = -torch.inf

    observed, checks = predict_candidate_once(
        model,
        partition,
        crop_logits,
        disease_logits,
        batch_size=2,
        device=torch.device("cpu"),
    )

    # Zero-initialized safe residuals and protected unsafe roles both reproduce W17 exactly.
    assert torch.allclose(observed, disease_logits.log_softmax(dim=-1))
    assert checks == {
        "frozen_crop_exact_identity": True,
        "unsafe_role_exact_identity": True,
    }
