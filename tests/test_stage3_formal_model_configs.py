from __future__ import annotations

import json
from pathlib import Path

CONFIG_ROOT = Path("configs/formal_comparisons/stage3")


def test_sparse_formal_configs_share_parameter_topology() -> None:
    documents = [
        json.loads((CONFIG_ROOT / name).read_text())
        for name in (
            "m1_switch_style_top1.json",
            "m2_gshard_style_top2.json",
            "m3_task_concept_top2.json",
            "m4_agrimoe_semantic_top2.json",
        )
    ]

    assert {document["model_id"] for document in documents} == {"M1", "M2", "M3", "M4"}
    for key in ("architecture", "num_specialists", "specialist_adapter_rank"):
        assert len({document[key] for document in documents}) == 1
    assert documents[0]["top_k"] == 1
    assert all(document["top_k"] == 2 for document in documents[1:])


def test_semantic_conditions_are_added_monotonically() -> None:
    m2 = json.loads((CONFIG_ROOT / "m2_gshard_style_top2.json").read_text())
    m3 = json.loads((CONFIG_ROOT / "m3_task_concept_top2.json").read_text())
    m4 = json.loads((CONFIG_ROOT / "m4_agrimoe_semantic_top2.json").read_text())

    assert not any(
        m2[key]
        for key in (
            "use_task_condition",
            "use_concept_condition",
            "use_modality_condition",
        )
    )
    assert m3["use_task_condition"] and m3["use_concept_condition"]
    assert not m3["use_modality_condition"]
    assert all(
        m4[key]
        for key in (
            "use_task_condition",
            "use_concept_condition",
            "use_modality_condition",
        )
    )
