from pathlib import Path

import pytest

from scripts import wait_and_finalize_w24_v7_paper_supplement_v2 as supplement_v2


def test_required_inputs_uses_only_v2_paper_and_frozen_comparison() -> None:
    protocol = {
        "inputs": {
            "paper_evidence_v2": {"path": "paper-v2.json"},
            "plantexpertvqa_project_comparison": {"path": "comparison.json"},
        }
    }
    assert supplement_v2.required_inputs(protocol) == [
        Path("/home/remote/lichen/code/AgriMoE/paper-v2.json"),
        Path("/home/remote/lichen/code/AgriMoE/comparison.json"),
    ]


def test_validate_paper_v2_requires_ready_audited_retry() -> None:
    key = "scripts/aggregate_uft_r2s_w24_v7_paper_evidence_v2.py"
    protocol = {
        "inputs": {
            "paper_evidence_v2": {
                "aggregation_protocol_sha256": "protocol-sha",
                "aggregator_key": key,
                "aggregator_sha256": "implementation-sha",
            }
        }
    }
    paper = {
        "status": "ready",
        "current_checkpoint_sha256": supplement_v2.v1.CURRENT_CHECKPOINT_SHA256,
        "aggregation_protocol": {"sha256": "protocol-sha"},
        "implementation": {key: {"sha256": "implementation-sha"}},
        "readiness": {"paper_evidence_ready": True, "all_formal_completed": True},
        "aggregation_policy": {
            "missing_metrics_filled_with_zero": False,
            "failed_results_dropped": False,
            "old_checkpoint_metrics_relabelled_as_v7": False,
            "test_results_used_for_selection": False,
        },
        "formal": {
            "plantexpertvqa": {"state": "completed", "sample_count": 108865},
            "earthvqa_val": {"state": "completed", "sample_count": 55893},
        },
        "efficiency_engineering_retry": {"schema_adapter_only": True},
    }
    supplement_v2.validate_paper_v2(paper, protocol)
    paper["efficiency_engineering_retry"]["schema_adapter_only"] = False
    with pytest.raises(ValueError, match="paper evidence v2 contract changed"):
        supplement_v2.validate_paper_v2(paper, protocol)
