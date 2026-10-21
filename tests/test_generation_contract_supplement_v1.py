import pytest
import torch
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

from scripts import audit_agrimoe_generation_contract_supplement_v1 as supplemental
from scripts import diagnose_agrimoe_generation_contract_v1 as protocol


def fixture_evidence():
    raw = [torch.tensor([[0.0, 0.0, 5.0, -3.0, 1.0]])] * 3
    ids = torch.tensor([[2, 2, 2]])
    processed = []
    for step in range(3):
        value = RepetitionPenaltyLogitsProcessor(1.05)(ids[:, :step], raw[step].clone())
        if step == 0:
            value[:, :2] = -torch.inf
        if step < 2:
            value[:, 1] = -torch.inf
        processed.append(value)
    return [
        {
            "arm": a,
            "condition": c,
            "position": i,
            "source": "cddm" if i < 2 else "plantexpertvqa",
            "raw": raw,
            "replay": raw,
            "processed": processed,
            "generated_ids": ids,
            "allowed_first_ids": (2, 3, 4),
            "eos_id": 1,
            "prefix_equal": True,
            "counts": {"stage2": 1, "gen_lm": 3, "replay_lm": 3},
        }
        for a in protocol.ARMS
        for c in protocol.CONDITIONS
        for i in (0, 1, 8, 9)
    ]


def test_pinned_penalty_matches_transformers_without_relaxing_raw_logits():
    evidence = fixture_evidence()
    summary = supplemental.summarize(evidence, 1.05)
    assert summary["all_steps_within_tolerance"] is True
    assert summary["max_logit_absolute_error"] == 0
    assert summary["visual_condition_contrasts"]["candidate"]["same_sequence_fraction"] == 1
    assert summary["promote"] is False
    with pytest.raises(ValueError, match="processors"):
        supplemental.summarize(evidence, 1.0)
    evidence[0] = {**evidence[0], "replay": [v + 1 for v in evidence[0]["replay"]]}
    assert supplemental.summarize(evidence, 1.05)["all_steps_within_tolerance"] is False


@pytest.mark.parametrize("fault", ["nonfinite", "extra_forward", "nongreedy", "score_tamper"])
def test_supplement_retains_rejection_checks(fault):
    evidence = fixture_evidence()
    if fault == "nonfinite":
        evidence[0]["raw"][0][0, 2] = float("nan")
    elif fault == "extra_forward":
        evidence[0]["counts"]["stage2"] = 2
    elif fault == "nongreedy":
        evidence[0]["generated_ids"][0, 0] = 4
    else:
        evidence[0]["processed"][0][0, 2] += 0.5
    with pytest.raises(ValueError):
        supplemental.summarize(evidence, 1.05)
