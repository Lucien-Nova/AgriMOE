from types import SimpleNamespace

import pytest
import torch

from scripts.diagnose_agrimoe_visual_path_v1 import build_donors, statistics, summarize


def sample(index, visual, dataset="d", pair=None):
    return SimpleNamespace(stage2=SimpleNamespace(sample_id=f"{dataset}::{index}",
                           pair_id=pair, modality_ids=torch.tensor([0]),
                           visual_tokens=torch.tensor([[float(visual)]])))


def test_donors_use_public_identity_and_distinct_visuals():
    samples = [sample(i, i, dataset="a" if i < 2 else "b") for i in range(4)]
    rows = build_donors(samples)
    assert len({r["donor_index"] for r in rows}) == 4
    for row in rows:
        assert row["sample_id"].split("::")[0] == row["donor_id"].split("::")[0]
        assert row["visual_sha256"] != row["donor_visual_sha256"]
        assert row["sample_id"] != row["donor_id"]
    assert build_donors(samples) == rows


@pytest.mark.parametrize("samples", [[sample(0, 1)], [sample(0, 1), sample(1, 1)],
                                   [sample(0, 1, pair="same"), sample(1, 2, pair="same")]])
def test_impossible_matching_stops_without_reselecting(samples):
    with pytest.raises(ValueError, match="donor bijection"):
        build_donors(samples)


def test_statistics_rejects_nonfinite_and_empty():
    assert statistics([1., 2.])["mean"] == 1.5
    for values in ([], [float("nan")]):
        with pytest.raises(ValueError, match="diagnostic"):
            statistics(values)


def test_stage_summary_keeps_scalar_js_and_slot_comparisons_separate():
    stages = ("input_visual", "projector", "query_tokens", "projected_queries", "decoder_prefix")
    probe = {"means": [{k: torch.ones(2) for k in stages}],
             "features": [{k: torch.ones(4) for k in stages[2:]}],
             "logprobs": torch.tensor([[0., -1.]])}
    result = summarize({"correct": probe, "zero_visual": probe, "wrong_visual": probe})
    for value in result.values():
        assert value["unprocessed_next_token_js_nats"]["mean"] == 0.
        assert value["unprocessed_next_token_argmax_change_count"] == 0
        assert value["slot_distances"]["decoder_prefix"]["rel_l2"]["mean"] == 0.
