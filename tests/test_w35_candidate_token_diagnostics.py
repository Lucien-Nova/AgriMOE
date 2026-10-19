import inspect
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from scripts.w35_candidate_token_diagnostics import (
    case_variants,
    score_variants,
    select_index,
    split_token_scores,
    validate_replay,
)


def test_fixed_case_variants():
    assert case_variants("no") == {"canonical": "no", "initial_upper": "No", "upper": "NO"}
    assert case_variants("there is no water")["initial_upper"] == "There is no water"
    assert len(set(case_variants("50%-60%").values())) == 1


@pytest.mark.parametrize("value", ["", " yes", "yes "])
def test_invalid_candidates(value):
    with pytest.raises(ValueError):
        case_variants(value)


@pytest.mark.parametrize("count", [1, 2, 8])
def test_exact_loss_reconstruction_and_eos_position(count):
    torch.manual_seed(12)
    labels = torch.tensor([[-100] * 3 + [1] * count + [4] + [-100]])
    logits = torch.randn(1, labels.shape[1], 5)
    result = split_token_scores(logits, labels, 4)
    loss = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, 5),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="none",
    )
    assert result["with_eos_mean"] == float(-loss.sum() / (count + 1))
    assert result["content_token_count"] == count
    assert result["content_contribution"] + result["eos_contribution"] == pytest.approx(
        result["with_eos_mean"], abs=1e-6
    )
    assert result["content_sum"] == sum(result["token_logps"][:-1])
    assert result["first_token"] == result["token_logps"][0]
    assert result["eos_only"] == result["token_logps"][-1]
    assert result["eos_token_weight"] == 1 / (count + 1)


@pytest.mark.parametrize("ids", [[-100, 1, 2], [-100, 4], [-100, 4, 4], [-100, 1, -100, 4]])
def test_reject_malformed_answer(ids):
    with pytest.raises(ValueError):
        split_token_scores(torch.zeros(1, len(ids), 5), torch.tensor([ids]), 4)


def test_tie_rule_and_replay_fail_closed():
    rows = [{"with_eos_mean": -1.0}, {"with_eos_mean": -1.0}]
    assert select_index(rows, "with_eos_mean") == 0
    assert validate_replay(rows, [-1.0, -1.0], 1e-4) == 0
    with pytest.raises(ValueError):
        validate_replay(rows, [-1.1, -1.0], 1e-4)
    with pytest.raises(ValueError):
        validate_replay(rows, [-1.000001, -1.0], 1e-4)


def test_no_gold_in_scoring_interface():
    assert list(inspect.signature(score_variants).parameters) == ["model", "batch", "canonical"]


def test_scoring_retains_route_and_reuses_identical_surfaces():
    calls = {"visual": 0, "language": 0, "route": 0, "active": False}

    def stage2(stage):
        calls["visual"] += 1
        return {"predictions": {"pooled_query": torch.zeros(1, 1)}}

    @contextmanager
    def route(*args, **kwargs):
        assert set(kwargs) == {"decoder_visual_summary", "decoder_expert_features"}
        calls["route"] += 1
        calls["active"] = True
        yield
        calls["active"] = False

    def language(**kwargs):
        assert calls["active"] and kwargs["use_cache"] is False
        calls["language"] += 1
        return SimpleNamespace(logits=torch.zeros(1, 3, 5))

    model = SimpleNamespace(
        _normalize_candidate_answers=lambda batch, values: values,
        stage2_model=stage2,
        _prepare_visual_prefix=lambda predictions: (torch.zeros(1, 1), torch.ones(1, 1)),
        _language_inputs=lambda *args: (
            torch.zeros(1, 3, 5),
            torch.ones(1, 3),
            torch.tensor([[-100, 1, 4]]),
        ),
        moe_controller=SimpleNamespace(route=route),
        _decoder_visual_summary=lambda *args: None,
        _decoder_expert_features=lambda *args: None,
        language_model=language,
        tokenizer=SimpleNamespace(
            eos_token_id=4,
            encode=lambda *args, **kwargs: [1],
            convert_ids_to_tokens=lambda ids: [str(i) for i in ids],
        ),
    )
    batch = SimpleNamespace(
        questions=("question",),
        answers=("",),
        stage2=SimpleNamespace(concept_mask=torch.zeros(1, dtype=torch.bool)),
    )
    result = score_variants(model, batch, ("no", "50%-60%"))
    assert calls == {"visual": 1, "language": 4, "route": 4, "active": False}
    assert result["reused_surface_scores"] == 2
    assert result["stage2_forwards"] == 1 and result["language_forwards"] == 4
    batch.answers = ("gold",)
    with pytest.raises(ValueError):
        score_variants(model, batch, ("no",))


def test_report_all_registered_variants_preserves_other_predictions(tmp_path, monkeypatch):
    from scripts import diagnose_w35_candidate_tokens as runner
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts.w35_candidate_token_diagnostics import CASINGS, SCORES

    rows = [
        {
            "sample_id": str(i),
            "prediction": "no",
            "reference": "yes",
            "answer_mode": "short",
            "candidate_group": "synthetic",
        }
        for i in range(4867)
    ]
    path = tmp_path / "baseline.json"
    primary = {"macro_dataset_task": 0.1}
    path.write_text(json.dumps({"composite_predictions": rows, "metrics": {"primary": primary}}))
    monkeypatch.setattr(common, "grouped_metrics", lambda rows: {"primary": primary})
    entry = {
        "canonical": "no",
        "token_ids": [1, 4],
        "content_token_count": 1,
        "content_contribution": -0.5,
        "eos_contribution": -0.5,
        **{key: -1.0 for key in SCORES},
    }
    details = [
        {
            "sample_id": str(i),
            "variants": {c: [entry] for c in CASINGS},
            "stage2_forwards": 1,
            "language_forwards": 3,
            "canonical_replay_max_abs_error": 0.0,
        }
        for i in range(1018)
    ]
    runner.summarize(
        {"baseline": {"path": str(path), "sha256": runner.sha256(path)}},
        details,
        rows[:1018],
        tmp_path,
    )
    report = json.loads((tmp_path / "result.json").read_text())
    assert len(report["variants"]) == 15
    assert len(list(tmp_path.glob("predictions_*.jsonl"))) == 15
    assert "canonical/content_mean" in (tmp_path / "report.md").read_text()
    saved = [
        json.loads(v)
        for v in (tmp_path / "predictions_upper_first_token.jsonl").read_text().splitlines()
    ]
    assert saved == rows
