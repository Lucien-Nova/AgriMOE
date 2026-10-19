import json
from types import SimpleNamespace

import pytest

from scripts import evaluate_agrimoe_contract_repairs_v1 as runner


@pytest.mark.parametrize("policy", ["stop", "report_not_applicable"])
def test_empty_candidates_never_trigger_reselection(monkeypatch, tmp_path, policy):
    from transformers import AutoTokenizer

    samples = [SimpleNamespace(answer_mode="short", valid_letters=(),
                               stage2=SimpleNamespace(sample_id=str(i))) for i in range(256)]
    monkeypatch.setattr(runner, "validate", lambda config: ({}, {"qwen": {"path": "unused"}}))
    monkeypatch.setattr(runner.source, "_load_selection", lambda config: ([], samples))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())
    out = tmp_path / "output"
    config = {"output_dir": str(out), "cohort_id_sha256": runner.identity(samples),
              "empty_choice_policy": policy}
    if policy == "stop":
        with pytest.raises(ValueError, match="no eligible choice"):
            runner.prepare(config)
        assert not out.exists()
    else:
        runner.prepare(config)
        prepared = json.loads((out / "prepare.json").read_text())
        assert prepared["choice_indices"] == []
        assert prepared["cohort_id_sha256"] == runner.identity(samples)
