from types import SimpleNamespace
import pytest
from scripts.evaluate_agrimoe_contract_repairs_v1 import eligible, compare, validate_checkpoint_keys


def test_selection_uses_contract_not_answers():
    class Tokenizer:
        def encode(self, value, **kwargs): return [1] if value != "AA" else [1,2]
    samples=[SimpleNamespace(answer_mode="choice",valid_letters=("A","B")),
             SimpleNamespace(answer_mode="multi_choice",valid_letters=("A","B")),
             SimpleNamespace(answer_mode="choice",valid_letters=("AA","B"))]
    assert eligible(samples,Tokenizer()) == [0]


def test_metrics_and_pairing():
    before=[{"sample_id":"1","task":"D::task0","prediction":"A","reference":"B"},
            {"sample_id":"2","task":"D::task1","prediction":"rice","reference":"rice"}]
    after=[{**before[0],"prediction":"B"},before[1]]
    result=compare(before,after)
    assert result["before"]["micro_exact_match"] == .5
    assert result["after"]["macro_dataset_task_token_f1"] == 1
    assert result["paired_macro_token_f1"]["gain"] == .5
    with pytest.raises(ValueError,match="unpaired"):
        compare(before,list(reversed(after)))
    with pytest.raises(ValueError,match="task/reference"):
        compare(before,[{**after[0],"reference":"A"},after[1]])


def test_checkpoint_requires_exact_training_keys():
    audit = {"trainable_names": {"bridge": ["a"], "moe": ["b"]}}
    validate_checkpoint_keys({"a": 1, "b": 2}, audit)
    for invalid in ({"a": 1}, {"a": 1, "b": 2, "c": 3}):
        with pytest.raises(ValueError, match="parameter set"):
            validate_checkpoint_keys(invalid, audit)
