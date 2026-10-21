from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    Stage2Sample,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.data.semantics import CONCEPT_FIELDS
from scripts import agrimoe_training_targets_v1 as contract
from scripts.diagnose_agrimoe_crop_signal_v1 import blind


def fixture():
    vocabulary = ConceptVocabulary(
        "synthetic",
        {k: ("crop_fixture",) if k == "crop" else () for k in CONCEPT_FIELDS},
    )
    sample = VisionLanguageSample(
        Stage2Sample(
            "fixture",
            torch.ones(1, 256),
            torch.zeros(1, dtype=torch.long),
            AgriculturalSemantics(task_id=0, crop=("crop_fixture",)),
        ),
        "Which crop is shown?",
        "supervised_answer_fixture",
        "short",
    )
    return sample, VisionLanguageCollator(vocabulary)


def tokenizer():
    return SimpleNamespace(
        eos_token_id=3, encode=lambda text, **kwargs: [2] if text == "a" else [4, 5]
    )


def test_reproduce_actual_historical_blind_and_answer_preserving_fix():
    sample, collator = fixture()
    old = collator(blind([sample]))
    assert old.answers == (contract.INFERENCE_SENTINEL,)
    with pytest.raises(ValueError, match="answers changed"):
        contract.assert_original_answers(old.answers, (sample.answer,))
    fixed = contract.training_batch([sample], collator)
    assert fixed.answers == (sample.answer,)
    assert (
        fixed.questions == old.questions
    )  # No change to inference-visible question formatting.
    assert torch.equal(fixed.stage2.concept_mask, old.stage2.concept_mask)
    assert torch.equal(fixed.stage2.concept_targets, old.stage2.concept_targets)
    assert (
        not fixed.stage2.concept_mask.any() and fixed.stage2.concept_targets.eq(0).all()
    )
    assert sample.stage2.semantics.crop == ("crop_fixture",)
    with pytest.raises(ValueError, match="inference-only"):
        contract.training_batch(blind([sample]), collator)


@pytest.mark.parametrize("mutation", ["answer", "identity", "concept", "question"])
def test_collator_tampering_rejected(mutation):
    sample, collator = fixture()

    def corrupt(samples):
        b = collator(samples)
        if mutation == "answer":
            return replace(b, answers=("changed_fixture",))
        if mutation == "identity":
            return replace(b, stage2=replace(b.stage2, sample_ids=("changed_fixture",)))
        if mutation == "question":
            return replace(b, questions=("changed_fixture",))
        return replace(
            b,
            stage2=replace(
                b.stage2, concept_targets=torch.ones_like(b.stage2.concept_targets)
            ),
        )

    with pytest.raises(ValueError):
        contract.training_batch([sample], corrupt)


def test_actual_causal_targets_eos_and_contiguity():
    good = torch.tensor([[-100, 2, 3]])
    assert contract.assert_causal_targets(good, tokenizer(), ("a",), 256) == [[2, 3]]
    for wrong in [
        torch.tensor([[-100, 4, 3]]),
        torch.tensor([[-100, 2, 4]]),
        torch.tensor([[2, 3, -100]]),
        torch.tensor([[-100, 2, -100, 3]]),
    ]:
        with pytest.raises(ValueError):
            contract.assert_causal_targets(wrong, tokenizer(), ("a",), 256)


def test_corrected_real_backward_and_persistent_optimizer_steps():
    from scripts import train_agrimoe_decoder_lora_v2 as runner
    from scripts.audit_agrimoe_decoder_lora_v1 import check_reports
    from scripts.train_agrimoe_mean_residual_v1 import Requests
    from test_decoder_lora_v1 import Model

    model = Model()
    model.tokenizer = tokenizer()
    model.max_answer_tokens = 256
    parent = {n: v.detach().clone() for n, v in model.state_dict().items()}
    roles = {
        "bridge": ["bridge.weight", "bridge.bias"],
        "lora": ["language_model.lora_adapter.weight"],
    }

    def batches(i):
        return SimpleNamespace(
            stage2=SimpleNamespace(
                value=torch.ones(1, 3, 4),
                task_ids=torch.ones(1, dtype=torch.long),
                sample_ids=(str(i),),
            ),
            questions=("q",),
            answers=("a",),
        )

    all_receipts = {}
    for arm in ("control", "candidate"):
        model.load_state_dict(parent)
        names = runner.active_names(model, roles, arm, parent)
        receipts = []
        with Requests(model) as observed:
            reports, states = runner.train_arm(
                model,
                names,
                batches,
                observed,
                arm,
                updates=128,
                device="cpu",
                expected_answers=["a"] * 64,
                receipts=receipts,
            )
        check_reports(reports, names, states, updates=128)
        assert len(receipts) == 512 and all(
            r["answer_token_ids"] == [2, 3] for r in receipts
        )
        all_receipts[arm] = receipts
        with pytest.raises(ValueError, match="answers changed"):
            runner.full_answer_loss(model, batches(0), ("different_fixture",), [])

    pack = {
        "train": [
            SimpleNamespace(answer="a", stage2=SimpleNamespace(sample_id=str(i)))
            for i in range(64)
        ],
        "metadata": {"train": [{"sample_id": str(i)} for i in range(64)]},
    }
    contract.audit_receipts(all_receipts, pack, tokenizer())


def test_independent_receipt_reconstruction_and_tamper():
    samples = [
        SimpleNamespace(answer="a", stage2=SimpleNamespace(sample_id=str(i)))
        for i in range(64)
    ]
    pack = {
        "train": samples,
        "metadata": {"train": [{"sample_id": str(i)} for i in range(64)]},
    }
    rows = [{"sample_id": str(i), "answer_token_ids": [2, 3]} for i in range(64)] * 8
    receipts = {"control": rows, "candidate": list(rows)}
    contract.audit_receipts(receipts, pack, tokenizer())
    receipts["candidate"][0] = {"sample_id": "0", "answer_token_ids": [4, 5, 3]}
    with pytest.raises(ValueError, match="pinned Train"):
        contract.audit_receipts(receipts, pack, tokenizer())


def test_v2_execution_disabled_and_metadata_only():
    from scripts import agrimoe_decoder_lora_protocol_v2 as p

    config = p.shared.read(
        p.shared.ROOT / "configs/development/agrimoe_decoder_lora_20261021_v2.json"
    )
    p.validate(config)
    with pytest.raises(ValueError, match="Not ready"):
        p.validate(config, True)
