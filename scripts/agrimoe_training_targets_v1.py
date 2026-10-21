"""Answer-preserving Train collation and independent actual causal-target checks."""
from __future__ import annotations

from scripts.agrimoe_prefix_probe_protocol_v1 import require

INFERENCE_SENTINEL = "__INFERENCE_ONLY__"


def assert_original_answers(actual, expected):
    require(
        bool(expected)
        and all(
            isinstance(a, str) and a.strip() and INFERENCE_SENTINEL not in a
            for a in expected
        ),
        "Original training answers missing or inference-only",
    )
    require(tuple(actual) == tuple(expected), "Training answers changed before forward")


def training_batch(samples, collator):
    import torch
    from scripts.agrimoe_development_repair import sanitize_sample

    expected = tuple(s.answer for s in samples)
    assert_original_answers(expected, expected)
    clean = [sanitize_sample(s, format_question=True) for s in samples]
    batch = collator(clean)
    assert_original_answers(batch.answers, expected)
    require(
        batch.questions == tuple(s.question for s in clean),
        "Training question formatted more than once",
    )
    require(
        batch.stage2.sample_ids == tuple(s.stage2.sample_id for s in samples),
        "Training sample identity changed",
    )
    require(
        not bool(batch.stage2.concept_mask.any())
        and bool(torch.isfinite(batch.stage2.concept_targets).all())
        and bool((batch.stage2.concept_targets == 0).all()),
        "Ground-truth concepts in training conditioning",
    )
    return batch


def assert_causal_targets(labels, tokenizer, answers, maximum):
    import torch

    assert_original_answers(answers, answers)
    require(
        labels is not None and labels.ndim == 2 and len(labels) == len(answers),
        "Training causal label shape",
    )
    result = []
    for row, answer in zip(labels, answers):
        expected = tokenizer.encode(
            answer, add_special_tokens=False, truncation=True, max_length=maximum
        ) + [tokenizer.eos_token_id]
        positions = torch.nonzero(row != -100).flatten()
        require(
            len(positions) == len(expected) and bool((positions > 0).all()),
            "Training causal target positions",
        )
        require(
            torch.equal(
                positions,
                torch.arange(
                    int(positions[0]),
                    int(positions[0]) + len(expected),
                    device=positions.device,
                ),
            ),
            "Noncontiguous training causal targets",
        )
        observed = row[positions].tolist()
        require(
            observed == expected,
            "Actual packed labels differ from original Train answer",
        )
        result.append(observed)
    return result


def audit_receipts(records, pack, tokenizer, maximum=256):
    require(set(records) == {"control", "candidate"}, "Training receipt arms")
    expected = []
    require(
        len(pack["train"]) == len(pack["metadata"]["train"]) == 64, "Pinned Train count"
    )
    for sample, meta in zip(pack["train"], pack["metadata"]["train"]):
        assert_original_answers((sample.answer,), (sample.answer,))
        require(sample.stage2.sample_id == meta["sample_id"], "Pinned Train identity")
        expected.append(
            {
                "sample_id": meta["sample_id"],
                "answer_token_ids": tokenizer.encode(
                    sample.answer,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=maximum,
                )
                + [tokenizer.eos_token_id],
            }
        )
    for arm in records:
        require(
            records[arm] == expected * 8,
            "Actual causal-target receipts differ from pinned Train",
        )
