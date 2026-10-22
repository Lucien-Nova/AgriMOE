"""Registered deterministic Train-only epoch shuffles, paired across arms."""
from __future__ import annotations

import random
from scripts.agrimoe_prefix_probe_protocol_v1 import require
from scripts.agrimoe_training_targets_v1 import assert_original_answers


def training_order(seed):
    require(
        type(seed) is int and seed in (20261032, 20261033, 20261034, 20261035), "Unregistered shuffle seed"
    )
    rng = random.Random(seed)
    stream = []
    for _ in range(8):
        epoch = list(range(64))
        rng.shuffle(epoch)
        stream.extend(epoch)
    return stream


def audit_targets(records, order, pack, tokenizer, seed):
    require(set(records) == {"control", "candidate"}, "Target receipt arms")
    # Independent reconstruction from the frozen algorithm and original Train pack.
    generator = random.Random(seed)
    expected_order = []
    for _ in range(8):
        values = list(range(64))
        generator.shuffle(values)
        expected_order.extend(values)
    require(
        order == expected_order and len(order) == 512, "Recorded Train shuffle differs"
    )
    require(len(pack["train"]) == len(pack["metadata"]["train"]) == 64, "Train count")
    expected = []
    for index in expected_order:
        sample, meta = pack["train"][index], pack["metadata"]["train"][index]
        assert_original_answers((sample.answer,), (sample.answer,))
        require(sample.stage2.sample_id == meta["sample_id"], "Pinned Train identity")
        ids = tokenizer.encode(
            sample.answer, add_special_tokens=False, truncation=True, max_length=256
        ) + [tokenizer.eos_token_id]
        expected.append({"sample_id": meta["sample_id"], "answer_token_ids": ids})
    for arm in records:
        require(
            records[arm] == expected,
            "Shuffled actual causal targets differ from original Train",
        )
