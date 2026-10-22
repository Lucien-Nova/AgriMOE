"""Train-only paired visual interventions and original-target receipts."""
from __future__ import annotations

import random
from scripts.agrimoe_prefix_probe_protocol_v1 import require


def training_order(seed):
    require(type(seed) is int and seed in (20261024, 20261025, 20261026), "Seed")
    rng, stream = random.Random(seed), []
    for _ in range(8):
        epoch = list(range(64))
        rng.shuffle(epoch)
        stream.extend(epoch)
    return stream


def donor_indices(metadata):
    require(len(metadata) == 64, "Train metadata count")
    donors = []
    for row in metadata:
        eligible = [i for i, m in enumerate(metadata)
                    if m['source'] == row['source'] and m['entity'] != row['entity']]
        require(bool(eligible), "No different-entity Train donor")
        donors.append(min(eligible, key=lambda i: metadata[i]['sample_id']))
    return donors


def collate_condition(pack, index, condition, donors, collator, transform):
    import torch
    from scripts.agrimoe_training_targets_v1 import training_batch
    require(condition in ('correct', 'wrong_visual'), "Train condition")
    sample = pack['train'][index]
    donor = index if condition == 'correct' else donors[index]
    if condition == 'wrong_visual':
        sample = transform(sample, condition, source=pack['train'][donor])
    batch = training_batch([sample], collator)
    # Assert the actual collated payload, not just the intended donor metadata.
    expected = pack['train'][donor].stage2.visual_tokens
    require(torch.equal(batch.stage2.visual_tokens[0], expected), "Collated visual differs")
    row = pack['metadata']['train'][index]
    source = pack['metadata']['train'][donor]
    return batch, {'sample_id': row['sample_id'], 'condition': condition,
                   'donor_sample_id': source['sample_id'],
                   'visual_sha256': source['visual_sha256']}


def audit_targets(records, order, pack, tokenizer, seed):
    from scripts.agrimoe_training_targets_v1 import assert_original_answers
    # Rebuild independently of the runtime order helper.
    rng, expected_order = random.Random(seed), []
    for _ in range(8):
        epoch = list(range(64))
        rng.shuffle(epoch)
        expected_order.extend(epoch)
    require(order == expected_order and len(order) == 512, "Recorded Train order")
    require(set(records) == {'control', 'candidate', 'candidate_wrong'}, "Target arms")
    expected = []
    for i in expected_order:
        sample, meta = pack['train'][i], pack['metadata']['train'][i]
        assert_original_answers((sample.answer,), (sample.answer,))
        require(sample.stage2.sample_id == meta['sample_id'], "Train identity")
        ids = tokenizer.encode(sample.answer, add_special_tokens=False,
                               truncation=True, max_length=256) + [tokenizer.eos_token_id]
        expected.append({'sample_id': meta['sample_id'], 'answer_token_ids': ids})
    require(all(rows == expected for rows in records.values()), "Actual original targets differ")


def audit_visuals(records, order, metadata):
    require(set(records) == {'control', 'candidate', 'candidate_wrong'}, "Visual arms")
    # Independently derive the donor selection from pinned Train metadata.
    for arm, condition in (('control', 'correct'), ('candidate', 'correct'),
                           ('candidate_wrong', 'wrong_visual')):
        expected = []
        for index in order:
            row = metadata[index]
            donor = row
            if condition == 'wrong_visual':
                donor = sorted((m for m in metadata if m['source'] == row['source']
                                and m['entity'] != row['entity']),
                               key=lambda m: m['sample_id'])[0]
            expected.append({'sample_id': row['sample_id'], 'condition': condition,
                             'donor_sample_id': donor['sample_id'],
                             'visual_sha256': donor['visual_sha256']})
        require(records[arm] == expected, "Visual intervention identity differs")
