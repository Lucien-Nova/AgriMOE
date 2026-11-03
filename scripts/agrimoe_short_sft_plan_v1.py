"""Metadata-only common Train schedule for the proposed update-scope comparison."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

UPDATES = 128
PLANT_QUOTAS = (2, 4, 4, 2, 2, 2)
SEEDS = (20261052, 20261053, 20261054)


def schedule(samples, seed):
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Fixed formal seed required")
    rng = random.Random(seed)
    pools = defaultdict(list)
    identities = set()
    for index, sample in enumerate(samples):
        sid = str(sample.stage2.sample_id)
        source = sid.split("::", 1)[0]
        task = sample.stage2.semantics.task_id
        if (
            source not in ("cddm", "plantexpertvqa")
            or type(task) is not int
            or task not in range(6)
        ):
            raise ValueError("Expected Train source/task metadata")
        if sid in identities:
            raise ValueError("Duplicate Train identity")
        identities.add(sid)
        pools[(source, task if source == "plantexpertvqa" else -1)].append(index)
    quota = {("cddm", -1): 16}
    quota.update({("plantexpertvqa", task): count for task, count in enumerate(PLANT_QUOTAS)})
    for key, count in quota.items():
        if len(pools[key]) < count * UPDATES:
            raise ValueError("Insufficient unique Train pool")
        rng.shuffle(pools[key])
    batches = []
    for step in range(UPDATES):
        batch = [
            index
            for key, count in quota.items()
            for index in pools[key][step * count : (step + 1) * count]
        ]
        rng.shuffle(batch)
        batches.append(batch)
    return batches


def exposure_counts(samples, batches):
    return dict(
        sorted(
            Counter(
                f"{str(samples[i].stage2.sample_id).split('::', 1)[0]}::"
                f"{samples[i].stage2.semantics.task_id}"
                for batch in batches
                for i in batch
            ).items()
        )
    )
