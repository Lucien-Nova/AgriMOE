"""Train metadata only: matched short-focused and generation-focused LoRA streams."""

from __future__ import annotations

import random
from collections import defaultdict

from scripts import agrimoe_short_sft_plan_v1 as previous

ARMS = ("control", "candidate")
UPDATES = 128
SEED = 20261052
QUOTAS = {"control": (2, 4, 4, 2, 2, 2), "candidate": (3, 2, 2, 3, 3, 3)}


def schedule(samples, arm, seed=SEED):
    if arm not in ARMS or type(seed) is not int or seed != SEED:
        raise ValueError("Fixed arm and seed required")
    rng = random.Random(seed)
    pools = defaultdict(list)
    ids = set()
    for i, sample in enumerate(samples):
        sid = str(sample.stage2.sample_id)
        source = sid.split("::", 1)[0]
        task = sample.stage2.semantics.task_id
        if (
            source not in ("cddm", "plantexpertvqa")
            or type(task) is not int
            or task not in range(6)
        ):
            raise ValueError("Train-only source/task metadata required")
        if sid in ids:
            raise ValueError("Duplicate Train identity")
        ids.add(sid)
        pools[(source, task if source == "plantexpertvqa" else -1)].append(i)
    quota = {("cddm", -1): 16}
    quota.update({("plantexpertvqa", task): count for task, count in enumerate(QUOTAS[arm])})
    # Identical pool shuffles keep CDDM rows and their per-update membership matched.
    for key, count in quota.items():
        if len(pools[key]) < count * UPDATES:
            raise ValueError("Insufficient unique Train pool")
        rng.shuffle(pools[key])
    batches = []
    for step in range(UPDATES):
        batch = [
            i for key, count in quota.items() for i in pools[key][step * count : (step + 1) * count]
        ]
        rng.shuffle(batch)
        batches.append(batch)
    return batches


def preflight(samples):
    plans = {arm: schedule(samples, arm) for arm in ARMS}
    if plans["control"] != previous.schedule(samples, SEED):
        raise ValueError("Control must reproduce the previous registered Train stream")
    for arm, batches in plans.items():
        flat = [i for batch in batches for i in batch]
        if len(batches) != UPDATES or any(len(b) != 32 for b in batches) or len(set(flat)) != 4096:
            raise ValueError("Fixed unique exposure/update budget")
    for control, candidate in zip(plans["control"], plans["candidate"]):

        def cddm(batch):
            return {i for i in batch if str(samples[i].stage2.sample_id).startswith("cddm::")}

        if cddm(control) != cddm(candidate):
            raise ValueError("CDDM per-update membership changed")
    return plans
