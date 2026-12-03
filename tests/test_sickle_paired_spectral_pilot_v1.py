from collections import Counter

from scripts.run_sickle_paired_spectral_pilot_v1 import BATCH, STEPS, balanced_schedule


def test_paired_arms_share_the_balanced_schedule():
    tasks = ["crop", "transplant"] * 120
    order = balanced_schedule(tasks)
    assert order == balanced_schedule(tasks)
    assert len(order) == STEPS
    assert sum(map(len, order)) == STEPS * BATCH
    assert all(Counter(tasks[i] for i in batch) == {"crop": 4, "transplant": 4} for batch in order)
    assert {i for batch in order for i in batch} == set(range(len(tasks)))
