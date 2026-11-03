from types import SimpleNamespace

import pytest

from scripts import agrimoe_short_sft_plan_v1 as p


class MetadataOnly:
    def __init__(self, source, task, index):
        self.stage2 = SimpleNamespace(
            sample_id=f"{source}::{task}::{index}", semantics=SimpleNamespace(task_id=task)
        )

    @property
    def answer(self):
        raise AssertionError("Sampling must not inspect answers")

    @property
    def question(self):
        raise AssertionError("Sampling must not inspect questions")


def pool():
    return [
        MetadataOnly(source, task, i)
        for source in ("cddm", "plantexpertvqa")
        for task in range(6)
        for i in range(600)
    ]


@pytest.mark.parametrize("seed", p.SEEDS)
def test_unique_common_stream_and_exact_replay_ratio(seed):
    samples = pool()
    batches = p.schedule(samples, seed)
    assert len(batches) == 128
    assert all(len(b) == 32 for b in batches)
    ids = [i for batch in batches for i in batch]
    assert len(ids) == len(set(ids)) == 4096
    counts = p.exposure_counts(samples, batches)
    assert sum(v for k, v in counts.items() if k.startswith("cddm")) == 2048
    assert counts["plantexpertvqa::1"] == counts["plantexpertvqa::2"] == 512
    assert all(counts[f"plantexpertvqa::{i}"] == 256 for i in (0, 3, 4, 5))
    assert p.schedule(samples, seed) == batches


def test_seed_changes_train_order():
    samples = pool()
    assert p.schedule(samples, p.SEEDS[0]) != p.schedule(samples, p.SEEDS[1])


@pytest.mark.parametrize("mutation", ["short_pool", "duplicate", "task", "source", "seed"])
def test_invalid_or_insufficient_metadata_fails(mutation):
    samples = pool()
    seed = p.SEEDS[0]
    if mutation == "short_pool":
        samples = samples[:100]
    elif mutation == "duplicate":
        samples[-1] = samples[0]
    elif mutation == "task":
        samples[0].stage2.semantics.task_id = True
    elif mutation == "source":
        samples[0].stage2.sample_id = "unknown::0"
    else:
        seed = 1
    with pytest.raises(ValueError):
        p.schedule(samples, seed)
