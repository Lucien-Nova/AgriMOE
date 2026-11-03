import pytest
from test_short_sft_plan_v1 import pool

from scripts import agrimoe_content_replay_plan_v1 as p
from scripts import agrimoe_short_sft_plan_v1 as old


def test_real_metadata_only_sampling_has_fixed_counts_and_common_cddm_replay():
    samples = pool()
    plans = p.preflight(samples)
    assert plans["control"] == old.schedule(samples, p.SEED)
    assert plans == p.preflight(samples)
    for arm, batches in plans.items():
        flat = [i for b in batches for i in b]
        assert len(flat) == len(set(flat)) == 4096
        counts = old.exposure_counts(samples, batches)
        assert sum(v for k, v in counts.items() if k.startswith("cddm")) == 2048
        for task, quota in enumerate(p.QUOTAS[arm]):
            assert counts[f"plantexpertvqa::{task}"] == 128 * quota
    for a, b in zip(plans["control"], plans["candidate"]):

        def get(values):
            return {i for i in values if samples[i].stage2.sample_id.startswith("cddm::")}

        assert get(a) == get(b)


@pytest.mark.parametrize("mutation", ["arm", "seed", "missing", "duplicate", "task", "source"])
def test_unsupported_streams_fail_closed(mutation):
    samples = pool()
    arm = "candidate"
    seed = p.SEED
    if mutation == "arm":
        arm = "weighted"
    elif mutation == "seed":
        seed = 20261053
    elif mutation == "missing":
        samples = samples[:100]
    elif mutation == "duplicate":
        samples[-1] = samples[0]
    elif mutation == "task":
        samples[0].stage2.semantics.task_id = True
    else:
        samples[0].stage2.sample_id = "native::fixture"
    with pytest.raises(ValueError):
        p.schedule(samples, arm, seed)
