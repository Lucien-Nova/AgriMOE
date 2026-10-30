from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import train_agrimoe_task_weighted_sft_v1 as s
from scripts.agrimoe_mean_residual_protocol_v1 import EXTRA_NAME

CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs/development/agrimoe_task_weighted_sft_20261030_v1.json"
)


def samples(per_task=2000):
    return [
        SimpleNamespace(
            stage2=SimpleNamespace(
                sample_id=f"{source}::{task}::{i}", semantics=SimpleNamespace(task_id=task)
            ),
            answer="private Train answer",
        )
        for source in ["cddm", "plantexpertvqa"]
        for task in range(6)
        for i in range(per_task - int(source == "cddm" and task == 4))
    ]


@pytest.mark.parametrize("arm", s.ARMS)
def test_exact_updates_unique_exposures_and_seeded_order(arm):
    train = samples()
    plan = s.schedule(train, arm)
    order = [i for batch in plan for i in batch]
    assert len(plan) == 256 and all(len(batch) == 32 for batch in plan)
    assert len(order) == len(set(order)) == 8192
    assert plan == s.schedule(train, arm)
    assert plan != s.schedule(train, arm, seed=20261054)
    for row in train:
        row.answer = "changed labels must not change sampling"
    assert plan == s.schedule(train, arm)


def test_weighted_arm_has_exact_cddm_replay_and_task_quotas():
    train = samples()
    for batch in s.schedule(train, "weighted"):
        counts = Counter(s.sample_key(train[i]) for i in batch)
        assert sum(n for (source, _), n in counts.items() if source == "cddm") == 8
        assert [counts[("plantexpertvqa", i)] for i in range(6)] == [2, 6, 2, 6, 2, 6]


@pytest.mark.parametrize("problem", ["test_source", "task_id", "insufficient", "bad_arm"])
def test_sampler_rejects_invalid_data_or_budget(problem):
    train = samples(10)
    arm = "weighted"
    if problem == "test_source":
        train[0].stage2.sample_id = "external_test::not_allowed"
    elif problem == "task_id":
        train[0].stage2.semantics.task_id = 8
    elif problem == "bad_arm":
        arm = "unregistered"
    with pytest.raises(ValueError):
        s.schedule(train, arm)


@pytest.mark.parametrize("mutation", ["updates", "lr", "scope", "generation", "sampling", "path"])
def test_registration_fixes_single_factor_and_stays_closed(mutation):
    c = s.d.read(CONFIG)
    s.validate(c)
    c.update(execution_enabled=False, approved_by_user=False, authorization_reference=None)
    with pytest.raises(ValueError, match="not authorized"):
        s.validate(c, True)
    if mutation == "updates":
        c["training"]["updates_per_arm"] = 512
    elif mutation == "lr":
        c["training"]["residual_lr"] = 1e-2
    elif mutation == "scope":
        c["scope"]["test_access"] = True
    elif mutation == "generation":
        c["generation"]["min_new_tokens"] = 2
    elif mutation == "sampling":
        c["sampling"]["weighted_plant_task_quotas"][0] = 1
    else:
        c["output_dir"] = "../overwrite"
    with pytest.raises(ValueError):
        s.validate(c)


def test_both_continuation_arms_use_same_residual_and_optimizer_groups():
    model = nn.Module()
    model.bridge = nn.Linear(2, 2, bias=False)
    model.lora = nn.Linear(2, 2, bias=False)
    model.frozen = nn.Linear(2, 2, bias=False)
    model.cached_visual_prefix_residual = nn.Module()
    model.cached_visual_prefix_residual.projection = nn.Linear(2, 2, bias=False)
    bank = {n: v.detach().clone() for n, v in model.state_dict().items()}
    roles = {"bridge": ["bridge.weight"], "lora": ["lora.weight"]}
    whitelists = []
    initial_fingerprints = []
    final_fingerprints = []
    for arm in s.ARMS:
        s.d.restore_bank(model, bank)
        names = s.training._active_names(model, roles, "candidate", bank)
        whitelists.append(names)
        from scripts.agrimoe_accumulated_step_v1 import AccumulatedStepAudit
        from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint

        initial_fingerprints.append(fingerprint(model.state_dict()))
        assert {n for n, p in model.named_parameters() if p.requires_grad} == set(names)
        assert not model.frozen.weight.requires_grad
        groups = s.optimizer_groups(names)
        assert groups[1]["names"] == [EXTRA_NAME] and groups[1]["lr"] == 1e-3
        assert groups[0]["lr"] == 1e-5
        params = dict(model.named_parameters())
        optimizer = torch.optim.AdamW(
            [{"params": [params[n] for n in group["names"]], "lr": group["lr"]} for group in groups]
        )
        stepper = AccumulatedStepAudit(model, optimizer, names)
        for _ in range(2):

            def losses():
                for _ in range(4):
                    yield (sum(params[n].sum() for n in names) - 3).square()

            report = stepper.step(losses, micro_count=4)
        assert report["optimizer_parameter_steps"] == dict.fromkeys(names, 2)
        assert torch.equal(model.frozen.weight, bank["frozen.weight"])
        assert all(not torch.equal(params[n], bank[n]) for n in names)
        final_fingerprints.append(fingerprint(model.state_dict()))
    assert initial_fingerprints[0] == initial_fingerprints[1]
    assert final_fingerprints[0] == final_fingerprints[1] != initial_fingerprints[0]
    assert whitelists[0] == whitelists[1] == ["bridge.weight", "lora.weight", EXTRA_NAME]


def trace(plans, dev_count=2):
    rows = [
        {
            "kind": "gen",
            "arm": "baseline",
            "condition": "correct",
            "position": i,
            "stage2": 1,
            "lm": 2,
        }
        for i in range(dev_count)
    ]
    for arm in s.ARMS:
        rows.extend(
            {
                "kind": "train",
                "arm": arm,
                "condition": "correct",
                "position": i,
                "stage2": 1,
                "lm": 1,
            }
            for i in range(sum(map(len, plans[arm])))
        )
        rows.extend(
            {"kind": "gen", "arm": arm, "condition": "correct", "position": i, "stage2": 1, "lm": 2}
            for i in range(dev_count)
        )
    return rows


def test_trace_accounts_baseline_and_matched_training_arms():
    plans = {arm: [[0, 1], [2, 3]] for arm in s.ARMS}
    result = s.trace_budget(trace(plans), plans, 2)
    assert result == {
        "stage2_forwards": 14,
        "training_lm_forwards": 8,
        "backward_calls": 8,
        "generation_requests": 6,
        "generation_lm_forwards": 12,
    }


@pytest.mark.parametrize("mutation", ["count", "order", "kind", "condition", "lm"])
def test_trace_rejects_unregistered_work(mutation):
    plans = {arm: [[0, 1]] for arm in s.ARMS}
    rows = trace(plans)
    if mutation == "count":
        rows.pop()
    elif mutation == "order":
        rows[0], rows[-1] = rows[-1], rows[0]
    else:
        rows[0][mutation] = {"kind": "train", "condition": "wrong_visual", "lm": 97}[mutation]
    with pytest.raises(ValueError):
        s.trace_budget(rows, plans, 2)


def metrics(plant, cddm, short):
    return {
        "primary": {
            "dataset": {"plantexpertvqa": plant},
            "macro_dataset_task": (plant + cddm) / 2,
            "answer_mode": {"short": short},
            "dataset_task": {"cddm::0": cddm},
        }
    }


def test_pilot_checks_require_gain_against_both_initial_and_uniform():
    values = {
        "baseline": metrics(0.3, 0.7, 0.5),
        "uniform": metrics(0.32, 0.7, 0.52),
        "weighted": metrics(0.35, 0.7, 0.55),
    }
    assert all(all(v.values()) for v in s.checks(values).values())
    values["uniform"] = metrics(0.36, 0.7, 0.56)
    assert not s.checks(values)["uniform"]["plant_primary_gain_ge_02"]
    assert not s.checks(values)["uniform"]["plant_short_not_lower"]
    values["weighted"] = metrics(0.5, 0.6, 0.6)
    assert not s.checks(values)["baseline"]["cddm_no_task_drop_over_02"]


def test_failed_receipt_blocks_assets_or_scoring(tmp_path, monkeypatch):
    c = s.d.read(CONFIG)
    monkeypatch.setattr(s, "validate", lambda *a: tmp_path)
    s.d.write(tmp_path / "failure.json", {"synthetic": True})
    monkeypatch.setattr(s, "inputs", lambda *a: pytest.fail("Assets opened before receipt gate"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="Failed SFT"):
        s.audit(c, tmp_path / "config.json", tmp_path)
