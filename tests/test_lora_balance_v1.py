import copy
from collections import Counter

import pytest

from scripts import agrimoe_lora_balance_v1 as balance
from scripts import agrimoe_lora_scale_data_v1 as data
from scripts import train_agrimoe_lora_scale_v1 as worker


@pytest.fixture
def config():
    c = worker.d.read(
        balance.ROOT / "configs/development/agrimoe_lora_dataset_balance_20261106_gpu01_v1.json"
    )
    c.update(
        execution_enabled=True,
        source_tree_sha256="a" * 64,
        prepared_data={"path": "/tmp/synthetic-balance-ready", "sha256": "b" * 64},
    )
    return c


@pytest.mark.parametrize(
    "field",
    [
        "schema",
        "pool",
        "ratio",
        "task_gate",
        "generation",
        "lr",
        "scope",
        "budget",
        "gpu",
        "enabled",
        "parent",
        "source",
    ],
)
def test_registration_dispatch_and_drift_rejection(config, field):
    assert worker.validate(config, True) == balance.ROOT / config["output_dir"]
    if field == "schema":
        config["schema"] = "agrimoe.lora_scale_run.v1"
    elif field == "pool":
        config["sampling"]["pool"] = "expanded pool"
    elif field == "ratio":
        config["sampling"]["candidate"]["cddm"] -= 1
    elif field == "task_gate":
        config["evaluation_gates"]["maximum_any_task_drop_vs_baseline_and_control"] = 1.0
    elif field == "generation":
        config["generation"]["min_new_tokens"] = 2
    elif field == "lr":
        config["training"]["lr"] *= 2
    elif field == "scope":
        config["scope"]["test_access"] = True
    elif field == "budget":
        config["budget"]["automatic_retries"] = 1
    elif field == "gpu":
        config["resource"]["gpu_uuids"]["candidate"] = worker.GPU_UUIDS["control"]
    elif field == "enabled":
        config["execution_enabled"] = False
    elif field == "parent":
        config["checkpoint"]["sha256"] = "f" * 64
    else:
        config["source_registration"]["sha256"] = "f" * 64
    with pytest.raises((ValueError, KeyError)):
        worker.validate(config, True)


@pytest.fixture(scope="module")
def schedule():
    records = [{"old_index": i, "source": "cddm", "task": i % 6} for i in range(11999)]
    records += [
        {"old_index": 11999 + i, "source": "plantexpertvqa", "task": i % 6} for i in range(12000)
    ]
    expanded = records + [
        {"source": "plantexpertvqa", "task": task, "chunk": str(i // 100)}
        for task, count in data.proposal.TASK_COUNTS.items()
        for i in range(count)
    ]
    control = data.matched_plans(expanded, 23999)["control"]
    return records, control, balance.matched_plans(records, control)


def test_full_source_balance_preserves_old_control_budget_and_task_mix(schedule):
    records, control, plans = schedule
    assert plans["control"] == control
    assert plans == balance.matched_plans(records, control)
    for arm, batches in plans.items():
        assert len(batches) == 2875
        assert list(map(len, batches)) == [32] * 2874 + [31]
        order = [i for b in batches for i in b]
        assert len(order) == 91999
        assert all(0 <= i < 23999 for i in order)
        assert Counter(records[i]["source"] for i in order) == balance.SAMPLING[arm]
    for b in plans["candidate"][:-1]:
        assert Counter(records[i]["source"] for i in b) == {"cddm": 16, "plantexpertvqa": 16}
    assert Counter(records[i]["source"] for i in plans["candidate"][-1]) == {
        "cddm": 16,
        "plantexpertvqa": 15,
    }
    for source in ["cddm", "plantexpertvqa"]:
        counts = {
            arm: Counter(
                records[i]["task"] for b in batches for i in b if records[i]["source"] == source
            )
            for arm, batches in plans.items()
        }
        target_total = sum(counts["candidate"].values())
        control_total = sum(counts["control"].values())
        assert set(counts["candidate"]) == set(counts["control"])
        assert all(
            abs(counts["candidate"][t] - v * target_total / control_total) < 1
            for t, v in counts["control"].items()
        )
        # The smaller balanced Plant stream still uses every original row of each task.
        used = {i for b in plans["candidate"] for i in b if records[i]["source"] == source}
        assert len(used) == (11999 if source == "cddm" else 12000)


@pytest.mark.parametrize("drift", ["expanded", "negative", "extra", "missing", "source"])
def test_schedule_rejects_expanded_or_malformed_old_pool(schedule, drift):
    records, control, _ = copy.deepcopy(schedule)
    if drift == "expanded":
        records.append({"source": "plantexpertvqa", "task": 1})
    elif drift == "negative":
        control[0][0] = -1
    elif drift == "extra":
        control[-1].append(0)
    elif drift == "missing":
        control.pop()
    else:
        records[0]["source"] = "unexpected"
    with pytest.raises(ValueError):
        balance.matched_plans(records, control)


def metrics():
    def primary(overall, cddm, plant, short):
        return {
            "primary": {
                "macro_dataset_task": overall,
                "micro": overall,
                "dataset": {"cddm": cddm, "plantexpertvqa": plant},
                "answer_mode": {"short": short},
                "dataset_task": {"cddm::0": cddm, "plantexpertvqa::1": short},
            }
        }

    return {
        "baseline": primary(0.57, 0.70, 0.44, 0.60),
        "control": primary(0.64, 0.69, 0.59, 0.69),
        "candidate": primary(0.65, 0.71, 0.59, 0.69),
    }


def test_balanced_gates_accept_small_task_tradeoff():
    m = metrics()
    m["candidate"]["primary"]["dataset_task"]["cddm::0"] = 0.665
    assert all(all(v.values()) for v in balance.checks(m).values())


@pytest.mark.parametrize(
    "drift", ["macro", "micro", "dataset", "short", "plant_gain", "cddm", "task"]
)
def test_balanced_gates_reject_regressions_without_changing_scorer(drift):
    m = metrics()
    candidate = m["candidate"]["primary"]
    if drift in ("macro", "micro"):
        candidate["macro_dataset_task" if drift == "macro" else "micro"] = 0.63
    elif drift == "dataset":
        candidate["dataset"]["plantexpertvqa"] = 0.56
    elif drift == "short":
        candidate["answer_mode"]["short"] = 0.66
    elif drift == "plant_gain":
        candidate["dataset"]["plantexpertvqa"] = 0.45
    elif drift == "cddm":
        candidate["dataset"]["cddm"] = 0.67
    else:
        candidate["dataset_task"]["cddm::0"] = 0.64
    assert not all(all(v.values()) for v in balance.checks(m).values())


def test_prepared_dispatch_and_evidence_drift_rejection(tmp_path, config, monkeypatch):
    files = {
        "records.json": [],
        "plans.json": {},
        "references.json": [],
        "generation_inputs.json": [],
        "chunk_hashes.json": {},
    }
    for n, value in files.items():
        worker.d.write(tmp_path / n, value)
    ready = {
        "status": "CPU_DATA_CONTRACT_PASS",
        "experiment_id": balance.TRIAL,
        "sampling": balance.SAMPLING,
        "evidence": {n: worker.d.digest(tmp_path / n) for n in files},
    }
    worker.d.write(tmp_path / "ready.json", ready)
    config["prepared_data"] = {
        "path": str(tmp_path / "ready.json"),
        "sha256": worker.d.digest(tmp_path / "ready.json"),
    }
    (tmp_path / "records.json").write_text("changed")
    with pytest.raises(ValueError, match="evidence drift"):
        data.prepared(config)
