import copy
import json
import sys
from collections import Counter

import pytest

from scripts import agrimoe_deterministic_update_v1 as deterministic
from scripts import agrimoe_lora_balance_v1 as prior
from scripts import agrimoe_lora_balance_v2 as balance
from scripts import agrimoe_lora_scale_data_v1 as data
from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import run_agrimoe_lora_scale_v1 as controller
from scripts import train_agrimoe_lora_scale_v1 as worker


@pytest.fixture
def config():
    c = worker.d.read(balance.ROOT / "configs/development" / (balance.TRIAL + ".json"))
    c.update(
        execution_enabled=True,
        source_tree_sha256="a" * 64,
        prepared_data={"path": "/tmp/synthetic-balance-v2", "sha256": "b" * 64},
    )
    return c


@pytest.mark.parametrize(
    "field",
    [
        "identity",
        "schema",
        "ratio",
        "batch",
        "gpu",
        "budget",
        "lr",
        "gate",
        "test",
        "enabled",
        "audit",
    ],
)
def test_v2_registration_refuses_science_scope_resource_drift(config, field):
    assert worker.validate(config, True) == balance.ROOT / config["output_dir"]
    assert worker.registered_gpus(config) == balance.GPU_UUIDS
    if field == "identity":
        config["experiment_id"] = prior.TRIAL
    elif field == "schema":
        config["schema"] = prior.SCHEMA
    elif field == "ratio":
        config["sampling"]["candidate"]["cddm"] += 1
    elif field == "batch":
        config["sampling"]["candidate_full_batch"]["cddm"] = 16
    elif field == "gpu":
        config["resource"]["gpu_uuids"] = worker.GPU_UUIDS
    elif field == "budget":
        config["budget"]["additional_seeds"] = 1
    elif field == "lr":
        config["training"]["lr"] *= 2
    elif field == "gate":
        config["evaluation_gates"]["maximum_dataset_drop_vs_control"] = 0.1
    elif field == "test":
        config["scope"]["test_access"] = True
    elif field == "enabled":
        config["execution_enabled"] = False
    else:
        config["prior_balance_audit"]["sha256"] = "f" * 64
    with pytest.raises(ValueError):
        worker.validate(config, True)


@pytest.fixture(scope="module")
def schedule():
    records = [{"old_index": i, "source": "cddm", "task": i % 6} for i in range(11999)]
    records += [
        {"old_index": i + 11999, "source": "plantexpertvqa", "task": i % 6} for i in range(12000)
    ]
    expanded = records + [
        {"source": "plantexpertvqa", "task": t, "chunk": str(i // 100)}
        for t, count in data.proposal.TASK_COUNTS.items()
        for i in range(count)
    ]
    control = data.matched_plans(expanded, 23999)["control"]
    return records, control, balance.matched_plans(records, control)


def test_25_75_full_schedule_budget_task_proportions_and_all_old_rows(schedule):
    records, control, plans = schedule
    assert plans["control"] == control
    assert plans == balance.matched_plans(records, control)
    for arm, batches in plans.items():
        assert len(batches) == 2875
        assert list(map(len, batches)) == [32] * 2874 + [31]
        flat = [i for b in batches for i in b]
        assert len(flat) == 91999
        assert len(set(flat)) == 23999
        assert all(0 <= i < 23999 for i in flat)
        assert Counter(records[i]["source"] for i in flat) == balance.SAMPLING[arm]
    for batch in plans["candidate"][:-1]:
        assert Counter(records[i]["source"] for i in batch) == {"cddm": 8, "plantexpertvqa": 24}
    assert Counter(records[i]["source"] for i in plans["candidate"][-1]) == {
        "cddm": 8,
        "plantexpertvqa": 23,
    }
    for source in ["cddm", "plantexpertvqa"]:
        counts = {
            arm: Counter(
                records[i]["task"] for b in batches for i in b if records[i]["source"] == source
            )
            for arm, batches in plans.items()
        }
        a, b = counts["control"], counts["candidate"]
        assert set(a) == set(b)
        assert all(
            abs(b[t] - count * sum(b.values()) / sum(a.values())) < 1 for t, count in a.items()
        )
    # Existing 50:50 scheduling is still distinct and keeps its original budget.
    old = prior.matched_plans(records, control)
    assert old["candidate"] != plans["candidate"]
    assert (
        Counter(records[i]["source"] for b in old["candidate"] for i in b)
        == prior.SAMPLING["candidate"]
    )


@pytest.mark.parametrize("drift", ["pool", "index", "source", "batch"])
def test_v2_schedule_rejects_invalid_source_or_exposure_boundaries(schedule, drift):
    records, control, _ = copy.deepcopy(schedule)
    if drift == "pool":
        records.append({"source": "plantexpertvqa", "task": 0})
    elif drift == "index":
        control[0][0] = 23999
    elif drift == "source":
        control[0][0] = next(
            i for i, r in enumerate(records) if r["source"] != records[control[0][0]]["source"]
        )
    else:
        control[-1].pop()
    with pytest.raises(ValueError):
        balance.matched_plans(records, control)


def test_old_registration_gpu_bindings_remain_fixed():
    for filename in [
        "agrimoe_lora_dataset_balance_20261106_gpu01_v1.json",
        "agrimoe_lora_data_scale_20261105_gpu01_v1.json",
    ]:
        c = worker.d.read(balance.ROOT / "configs/development" / filename)
        worker.validate(c)
        assert worker.registered_gpus(c) == worker.GPU_UUIDS
        assert worker.registered_gpus(c) != balance.GPU_UUIDS


def test_v2_prepared_dispatch_rejects_drift(config, tmp_path):
    worker.d.write(tmp_path / "records.json", [])
    ready = {
        "status": "CPU_DATA_CONTRACT_PASS",
        "experiment_id": balance.TRIAL,
        "sampling": balance.SAMPLING,
        "evidence": {},
    }
    worker.d.write(tmp_path / "ready.json", ready)
    config["prepared_data"] = {
        "path": str(tmp_path / "ready.json"),
        "sha256": worker.d.digest(tmp_path / "ready.json"),
    }
    with pytest.raises(ValueError, match="Complete prepared"):
        data.prepared(config)


def test_real_controller_exports_gpu56_and_records_actual_device_receipts(
    config, tmp_path, monkeypatch
):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with deterministic.strict_determinism():
        snapshot = evidence.execution_snapshot()
    root, fixtures, expected = tmp_path / "run", tmp_path / "fixtures", tmp_path / "expected"
    expected.mkdir()
    worker.d.write(expected / "generation_inputs.json", [])
    for arm in data.ARMS:
        out = fixtures / arm
        out.mkdir(parents=True)
        values = {
            "setup.json": {"initial_full": "same"},
            "baseline_predictions.json": [],
            "baseline_inputs.json": [],
            "baseline_runtime.json": {
                "before_model": "same",
                "after_model": "same",
                "before_controls": {},
                "after_controls": {},
                "before_execution": snapshot,
                "after_execution": snapshot,
            },
        }
        for n, v in values.items():
            worker.d.write(out / n, v)
        worker.seal_directory(out, "baseline_seal.json", list(controller.BASELINE_FILES))
    path = tmp_path / "config.json"
    worker.d.write(path, config)
    monkeypatch.setattr(worker, "validate", lambda c, ready=False: root)
    monkeypatch.setattr(controller, "preflight", lambda c, p: ({"fixture": True}, expected))
    monkeypatch.setattr(controller, "audit", lambda c, p: {"fixture_audit": True})
    code = """
import hashlib,json,os,shutil,sys,time
from pathlib import Path
out,fixture=Path(sys.argv[1]),Path(sys.argv[2])
for p in fixture.iterdir():shutil.copyfile(p,out/p.name)
(out/'observed_gpu.json').write_text(json.dumps(os.environ['CUDA_VISIBLE_DEVICES']))
while not (out.parent/'baseline_barrier.json').exists():time.sleep(.01)
(out/'measurement_seal.json').write_text(json.dumps({'observed_gpu.json':hashlib.sha256((out/'observed_gpu.json').read_bytes()).hexdigest()}))
"""
    monkeypatch.setattr(
        controller,
        "worker_command",
        lambda p, sha, arm: [sys.executable, "-c", code, str(root / arm), str(fixtures / arm)],
    )
    assert controller.run(config, path) == {"fixture_audit": True}
    for arm in data.ARMS:
        assert json.loads((root / arm / "observed_gpu.json").read_text()) == balance.GPU_UUIDS[arm]
        receipt = worker.d.read(root / arm / "completion_receipt.json")
        assert receipt["exit_code"] == 0 and receipt["launcher_succeeded"]
        assert receipt["gpu_uuid"] == balance.GPU_UUIDS[arm]
