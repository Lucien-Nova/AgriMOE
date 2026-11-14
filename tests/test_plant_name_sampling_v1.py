import copy
import json
import sys
from collections import Counter

import pytest

from scripts import agrimoe_deterministic_update_v1 as deterministic
from scripts import agrimoe_plant_name_sampling_v1 as names
from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import run_agrimoe_lora_scale_v1 as controller
from scripts import train_agrimoe_lora_scale_v1 as worker


@pytest.fixture
def config():
    c = names.d.read(names.ROOT / "configs/development" / (names.TRIAL + ".json"))
    c.update(
        execution_enabled=True,
        source_tree_sha256="a" * 64,
        prepared_data={"path": "/tmp/name-synthetic", "sha256": "b" * 64},
    )
    return c


@pytest.mark.parametrize(
    "field",
    [
        "seed",
        "sampling",
        "budget",
        "training",
        "generation",
        "resource",
        "scope",
        "parent",
        "gate",
        "enabled",
        "visual",
    ],
)
def test_closed_registration_rejects_drift(config, field):
    worker.validate(config, True)
    assert worker.registered_gpus(config) == names.GPU_UUIDS
    if field == "seed":
        config["seed"] = names.ORDER_SEED
    elif field == "sampling":
        config[field]["order_seed"] += 1
    elif field == "budget":
        config[field]["optimizer_updates"] += 1
    elif field == "training":
        config[field]["roles"] = ["lora", "bridge"]
    elif field == "generation":
        config[field]["min_new_tokens"] = 2
    elif field == "resource":
        config[field]["require_no_compute_apps"] = False
    elif field == "scope":
        config[field]["test_access"] = True
    elif field == "parent":
        config["continuation_parent"]["sha256"] = "f" * 64
    elif field == "gate":
        config["evaluation_gates"]["species_primary_gain_vs_control"] = 0
    elif field == "visual":
        config["visual_audit"]["sha256"] = "f" * 64
    else:
        config["execution_enabled"] = False
    with pytest.raises(ValueError):
        worker.validate(config, True)


@pytest.fixture(scope="module")
def schedule():
    records = [{"old_index": i, "source": "cddm", "task": i % 6} for i in range(11999)]
    records += [
        {"old_index": i + 11999, "source": "plantexpertvqa", "task": i % 6} for i in range(12000)
    ]
    species = [
        i for i, r in enumerate(records) if (r["source"], r["task"]) == ("plantexpertvqa", 1)
    ]
    # One common string and a tail of 100 strings; never derive this from Development.
    keys = {str(i): f"{0 if j < 1900 else j:064x}" for j, i in enumerate(species)}
    return records, keys, names.matched_plans(records, keys)


def test_full_paired_schedules_change_only_species_and_uplift_tail(schedule):
    records, keys, plans = schedule
    assert plans == names.matched_plans(records, keys)
    flats = {}
    for arm, batches in plans.items():
        assert len(batches) == 512 and set(map(len, batches)) == {32}
        flat = flats[arm] = [i for b in batches for i in b]
        assert len(flat) == names.EXPOSURES
        assert Counter(records[i]["source"] for i in flat) == names.SOURCE_COUNTS
    for a, b in zip(flats["control"], flats["candidate"]):
        assert (records[a]["source"], records[a]["task"]) == (
            records[b]["source"],
            records[b]["task"],
        )
        if str(a) not in keys:
            assert a == b
    tail = {k for k, v in keys.items() if v != "0" * 64}
    counts = {arm: sum(str(i) in tail for i in flat) for arm, flat in flats.items()}
    assert counts["candidate"] > 2 * counts["control"]


@pytest.mark.parametrize("drift", ["pool", "index", "missing_key", "extra_key", "invalid_hash"])
def test_bad_train_boundaries_rejected(schedule, drift):
    records, keys, _ = copy.deepcopy(schedule)
    if drift == "pool":
        records.pop()
    elif drift == "index":
        records[0]["old_index"] = 2
    elif drift == "missing_key":
        keys.pop(next(iter(keys)))
    elif drift == "extra_key":
        keys["0"] = "a" * 64
    else:
        keys[next(iter(keys))] = "invalid"
    with pytest.raises(ValueError):
        names.matched_plans(records, keys)


def test_historical_replay_refuses_equal_but_wrong_parent_predictions(
    config, tmp_path, monkeypatch
):
    names.d.write(tmp_path / "final_predictions.json", [{"prediction": "expected"}])
    names.d.write(tmp_path / "final_runtime.json", {"after_model": "full", "after_controls": {}})
    monkeypatch.setattr(names, "parent_directory", lambda c: tmp_path)
    value = {
        "baseline_predictions.json": [{"prediction": "expected"}],
        "setup.json": {"initial_full": "full"},
        "baseline_runtime.json": {"before_controls": {}},
    }
    names.verify_parent_baseline(config, value)
    value["baseline_predictions.json"] = [{"prediction": "wrong"}]
    with pytest.raises(ValueError, match="historical"):
        names.verify_parent_baseline(config, value)


def test_short_schedule_receipt_audit_is_not_hardcoded_to_old_91999(tmp_path):
    record = {
        "expected": {
            "sample_id": "fixture",
            "answer_token_ids": [1, 2],
            "visual_sha256": "a" * 64,
            "semantic_target": None,
            "table_sha256": None,
        }
    }
    report = {"micro_losses": [1.0, 1.0]}
    (tmp_path / "reports.jsonl").write_text(json.dumps(report) + "\n")
    receipt = {**record["expected"], "ce": 1.0, "auxiliary": 0.0, "total": 1.0}
    path = tmp_path / "target_receipts.jsonl"
    path.write_text("".join(json.dumps({**receipt, "position": i}) + "\n" for i in range(2)))
    assert controller.check_receipts(tmp_path, [record], [[0, 0]]) == [report]
    path.write_text(json.dumps({**receipt, "position": 0}) + "\n")
    with pytest.raises(ValueError, match="Missing"):
        controller.check_receipts(tmp_path, [record], [[0, 0]])


def test_gates_cannot_trade_plant_gain_for_task_regression():
    base = {
        "dataset_task": {"plantexpertvqa::1": 0.6, "cddm::diagnosis": 0.8},
        "dataset": {"plantexpertvqa": 0.6},
        "macro_dataset_task": 0.6,
        "micro": 0.6,
    }
    metrics = {a: {"primary": copy.deepcopy(base)} for a in ("baseline", "control", "candidate")}
    metrics["candidate"]["primary"]["dataset_task"]["plantexpertvqa::1"] = 0.65
    assert all(all(g.values()) for g in names.checks(metrics).values())
    metrics["candidate"]["primary"]["dataset_task"]["cddm::diagnosis"] = 0.75
    assert not names.checks(metrics)["protection"]["all_tasks_drop_at_most_02"]


def test_controller_exports_registered_gpus_and_keeps_real_receipts(config, tmp_path, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with deterministic.strict_determinism():
        snapshot = evidence.execution_snapshot()
    root, fixtures, expected = tmp_path / "run", tmp_path / "fixtures", tmp_path / "expected"
    expected.mkdir()
    names.d.write(expected / "generation_inputs.json", [])
    for arm in names.data.ARMS:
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
            names.d.write(out / n, v)
        worker.seal_directory(out, "baseline_seal.json", list(controller.BASELINE_FILES))
    path = tmp_path / "config.json"
    names.d.write(path, config)
    monkeypatch.setattr(worker, "validate", lambda c, ready=False: root)
    monkeypatch.setattr(controller, "preflight", lambda c, p: ({"fixture": True}, expected))
    monkeypatch.setattr(controller, "audit", lambda c, p: {"fixture_audit": True})
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resources

    monkeypatch.setattr(resources, "check_gpu_resource", lambda c: None)
    verified = []
    monkeypatch.setattr(names, "verify_parent_baseline", lambda c, v: verified.append(v))
    code = """
import hashlib,json,os,shutil,sys,time
from pathlib import Path
out,fixture=Path(sys.argv[1]),Path(sys.argv[2])
for p in fixture.iterdir():shutil.copyfile(p,out/p.name)
(out/'observed_gpu.json').write_text(json.dumps(os.environ['CUDA_VISIBLE_DEVICES']))
if out.name=='candidate':assert (out.parent/'control/measurement_seal.json').exists()
while not (out/'baseline_release.json').exists():time.sleep(.01)
(out/'measurement_seal.json').write_text(json.dumps({'observed_gpu.json':hashlib.sha256((out/'observed_gpu.json').read_bytes()).hexdigest()}))
"""
    monkeypatch.setattr(
        controller,
        "worker_command",
        lambda p, sha, arm: [sys.executable, "-c", code, str(root / arm), str(fixtures / arm)],
    )
    assert controller.run(config, path) == {"fixture_audit": True}
    assert len(verified) == 4
    for arm in names.data.ARMS:
        assert json.loads((root / arm / "observed_gpu.json").read_text()) == names.GPU_UUIDS[arm]
        receipt = names.d.read(root / arm / "completion_receipt.json")
        assert receipt["exit_code"] == 0 and receipt["launcher_succeeded"]


def test_serial_failure_never_starts_queued_candidate(config, tmp_path, monkeypatch):
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resources

    root = tmp_path / "run"
    path = tmp_path / "config.json"
    names.d.write(path, config)
    monkeypatch.setattr(worker, "validate", lambda c, ready=False: root)
    monkeypatch.setattr(controller, "preflight", lambda c, p: ({"fixture": True}, tmp_path))
    monkeypatch.setattr(resources, "check_gpu_resource", lambda c: None)
    launched = []

    def command(p, sha, arm):
        launched.append(arm)
        return [sys.executable, "-c", "raise SystemExit(7)"]

    monkeypatch.setattr(controller, "worker_command", command)
    with pytest.raises(ValueError, match="Dual workers failed"):
        controller.run(config, path)
    assert launched == ["control"]
    assert not (root / "candidate").exists()
    assert names.d.read(root / "control/completion_receipt.json")["exit_code"] == 7
    assert (root / "failure.json").exists()
    assert not (root / "measurement_seal.json").exists()
