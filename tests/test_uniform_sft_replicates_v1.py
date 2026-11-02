from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from scripts import train_agrimoe_uniform_sft_replicates_v1 as s

CONFIG = Path(__file__).resolve().parents[1] / "configs/development" / (s.TRIAL + ".json")


def config():
    c = s.d.read(CONFIG)
    c.update(
        execution_enabled=True,
        approved_by_user=True,
        authorization_reference="synthetic",
        source_tree_sha256="a" * 64,
    )
    return c


@pytest.mark.parametrize(
    "mutation",
    [
        "seed",
        "weighted",
        "updates",
        "generation",
        "test",
        "native",
        "next",
        "output",
        "same_gpu",
        "memory",
        "timeout",
        "concurrency",
        "shared",
        "retry",
        "baseline",
        "authorization",
    ],
)
def test_registration_refuses_scope_or_resource_expansion(mutation):
    c = config()
    s.validate(c, True)
    if mutation == "seed":
        c["runs"][0]["seed"] = 20261053
    elif mutation == "weighted":
        c["sampling"] = "weighted"
    elif mutation == "updates":
        c["training"]["updates_per_arm"] += 1
    elif mutation == "generation":
        c["generation"]["min_new_tokens"] = 2
    elif mutation in ("test", "native"):
        c["scope"][mutation + "_access"] = True
    elif mutation == "next":
        c["scope"]["automatic_next_stage"] = True
    elif mutation == "output":
        c["output_dir"] = "../old"
    elif mutation == "same_gpu":
        c["resource"]["gpu_uuids"]["20261054"] = c["resource"]["gpu_uuids"]["20261052"]
    elif mutation == "memory":
        c["resource"]["allocator_cap_bytes"] *= 2
    elif mutation == "timeout":
        c["resource"]["seconds_per_seed"] *= 2
    elif mutation == "concurrency":
        c["resource"]["max_concurrent_jobs"] = 3
    elif mutation == "shared":
        c["resource"]["require_no_compute_apps"] = False
    elif mutation == "retry":
        c["budget"]["automatic_retries"] = 1
    elif mutation == "baseline":
        c["runs"][1]["historical_min1"] = None
    else:
        c["approved_by_user"] = False
    with pytest.raises(ValueError):
        s.validate(c, True)


def metric(overall, plant, short, cddm):
    return {
        "primary": {
            "macro_dataset_task": overall,
            "micro": overall,
            "dataset": {"cddm": cddm, "plantexpertvqa": plant},
            "answer_mode": {"short": short},
            "dataset_task": {
                f"{source}::{i}": cddm if source == "cddm" else plant
                for source in ("cddm", "plantexpertvqa")
                for i in range(6)
            },
        }
    }


def test_gates_reject_a_single_cddm_task_despite_overall_gain():
    metrics = {"baseline": metric(0.55, 0.4, 0.5, 0.7), "uniform": metric(0.58, 0.44, 0.6, 0.7)}
    assert all(s.checks(metrics).values())
    metrics["uniform"]["primary"]["dataset_task"]["cddm::5"] = 0.67
    assert not s.checks(metrics)["cddm_no_task_drop_over_02"]
    metrics["uniform"]["primary"]["answer_mode"]["short"] = 0.49
    assert not s.checks(metrics)["plant_short_not_lower"]


def test_summary_uses_every_seed_with_sample_std_and_paired_deltas():
    values = {
        str(seed): {
            "baseline": metric(0.5, 0.4, 0.5, 0.6),
            "uniform": metric(score, 0.45, 0.55, 0.6),
        }
        for seed, score in zip((20261052, 20261053, 20261054), (0.51, 0.52, 0.53))
    }
    original = copy.deepcopy(values)
    summary = s.summarize(values)["macro_dataset_task"]
    assert summary["uniform"]["mean"] == pytest.approx(0.52)
    assert summary["uniform"]["sample_std"] == pytest.approx(0.01)
    assert summary["delta"]["mean"] == pytest.approx(0.02)
    assert summary["delta"]["sample_std"] == pytest.approx(0.01)
    assert values == original


def test_failed_campaign_blocks_asset_reads_and_scoring(tmp_path, monkeypatch):
    s.d.write(tmp_path / "failure.json", {"synthetic": True})
    monkeypatch.setattr(s, "validate", lambda *a: tmp_path)
    monkeypatch.setattr(s, "inputs", lambda *a: pytest.fail("assets opened after failure"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="Failed replication"):
        s.audit(config(), tmp_path / "registration.json", tmp_path)


@pytest.mark.parametrize(
    "serial,mode",
    [
        (serial, mode)
        for serial in (False, True)
        for mode in ("success", "exit", "running_peer", "timeout", "missing_seal", "spawn_error")
    ]
    + [(True, "busy_second")],
)
def test_launcher_parallel_leases_fail_fast_and_no_retry(tmp_path, monkeypatch, mode, serial):
    from scripts import diagnose_agrimoe_prefix_ablation_v1 as prefix
    from scripts import diagnose_agrimoe_update_stability_v1 as legacy
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resource

    c = config()
    if serial:
        c["experiment_id"] = s.SERIAL_TRIAL
        c["output_dir"] = "outputs/" + s.SERIAL_TRIAL
        c["resource"]["max_concurrent_jobs"] = 1
        c["resource"]["gpu_uuids"]["20261054"] = c["resource"]["gpu_uuids"]["20261052"]
    path = tmp_path / "config.json"
    s.d.write(path, c)
    assets = tmp_path / "project"
    assets.mkdir()
    plans = tmp_path / "autoresearch/plans"
    plans.mkdir(parents=True)
    s.d.write(
        plans / Path(c["controller_plan"]).name,
        {
            "execution_enabled": True,
            "approved_by_user": True,
            "runtime_registration_sha256": s.d.digest(path),
            "source_tree_sha256": c["source_tree_sha256"],
            "resource": c["resource"],
            "budget": c["budget"],
            "scope": c["scope"],
        },
    )
    monkeypatch.setattr(s, "ROOT", tmp_path)
    monkeypatch.setattr(prefix, "_clean_git", lambda *a: None)
    monkeypatch.setattr(legacy, "tree_digest", lambda: "a" * 64)
    monkeypatch.setattr(s.subprocess, "check_output", lambda *a, **kw: "f" * 40)
    checked, spawned, killed, completed = [], [], [], []

    def check_resource(r):
        checked.append(r)
        if mode == "busy_second" and len(checked) == 3:
            raise ValueError("GPU became occupied before queued worker")

    monkeypatch.setattr(resource, "check_gpu_resource", check_resource)
    monkeypatch.setattr(s.os, "killpg", lambda pid, sig: killed.append(pid))
    if mode == "timeout":
        times = iter((100.0, 100.0, 43301.0, 43302.0, 43303.0))
        monkeypatch.setattr(s.time, "monotonic", lambda: next(times))
    out = tmp_path / c["output_dir"]

    class Process:
        def __init__(self, cmd, **kw):
            seed = int(cmd[cmd.index("--seed") + 1])
            if serial and seed == 20261054:
                assert 20261052 in completed, "Second worker must wait for first exit"
            spawned.append(seed)
            self.pid = seed
            assert kw["env"]["CUDA_VISIBLE_DEVICES"] == c["resource"]["gpu_uuids"][str(seed)]
            assert int(kw["env"]["AGRIMOE_SFT_LEASE"]) in kw["pass_fds"]
            if mode == "spawn_error" and seed == 20261054:
                raise OSError("synthetic spawn failure")
            self.returncode = 0
            if mode == "timeout" or (mode == "running_peer" and seed == 20261054):
                self.returncode = None
            elif (mode == "exit" and seed == 20261054) or (
                mode == "running_peer" and seed == 20261052
            ):
                self.returncode = 1
            if self.returncode == 0 and not (mode == "missing_seal" and seed == 20261054):
                child = out / f"seed{seed}"
                for name in s.SEALED:
                    if not (child / name).exists():
                        (child / name).write_bytes(b"synthetic")
                s.d.write(
                    child / "measurement_seal.json", {n: s.d.digest(child / n) for n in s.SEALED}
                )

        def poll(self):
            if self.returncode is not None:
                completed.append(self.pid)
            return self.returncode

        def wait(self):
            self.returncode = -9
            return -9

    monkeypatch.setattr(s.subprocess, "Popen", Process)
    uuids = list(set(c["resource"]["gpu_uuids"].values()))
    if mode == "success":
        s.launch(c, path, assets, uuids)
        s.verify_campaign(c, path, out)
        # Tampered evidence is rejected before any scoring.
        (out / "seed20261052/uniform.pt").write_bytes(b"changed")
        with pytest.raises(ValueError, match="Worker seal"):
            s.verify_campaign(c, path, out)
    else:
        with pytest.raises((ValueError, OSError, TimeoutError)):
            s.launch(c, path, assets, uuids)
        with pytest.raises(ValueError, match="Failed replication"):
            s.verify_campaign(c, path, out)
    expected_spawned = (
        [20261052]
        if serial and mode in ("running_peer", "timeout", "busy_second")
        else list(s.SEEDS)
    )
    assert spawned == expected_spawned
    assert len(checked) == len(uuids) + len(spawned) + int(mode == "busy_second")
    assert all(r["require_no_compute_apps"] for r in checked)
    receipt = s.d.read(out / "completion_receipt.json")
    assert receipt["launcher_succeeded"] is (mode == "success")
    assert math.isfinite(receipt["gpu_elapsed_seconds_total"])
    for seed in s.SEEDS:
        assert (out / f"seed{seed}/completion_receipt.json").exists()
    if mode == "running_peer":
        assert killed == ([] if serial else [20261054])
    if mode != "timeout":
        with pytest.raises(ValueError, match="No overwrite"):
            s.launch(c, path, assets, uuids)
    assert spawned == expected_spawned


def test_historical_replay_mismatch_cannot_be_sealed_as_baseline(tmp_path):
    rows = [{"sample_id": "synthetic", "prediction": "a"}]
    expected = [{"sample_id": "synthetic", "prediction": "b"}]
    with pytest.raises(ValueError, match="Historical min1 replay differs"):
        s.freeze_baseline(tmp_path, rows, expected, "frozen", {"sha256": "a" * 64})
    assert list(tmp_path.iterdir()) == []
    s.freeze_baseline(tmp_path, rows, None, "frozen", {"sha256": "a" * 64})
    seal = s.d.read(tmp_path / "baseline_seal.json")
    assert seal["sealed_before_training"] is True
    assert seal["predictions_sha256"] == s.d.digest(tmp_path / "baseline_predictions.json")
    with pytest.raises(FileExistsError):
        s.freeze_baseline(tmp_path, expected, None, "frozen", {"sha256": "a" * 64})
