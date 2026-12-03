from collections import Counter

import pytest

from scripts import agrimoe_four_dataset_ablation_v1 as a


def test_full_slices_skip_excluded_dataset_and_repeat_fixed_cohort(monkeypatch):
    monkeypatch.setattr(a, "COUNTS", {"CDDM": 2, "AgMMU": 1})
    meta = [{"dataset": n} for n in ("CDDM", "EarthVQA", "AgMMU", "CDDM")]
    original = [
        dict(id="test_00", partition="test", indices=[0, 1]),
        dict(id="test_01", partition="test", indices=[2, 3]),
    ]
    jobs = a.jobs_for(meta, original)
    assert len({j["id"] for j in jobs}) == len(a.CONDITIONS) * 2
    for c in a.CONDITIONS:
        assert [i for j in jobs if j["condition"] == c for i in j["indices"]] == [0, 2, 3]
    with pytest.raises(ValueError, match="contiguous"):
        a.jobs_for(meta, original[::-1])


def test_donors_are_bijective_and_preserve_task_even_with_repeated_images():
    meta = [
        dict(dataset="CDDM", task=task, visual_sha256=img, sample_id=str(i))
        for i, (task, img) in enumerate(
            ((0, "x"), (0, "x"), (0, "y"), (0, "z"), (1, "x"), (1, "z"))
        )
    ]
    d = a.wrong_image_map(meta)
    assert Counter(d.values()) == Counter(range(len(meta)))
    assert all(
        meta[i]["task"] == meta[j]["task"] and meta[i]["visual_sha256"] != meta[j]["visual_sha256"]
        for i, j in d.items()
    )
    with pytest.raises(ValueError, match="bijection"):
        a.wrong_image_map(meta[:3])


def test_subset_is_fixed_by_task_and_never_reads_answers():
    names = ("a", "b", "a", "b", "a", "b")
    meta = [dict(dataset="CDDM", sample_id=f"CDDM::test::{i}") for i in range(6)]
    rows = [dict(question_id=i, task_category=t, answer="unused") for i, t in enumerate(names)]
    base = a.subset_cohort(meta, [("CDDM", "test", rows)], quota=2)
    assert Counter(t for _, _, t, _ in base) == {"a": 2, "b": 2}
    alternate = [dict(x, answer="changed") for x in reversed(rows)]
    assert base == a.subset_cohort(meta, [("CDDM", "test", alternate)], quota=2)
    for c in a.CONDITIONS:
        assert [j["indices"] for j in a.subset_jobs(base) if j["condition"] == c] == [
            [x[0] for x in base]
        ]


def test_only_a_pre_model_resource_conflict_can_return_to_queue(tmp_path):
    gpu = a.shared.GPU_UUIDS[3]
    info = {"uuid": gpu, "free_bytes": 42 * 1024**3, "compute_apps": ["foreign"]}
    with pytest.raises(SystemExit) as stop:
        a.admit_or_defer(gpu, tmp_path, query=lambda: info)
    assert stop.value.code == a.DEFER_EXIT
    receipt = {"exit_code": stop.value.code, "gpu_uuid": gpu}
    assert a.deferred_before_model(tmp_path, receipt)
    assert not a.deferred_before_model(tmp_path, {**receipt, "exit_code": 1})
    (tmp_path / "setup.json").touch()
    assert not a.deferred_before_model(tmp_path, receipt)


def test_gpu_identity_error_does_not_return_to_queue(tmp_path):
    info = {"uuid": a.shared.GPU_UUIDS[4], "free_bytes": 42 * 1024**3}
    with pytest.raises(RuntimeError, match="UUID changed"):
        a.admit_or_defer(a.shared.GPU_UUIDS[3], tmp_path, query=lambda: info)
    assert not (tmp_path / a.DEFER_MARKER).exists()


def test_controller_requeues_deferral_without_cancelling_peer(tmp_path, monkeypatch):
    import json
    import sys

    from scripts import aggregate_agrimoe_paper_campaign_v1 as aggregate
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resource

    ctrl = a.controller
    root = tmp_path / "run"
    path = tmp_path / "config.json"
    path.write_text("{}")
    config = {
        "experiment_id": a.RECOVERY_TRIAL,
        "prior_worker_seconds": 0,
        "resume_inheritance": {"jobs": {}},
        "budget": a.SUBSET_BUDGET,
    }
    jobs = [{"id": k} for k in ("deferred", "peer")]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(ctrl, "validate", lambda *args: root)
    monkeypatch.setattr(ctrl, "preflight", lambda *args: {})
    monkeypatch.setattr(a.shared, "prepared", lambda *args: (tmp_path, jobs))
    monkeypatch.setattr(a.shared, "audit_job", lambda *args: {"status": "PASS"})
    monkeypatch.setattr(aggregate, "aggregate", lambda *args: None)
    monkeypatch.setattr(resource, "check_gpu_resource", lambda *args: None)
    real_sleep = ctrl.time.sleep
    monkeypatch.setattr(ctrl.time, "sleep", lambda _: real_sleep(0.01))
    attempts = Counter()

    def command(path, job, gpu):
        name = job["id"]
        attempts[name] += 1
        defer = name == "deferred" and attempts[name] == 1
        args = [sys.executable, "-c", "", str(root / name)]
        if defer:
            marker = json.dumps(
                {"phase": "before_model_load", "model_requests": 0, "gpu_uuid": gpu}
            )
            args[2] = (
                "from pathlib import Path; import sys; "
                f"(Path(sys.argv[1])/{a.DEFER_MARKER!r}).write_text({marker!r}); "
                f"raise SystemExit({a.DEFER_EXIT})"
            )
        else:
            args[2] = (
                "from pathlib import Path; import sys,time; time.sleep(.1); "
                "(Path(sys.argv[1])/'measurement_seal.json').write_text('{}')"
            )
        return args

    monkeypatch.setattr(a.shared, "worker_command", command)
    ctrl.run(config, path)
    assert attempts == {"deferred": 2, "peer": 1}
    assert json.loads((root / "peer/receipt.json").read_text())["exit_code"] == 0
    assert "admission_deferrals/00000_deferred/receipt.json" in json.loads(
        (root / "measurement_seal.json").read_text()
    )


def test_wrong_visual_worker_and_auditor_accept_integer_and_json_keys():
    for mapping in ({12: 34}, {"12": "34"}):
        assert a.shared.donor_index(mapping, 12) == 34
    with pytest.raises(KeyError):
        a.shared.donor_index({13: 34}, 12)


def test_shared_registration_allows_only_gpu3_and_gpu4_and_keeps_floor(tmp_path):
    for i, uuid in enumerate(a.shared.GPU_UUIDS):
        assert a.requires_idle_gpu(a.SHARED_TRIAL, uuid) == (i not in (3, 4))
        assert a.requires_idle_gpu(a.DONOR_FIX_TRIAL, uuid)
    uuid = a.SHARED_GPUS[0]
    info = {"uuid": uuid, "free_bytes": 40 * 1024**3, "compute_apps": ["other"]}
    a.admit_or_defer(uuid, tmp_path, trial=a.SHARED_TRIAL, query=lambda: info)
    assert not (tmp_path / a.DEFER_MARKER).exists()
    with pytest.raises(SystemExit) as stop:
        a.admit_or_defer(
            uuid, tmp_path, trial=a.SHARED_TRIAL, query=lambda: {**info, "free_bytes": 1024**3}
        )
    assert stop.value.code == a.DEFER_EXIT


def test_agromind_recheck_excludes_v6_visuals_and_samples_unique_images():
    meta = [
        {"dataset": "AgroMind", "sample_id": f"AgroMind::test::{i}", "visual_sha256": image}
        for i, image in enumerate(("old", "old", "a", "a", "b"))
    ]
    rows = [{"question_id": i, "task_category": "CO"} for i in range(len(meta))]
    previous = [(0, "AgroMind", "CO", meta[0]["sample_id"])]
    result = a.recheck_cohort(meta, [("AgroMind", "test", rows)], previous, quota=2)
    assert {meta[i]["visual_sha256"] for i, _, _, _ in result} == {"a", "b"}
    assert result == a.recheck_cohort(meta, [("AgroMind", "test", rows[::-1])], previous, quota=2)
    with pytest.raises(ValueError, match="Sufficient disjoint cached images"):
        a.recheck_cohort(meta, [("AgroMind", "test", rows)], previous, quota=3)
