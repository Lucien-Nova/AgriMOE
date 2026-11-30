import copy

from scripts import agrimoe_cddm_sampling_v1 as s


def row(i, crop, disease, task="disease_identification"):
    return {"question_id": str(i), "image_reference": f"/{crop},{disease}/image.jpg", "task": task}


def test_only_target_slots_change_and_each_crop_balances_observed_labels():
    train = [
        row(0, "apple", "rust"),
        row(1, "apple", "rust"),
        row(2, "apple", "scab"),
        row(3, "rice", "blast"),
        row(4, "apple", "rust", "plant_identification"),
        row(5, "apple", "healthy", "health_assessment"),
        row(6, "apple", "rust", "health_assessment"),
        row(7, "apple", "scab", "health_assessment"),
    ]
    tasks = {"disease_identification": 3, "plant_identification": 1, "health_assessment": 2}
    records = [
        {"source": "cddm", "task": tasks[r["task"]], "expected": {"sample_id": f"cddm::{i}"}}
        for i, r in enumerate(train)
    ] + [{"source": "plantexpertvqa", "task": 1}]
    control = [[0, 1, 3, 4, 8, 6, 7] for _ in range(8)]
    plans = s.matched_plans(records, control, train)
    assert plans == s.matched_plans(records, control, train)
    assert plans["control"] == control
    a = plans["candidate"]
    assert all(b[2:5] == [3, 4, 8] for b in a)
    assert sum(i == 2 for b in a for i in b[:2]) == 8
    assert sum(i == 5 for b in a for i in b[-2:]) == 8


def test_literal_diagnosis_keeps_specific_label_and_rejects_conflicts():
    names = ["leaf spot", "septoria leaf spot", "rust"]
    assert s._literal("This is Septoria leaf spot.", names) == "septoria leaf spot"
    assert s._literal("Possible rust or leaf spot.", names) is None
    assert s._literal("Not leaf spot.", names) is None
    assert s._health("It is not healthy.") == "diseased"
    assert s._health("It shows no symptoms of disease.") == "healthy"


def test_gate_requires_targeted_gain_and_protects_plant_and_diseased_sensitivity():
    d = {
        a: {"disease": 0.57, "healthy": 0.47, "diseased": 0.94, "plant_short": 0.61}
        for a in ("baseline", "control", "candidate")
    }
    m = {a: {"by_dataset": {"plantexpertvqa": {"macro_task": {"token_f1": 0.62}}}} for a in d}
    assert not all(s.checks(m, d)["effect"].values())
    d["candidate"].update(disease=0.60, healthy=0.52)
    assert all(v for g in s.checks(m, d).values() for v in g.values())
    degraded = copy.deepcopy(d)
    degraded["candidate"]["plant_short"] = 0.58
    assert not s.checks(m, degraded)["protection"]["plant_short_retained"]
    degraded["candidate"]["diseased"] = 0.91
    assert not s.checks(m, degraded)["protection"]["diseased_retained"]


def test_only_v3_candidate_gpu4_allows_existing_compute_processes():
    import pytest

    from scripts import train_agrimoe_lora_scale_v1 as worker
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    c = {"schema": s.SCHEMA, "experiment_id": s.SHARED_RUN}
    for arm, gpu in s.registered_gpus(c).items():
        resource = {
            "gpu_uuid": gpu,
            "min_free_bytes": 24000 * 1024**2,
            "require_no_compute_apps": worker.requires_idle_gpu(c, arm),
        }
        info = {"uuid": gpu, "free_bytes": 44000 * 1024**2, "compute_apps": ["123"]}
        if arm == "control":
            with pytest.raises(RuntimeError, match="compute applications"):
                check_gpu_resource(resource, query=lambda: info)
        else:
            check_gpu_resource(resource, query=lambda: info)
        with pytest.raises(RuntimeError, match="below floor"):
            check_gpu_resource(resource, query=lambda: {**info, "free_bytes": 1})
    assert worker.requires_idle_gpu({**c, "experiment_id": s.TRIAL}, "candidate")
