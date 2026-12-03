"""Full retained-cohort inference interventions at the frozen v9 checkpoint."""

from __future__ import annotations

import hashlib
import math
import os
from collections import Counter, defaultdict
from functools import lru_cache
from types import SimpleNamespace

from scripts import agrimoe_paper_campaign_v1 as shared
from scripts import agrimoe_paper_campaign_v3 as controller

TRIAL = "agrimoe_four_dataset_ablation_20261201_v1"
SUBSET_TRIAL = "agrimoe_four_dataset_ablation_20261201_v2"
RECOVERY_TRIAL = "agrimoe_four_dataset_ablation_20261202_v3"
IDLE_POOL_TRIAL = "agrimoe_four_dataset_ablation_20261202_v4"
DONOR_FIX_TRIAL = "agrimoe_four_dataset_ablation_20261202_v5"
SHARED_TRIAL = "agrimoe_four_dataset_ablation_20261202_v6"
DONOR_FIX_TRIALS = (DONOR_FIX_TRIAL, SHARED_TRIAL)
RECOVERY_TRIALS = (RECOVERY_TRIAL, IDLE_POOL_TRIAL, *DONOR_FIX_TRIALS)
SHARED_GPUS = tuple(shared.GPU_UUIDS[i] for i in (3, 4))
SHARED_RESOURCE = {**shared.RESOURCE, "shared_gpu_uuids": list(SHARED_GPUS)}
SUBSET_TRIALS = (SUBSET_TRIAL, *RECOVERY_TRIALS)
RECHECK = "agrimoe_agromind_prefix_recheck_20261203_v1"
TRIALS = (TRIAL, *SUBSET_TRIALS, RECHECK)
DEFER_EXIT = 75
DEFER_MARKER = "gpu_admission_deferred.json"
SOURCE = shared.ROOT.parent / "paper-dual-worker-20261127/outputs/agrimoe_paper_final_20261127_v9"
COUNTS = {k: v for k, v in shared.COUNTS.items() if k != "EarthVQA"}
CONDITIONS = ("dense_only",) + tuple(k for k in shared.CONDITIONS[1:] if k != "dense_only")
TOTAL = sum(COUNTS.values()) * len(CONDITIONS)
BUDGET = {
    **shared.BUDGET,
    "generation_requests": TOTAL,
    "generation_lm_forwards_max": TOTAL * 96,
    "max_concurrent_jobs": 5,
    "campaign_seconds": 60 * 86400,
    "total_gpu_seconds": 5200 * 3600,
}
SCOPE = {**shared.SCOPE, "retained_test": COUNTS, "development": 0}


SUBSET_COUNTS = dict(
    zip(("CDDM", "PlantExpertVQA", "AgMMU", "AgroMind"), (64, 9 * 64, 5 * 64, 13 * 64))
)
SUBSET_TOTAL = sum(SUBSET_COUNTS.values()) * len(CONDITIONS)
SUBSET_BUDGET = {
    **BUDGET,
    "generation_requests": SUBSET_TOTAL,
    "generation_lm_forwards_max": SUBSET_TOTAL * 96,
    "campaign_seconds": 7 * 86400,
    "total_gpu_seconds": 100 * 3600,
}
SUBSET_SCOPE = {**SCOPE, "retained_test": SUBSET_COUNTS}
RECHECK_CONDITIONS = ("no_prefix", "zero_visual")
RECHECK_SCOPE = {**SCOPE, "retained_test": {"AgroMind": 13 * 32}}
RECHECK_TOTAL = 13 * 32 * len(RECHECK_CONDITIONS)
RECHECK_BUDGET = {
    **BUDGET,
    "generation_requests": RECHECK_TOTAL,
    "generation_lm_forwards_max": RECHECK_TOTAL * 96,
    "max_concurrent_jobs": 1,
    "seconds_per_job": 7200,
    "campaign_seconds": 18000,
    "total_gpu_seconds": 14400,
}
RECHECK_RESOURCE = {**shared.RESOURCE, "gpu_pool": [shared.GPU_UUIDS[4]]}



def settings(trial):
    if trial == RECHECK:
        return RECHECK_SCOPE, RECHECK_BUDGET
    if trial in SUBSET_TRIALS:
        return SUBSET_SCOPE, SUBSET_BUDGET
    shared.d.require(trial == TRIAL, "Registered four-dataset ablation version")
    return SCOPE, BUDGET


def validate(c, ready=False):
    d = shared.d
    scope, budget = settings(c["experiment_id"])
    root = shared.validate(
        c,
        ready,
        protocol=SimpleNamespace(
            TRIAL=c["experiment_id"],
            BUDGET=budget,
            SCOPE=scope,
            RESOURCE={SHARED_TRIAL: SHARED_RESOURCE, RECHECK: RECHECK_RESOURCE}.get(
                c["experiment_id"], shared.RESOURCE
            ),
        ),
    )
    if c["experiment_id"] in SUBSET_TRIALS:
        shared.d.require(d.sha(c["cohort_sha256"]), "Fixed subset selection digest")
    d.require(
        c["resource_wait_seconds"] == 3600,
        "Frozen four-dataset scope and admission timeout",
    )
    if c["experiment_id"] in RECOVERY_TRIALS:
        validate_recovery(c)
    else:
        d.require(c["resume_inheritance"] == {"jobs": {}}, "Baseline is referenced, not copied")
    for name in ("registration.json", "measurement_seal.json", "audit_summary.json"):
        d.require(d.digest(SOURCE / name) == c["baseline_files"][name], "Pinned v9 evidence")
    old = d.read(SOURCE / "registration.json")
    for k in ("model_freeze", "test_cache", "test_cache_audit", "prepared", "scorer", "generation"):
        d.require(c[k] == old[k], "Identical v9 asset: " + k)
    receipt = SOURCE.with_name("agrimoe_paper_final_20261127_setup_v9") / "controller_receipt.json"
    ran = d.read(receipt)
    d.require(
        d.read(SOURCE / "progress.json")["status"] == "COMPLETE_CPU_EVIDENCE_AUDIT_PASS"
        and ran["exit_code"] == 0
        and ran["config_sha256"] == c["baseline_files"]["registration.json"]
        and d.read(SOURCE / "audit_summary.json")["measurement_seal_sha256"]
        == c["baseline_files"]["measurement_seal.json"],
        "Original v9 completed successfully",
    )
    d.require(
        d.digest(shared.ROOT / "agrimoe/evaluation/formal_vlm.py") == c["scorer"]["sha256"],
        "Scorer imported by the audit matches frozen implementation",
    )
    return root


def validate_recovery(c):
    d = shared.d
    spec = c["resume_inheritance"]
    source = (
        shared.ROOT
        / "outputs"
        / (IDLE_POOL_TRIAL if c["experiment_id"] in DONOR_FIX_TRIALS else SUBSET_TRIAL)
    )
    d.require(str(source) == spec["source_run"], "Pinned stopped source run")
    d.require(
        d.digest(source / "registration.json") == spec["source_registration_sha256"]
        and d.digest(source / "failure.json") == spec["source_failure_sha256"],
        "Original registration and failure identity",
    )
    d.require(
        d.read(source / "progress.json")["status"] == "FAILED"
        and d.read(source.with_name(source.name + "_setup") / "controller_receipt.json")[
            "exit_code"
        ]
        == 1,
        "Stopped source controller",
    )
    old = d.read(source / "registration.json")
    for key in (
        "prepared",
        "generation",
        "conditions",
        "budget",
        "baseline_files",
        "test_cache_audit",
        "test_cache",
        "model_freeze",
        "scorer",
        "scope",
        "cohort_sha256",
    ):
        d.require(c[key] == old[key], "Same frozen source contract: " + key)
    audits = {f.parent.name for f in source.glob("*/audit.json")}
    d.require(
        set(spec["jobs"]) == audits
        and len(audits) == (9 if c["experiment_id"] in DONOR_FIX_TRIALS else 8),
        "Exact set of previously audited jobs",
    )
    for job, files in spec["jobs"].items():
        d.require(set(files) == set(controller.INHERITANCE_FILES), "Complete original evidence")
        for name in ("measurement_seal.json", "audit.json", "receipt.json"):
            d.require(d.digest(source / job / name) == files[name], "Original audited output")
        receipt = d.read(source / job / "receipt.json")
        audit = d.read(source / job / "audit.json")
        d.require(
            receipt["exit_code"] == 0
            and receipt["config_sha256"]
            == (
                old["resume_inheritance"]["source_registration_sha256"]
                if job in old["resume_inheritance"]["jobs"]
                else spec["source_registration_sha256"]
            )
            and receipt["measurement_seal_sha256"] == files["measurement_seal.json"]
            and audit["status"] == "JOB_EVIDENCE_AUDIT_PASS"
            and audit["measurement_seal_sha256"] == files["measurement_seal.json"],
            "Only authentic audited job receipts",
        )
    prior = prior_receipts(c["experiment_id"])
    d.require(prior == c["prior_receipts"], "Charge all prior worker attempts")
    d.require(
        c["prior_worker_seconds"] == math.ceil(sum(d.read(f)["elapsed_seconds"] for f in prior)),
        "Frozen cumulative worker cost",
    )


def prior_receipts(trial):
    d = shared.d
    outputs = shared.ROOT / "outputs"
    prior = {
        str(f): d.digest(f)
        for t in (TRIAL, SUBSET_TRIAL)
        for f in (outputs / t).glob("*/*receipt.json")
    }
    if trial in DONOR_FIX_TRIALS:
        for t in (
            RECOVERY_TRIAL,
            IDLE_POOL_TRIAL,
            *((DONOR_FIX_TRIAL,) if trial == SHARED_TRIAL else ()),
        ):
            root = outputs / t
            prior.update(
                {
                    str(f): d.digest(f)
                    for f in root.glob("*/*receipt.json")
                    if not (f.parent / "inheritance.json").exists()
                }
            )
            prior.update(
                {str(f): d.digest(f) for f in root.glob("admission_deferrals/*/receipt.json")}
            )
    return prior


def inherited_registration(c, job):
    spec = c["resume_inheritance"]
    if c["experiment_id"] in DONOR_FIX_TRIALS:
        old = shared.d.read(shared.ROOT / "outputs" / IDLE_POOL_TRIAL / "registration.json")
        previous = old["resume_inheritance"]
        if job in previous["jobs"]:
            return previous["source_registration_sha256"]
    return spec["source_registration_sha256"]


def requires_idle_gpu(trial, uuid):
    return not (trial == SHARED_TRIAL and uuid in SHARED_GPUS)


def admit_or_defer(uuid, out, *, trial=None, query=None):
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import _nvidia_info, check_gpu_resource

    info = dict((query or (lambda: _nvidia_info(uuid)))())
    info["compute_apps"] = [p for p in info.get("compute_apps", ()) if str(p) != str(os.getpid())]
    try:
        check_gpu_resource(
            {
                "gpu_uuid": uuid,
                "min_free_bytes": shared.RESOURCE["minimum_free_bytes"],
                "require_no_compute_apps": requires_idle_gpu(trial, uuid),
            },
            query=lambda: info,
        )
    except RuntimeError as exc:
        if str(exc) not in {"GPU has compute applications", "GPU free memory below floor"}:
            raise
        shared.durable_json(
            out / DEFER_MARKER,
            {
                "phase": "before_model_load",
                "reason": str(exc),
                "model_requests": 0,
                "gpu_uuid": uuid,
            },
        )
        raise SystemExit(DEFER_EXIT) from exc


def deferred_before_model(out, receipt):
    marker = out / DEFER_MARKER
    if receipt["exit_code"] != DEFER_EXIT or not marker.is_file():
        return False
    packet = shared.d.read(marker)
    return (
        packet.get("phase") == "before_model_load"
        and packet.get("model_requests") == 0
        and packet.get("gpu_uuid") == receipt["gpu_uuid"]
        and {p.name for p in out.iterdir()} <= {DEFER_MARKER, "run.log"}
    )


def jobs_for(metadata, original_jobs):
    tests = [j for j in original_jobs if j["partition"] == "test"]
    indices = [i for j in tests for i in j["indices"]]
    shared.d.require(indices == list(range(len(metadata))), "Original contiguous Test ledger")
    for dataset, n in COUNTS.items():
        shared.d.require(sum(m["dataset"] == dataset for m in metadata) == n, "Dataset count")
    return [
        {
            "id": condition + "_" + job["id"],
            "partition": "test",
            "condition": condition,
            "indices": selected,
        }
        for condition in CONDITIONS
        for job in tests
        if (selected := [i for i in job["indices"] if metadata[i]["dataset"] in COUNTS])
    ]


def wrong_image_map(metadata, cohort=None):
    """One-to-one within dataset/task, without consulting answers or predictions."""
    groups = defaultdict(list)
    if cohort is None:
        for i, m in enumerate(metadata):
            if m["dataset"] in COUNTS:
                groups[m["dataset"], m["task"]].append(i)
    else:
        for i, dataset, task, _ in cohort:
            groups[dataset, task].append(i)
    result = {}
    for indices in groups.values():
        sizes = defaultdict(int)
        for i in indices:
            sizes[metadata[i]["visual_sha256"]] += 1
        shift = max(sizes.values())
        shared.d.require(2 * shift <= len(indices), "No distinct-image bijection in task")
        order = sorted(
            indices, key=lambda i: (metadata[i]["visual_sha256"], metadata[i]["sample_id"])
        )
        donors = order[shift:] + order[:shift]
        shared.d.require(
            all(
                metadata[i]["visual_sha256"] != metadata[j]["visual_sha256"]
                for i, j in zip(order, donors)
            ),
            "Distinct donor image",
        )
        result.update(zip(order, donors))
    return result


def subset_cohort(meta, manifests, quota=64):
    """Hash sample identity without using references or previous predictions."""
    d = shared.d
    indices = {m["sample_id"]: i for i, m in enumerate(meta) if m["dataset"] in COUNTS}
    groups = defaultdict(list)
    seen = set()
    for dataset, split, records in manifests:
        if dataset not in COUNTS:
            continue
        for r in records:
            sample_id = f"{dataset}::{split}::{r['question_id']}"
            d.require(sample_id not in seen and sample_id in indices, "Frozen retained identity")
            groups[dataset, r["task_category"]].append(sample_id)
            seen.add(sample_id)
    d.require(seen == set(indices), "Complete registered task assignments")
    pairs = []
    for (dataset, task), ids in sorted(groups.items()):
        d.require(len(ids) >= quota, "Task too small for frozen quota")
        for sample_id in sorted(
            ids,
            key=lambda x: hashlib.sha256(
                ("agrimoe-fixed-ablation-20261201/" + x).encode()
            ).hexdigest(),
        )[:quota]:
            pairs.append((indices[sample_id], dataset, task, sample_id))
    return sorted(pairs)


def cohort_digest(cohort):
    import json

    return hashlib.sha256(
        json.dumps(cohort, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def recheck_cohort(meta, manifests, previous, quota=32):
    """Choose one row per cached image within each task and exclude v6 images."""
    excluded = {meta[i]["visual_sha256"] for i, ds, _, _ in previous if ds == "AgroMind"}
    indices = {m["sample_id"]: i for i, m in enumerate(meta) if m["dataset"] == "AgroMind"}
    groups = defaultdict(list)
    for dataset, split, rows in manifests:
        if dataset == "AgroMind":
            for row in rows:
                sample_id = f"{dataset}::{split}::{row['question_id']}"
                groups[row["task_category"]].append((indices[sample_id], sample_id))
    result = []
    for task, rows in sorted(groups.items()):
        seen = set(excluded)
        chosen = []
        for index, sample_id in sorted(
            rows, key=lambda row: hashlib.sha256(f"{RECHECK}/{row[1]}".encode()).digest()
        ):
            visual = meta[index]["visual_sha256"]
            if visual not in seen:
                chosen.append((index, "AgroMind", task, sample_id))
                seen.add(visual)
                if len(chosen) == quota:
                    break
        shared.d.require(len(chosen) == quota, f"Sufficient disjoint cached images for {task}")
        result.extend(chosen)
    return sorted(result)


def subset_jobs(cohort):
    # One job per condition/dataset; split the 832-record AgroMind group in two.
    groups = defaultdict(list)
    for i, dataset, _, _ in cohort:
        groups[dataset].append(i)
    return [
        dict(
            id=f"{condition}_{ds.lower()}_{i // 448:02d}",
            partition="test",
            condition=condition,
            indices=rows[i : i + 448],
        )
        for condition in CONDITIONS
        for ds, rows in groups.items()
        for i in range(0, len(rows), 448)
    ]


@lru_cache(maxsize=1)
def _inputs(path, digest, trial, audit_path=None, audit_digest=None):
    d = shared.d
    ready = d.checked(shared.ROOT, {"path": path, "sha256": digest})
    r = d.read(ready)
    for n in ("metadata.json", "jobs.json"):
        d.require(d.digest(ready.parent / n) == r["evidence"][n], "Frozen v9 manifest")
    meta = d.read(ready.parent / "metadata.json")["test"]
    cohort = None
    if trial in (*SUBSET_TRIALS, RECHECK):
        audit = d.checked(shared.ROOT, {"path": audit_path, "sha256": audit_digest})
        sources = []
        for m in d.read(audit)["provenance"]["manifests"]:
            if m["name"].startswith("earthvqa"):
                continue
            manifest = d.read(d.checked(shared.ROOT, {"path": m["path"], "sha256": m["sha256"]}))
            sources.append((manifest["dataset"], manifest["split"], manifest["records"]))
        cohort = subset_cohort(meta, sources)
        d.require(
            Counter(dataset for _, dataset, _, _ in cohort) == SUBSET_COUNTS,
            "Frozen 28 task strata",
        )
        if trial == RECHECK:
            cohort = recheck_cohort(meta, sources, cohort)
            jobs = [
                dict(id=condition, partition="test", condition=condition,
                     indices=[i for i, _, _, _ in cohort])
                for condition in RECHECK_CONDITIONS
            ]
            d.require(len(cohort) == RECHECK_SCOPE["retained_test"]["AgroMind"], "Fixed recheck count")
            return ready.parent, jobs, {}, meta, cohort
        jobs = subset_jobs(cohort)
    else:
        jobs = jobs_for(meta, d.read(ready.parent / "jobs.json"))
    scope, _ = settings(trial)
    d.require(
        Counter(
            {k: sum(len(j["indices"]) for j in jobs if j["condition"] == k) for k in CONDITIONS}
        )
        == {k: sum(scope["retained_test"].values()) for k in CONDITIONS},
        "Complete per-condition coverage",
    )
    donors = wrong_image_map(meta, cohort)
    return ready.parent, jobs, donors, meta, cohort


def planned_inputs(c):
    audit = c.get("test_cache_audit", {})
    return _inputs(
        c["prepared"]["path"],
        c["prepared"]["sha256"],
        c.get("experiment_id", TRIAL),
        audit.get("path"),
        audit.get("sha256"),
    )


def inputs(c):
    directory, jobs, donors, meta, cohort = planned_inputs(c)
    if cohort is not None:
        shared.d.require(c["cohort_sha256"] == cohort_digest(cohort), "Registered subset selection")
    return directory, jobs, donors, meta


@lru_cache(maxsize=1)
def test_samples(path, digest):
    from agrimoe.data.mmap_cache import load_private_mmap_cache

    return load_private_mmap_cache(shared.d.checked(shared.ROOT, {"path": path, "sha256": digest}))[
        "samples"
    ]


def aggregate(c, path):
    from collections import Counter

    from agrimoe.data.mmap_cache import load_private_mmap_cache
    from agrimoe.evaluation.formal_vlm import holm_bonferroni, score_prediction_rows
    from scripts.aggregate_agrimoe_direct_residual_formal_v1 import compact_metrics
    from scripts.aggregate_agrimoe_paper_campaign_v1 import cluster_interval, native_value
    from scripts.external_compound_identity import for_scoring_rows
    from scripts.train_agrimoe_lora_scale_v1 import verify_seal

    d = shared.d
    d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU aggregation required")
    root = validate(c, True)
    seal = verify_seal(root, "measurement_seal.json")
    d.require(d.digest(path) == seal["registration.json"], "Final registration binding")
    _, jobs, _, meta = inputs(c)
    scope, budget = settings(c["experiment_id"])
    counts = scope["retained_test"]
    conditions = RECHECK_CONDITIONS if c["experiment_id"] == RECHECK else CONDITIONS
    chosen = {i for j in jobs if j["condition"] == conditions[0] for i in j["indices"]}
    cache = load_private_mmap_cache(d.checked(shared.ROOT, c["test_cache"]))

    def collect_predictions(out, names, outer_seal, expected):
        result = {}
        for job in names:
            folder = out / job
            d.require(
                d.digest(folder / "measurement_seal.json")
                == outer_seal[job + "/measurement_seal.json"],
                "Nested measurement seal",
            )
            verify_seal(folder, "measurement_seal.json")
            receipt = d.read(folder / "receipt.json")
            audit = d.read(folder / "audit.json")
            d.require(
                receipt["exit_code"] == 0
                and audit["status"] == "JOB_EVIDENCE_AUDIT_PASS"
                and audit["measurement_seal_sha256"] == outer_seal[job + "/measurement_seal.json"],
                "Passed job audit",
            )
            rows = shared.read_rows(folder / "private_predictions.jsonl")
            d.require(len(rows) == audit["requests"], "Audited row count")
            if expected:
                if job in c["resume_inheritance"]["jobs"]:
                    d.require(
                        d.digest(folder / "inheritance.json")
                        == outer_seal[job + "/inheritance.json"],
                        "Jointly sealed inheritance",
                    )
                    controller.verify_inherited_job(c, path, folder, job)
                for name in ("audit.json", "receipt.json"):
                    d.require(
                        d.digest(folder / name) == outer_seal[job + "/" + name],
                        "Jointly sealed job evidence",
                    )
                d.require(
                    receipt["config_sha256"]
                    == (
                        inherited_registration(c, job)
                        if job in c["resume_inheritance"]["jobs"]
                        else d.digest(path)
                    )
                    and [r["record_index"] for r in rows] == expected[job],
                    "New job identity",
                )
            for r in rows:
                i = r["record_index"]
                if i not in chosen:
                    continue
                d.require(
                    i not in result and r["sample_id"] == meta[i]["sample_id"], "One matched row"
                )
                result[i] = r["prediction"]
        d.require(set(result) == chosen, "Full four-dataset cohort")
        return result

    baseline_seal = d.read(SOURCE / "measurement_seal.json")
    reference = collect_predictions(
        SOURCE, [f"test_{i:02d}" for i in range(48)], baseline_seal, None
    )
    metrics, comparisons, baseline_rows = {}, {}, {}
    ids = {ds: sorted(i for i in chosen if meta[i]["dataset"] == ds) for ds in counts}
    history = d.read(SOURCE / "audit_summary.json")["metrics"]
    for condition in ("correct", *conditions):
        schedule = {j["id"]: j["indices"] for j in jobs if j["condition"] == condition}
        pred = (
            reference
            if condition == "correct"
            else collect_predictions(root, schedule, seal, schedule)
        )
        metrics[condition] = {}
        for ds, positions in ids.items():
            rows = [
                {
                    **cache["records"][i],
                    "reference": cache["samples"][i].answer,
                    "prediction": pred[i],
                }
                for i in positions
            ]
            d.require(Counter(r["dataset"] for r in rows) == {ds: counts[ds]}, "Cache dataset")
            scored = score_prediction_rows(for_scoring_rows(rows))
            metrics[condition][ds] = compact_metrics(scored)
            values = [native_value(ds, r) for r in scored["per_sample"]]
            if condition == "correct":
                d.require(
                    c["experiment_id"] in (*SUBSET_TRIALS, RECHECK)
                    or all(
                        metrics[condition][ds][k] == history[ds][k]
                        for k in ("micro", "macro_task", "bbox")
                    ),
                    "Frozen baseline recomputation",
                )
                baseline_rows[ds] = values
            else:
                comparisons[f"{condition}/{ds}"] = cluster_interval(
                    values,
                    baseline_rows[ds],
                    [
                        (r["task_category"], meta[i]["visual_sha256"])
                        for r, i in zip(rows, positions)
                    ],
                    macro=ds != "AgMMU",
                )
    holm = holm_bonferroni({k: v["two_sided_p"] for k, v in comparisons.items()})
    audit_requests = sum(d.read(root / j["id"] / "audit.json")["requests"] for j in jobs)
    forwards = sum(d.read(root / j["id"] / "audit.json")["generation_lm_forwards"] for j in jobs)
    inherited = c["resume_inheritance"]["jobs"]
    elapsed = c.get("prior_worker_seconds", 0) + sum(
        d.read(root / j["id"] / "receipt.json")["elapsed_seconds"]
        for j in jobs
        if j["id"] not in inherited
    )
    for filename, digest in seal.items():
        if filename.startswith("admission_deferrals/"):
            elapsed += d.read(root / filename)["elapsed_seconds"]
    reused = sum(d.read(root / j / "audit.json")["requests"] for j in inherited)
    d.require(
        audit_requests == budget["generation_requests"]
        and forwards <= budget["generation_lm_forwards_max"]
        and elapsed <= budget["total_gpu_seconds"],
        "Final budget",
    )
    shared.durable_json(
        root / "audit_summary.json",
        {
            "status": "CPU_EVIDENCE_AUDIT_PASS",
            "experiment_id": c["experiment_id"],
            "cohort": scope,
            "cohort_sha256": c.get("cohort_sha256"),
            "metrics": metrics,
            "paired_intervention_minus_correct": comparisons,
            "holm": holm,
            "new_requests": audit_requests - reused,
            "inherited_requests": reused,
            "audited_requests": audit_requests,
            "generation_lm_forwards": forwards,
            "worker_wall_seconds": elapsed,
            "optimizer_updates": 0,
            "checkpoint": c["model_freeze"],
            "baseline_v9": c["baseline_files"],
            "independent_confirmation": False,
            "retrained_ablation": False,
        },
    )
    lines = [
        "# AgroMind 固定 v9 权重视觉前缀复查" if c["experiment_id"] == RECHECK
        else "# 四数据集固定 v9 权重推理消融",
        "",
        "差值为干预减正确图像基线；不是重训消融。",
        "每任务 32 条保留集样本，排除 v6 的缓存图像，仅用于复查。"
        if c["experiment_id"] == RECHECK else "每任务 64 条分层子集，分数不替换全量主表。"
        if c["experiment_id"] in SUBSET_TRIALS
        else "完整四数据集。",
        "",
        "| 条件 | 数据集 | N | 主指标 (%) | 差值 (pp) | 95% CI (pp) | Holm p |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for cond, sets in metrics.items():
        for ds, m in sets.items():
            score = m["micro" if ds == "AgMMU" else "macro_task"][
                "token_f1" if ds in ("CDDM", "PlantExpertVQA") else "task_correct"
            ]
            k = f"{cond}/{ds}"
            x = comparisons.get(k)
            contrast = (
                f"{100 * x['difference']:+.2f} | "
                f"[{100 * x['ci95_lower']:+.2f}, {100 * x['ci95_upper']:+.2f}] | "
                f"{holm[k]['adjusted_p']:.4g}"
                if x
                else "— | — | —"
            )
            lines.append(
                f"| {cond} | {ds} | {m['sample_count']:,} | {100 * score:.2f} | {contrast} |"
            )
    if c["experiment_id"] == RECHECK:
        lines.extend([
            "", "| 任务 | N | 完整前缀 (%) | 视觉置零 (%) | 移除前缀 (%) |",
            "|---|---:|---:|---:|---:|",
        ])
        task_metrics = {k: m["AgroMind"]["per_task"] for k, m in metrics.items()}
        for task, row in sorted(task_metrics["correct"].items()):
            scores = [
                f"{100 * task_metrics[k][task]['task_correct']:.2f}"
                for k in ("correct", "zero_visual", "no_prefix")
            ]
            lines.append(f"| {task} | {row['sample_count']} | " + " | ".join(scores) + " |")
    with (root / "paper_tables.md").open("x") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    controller.main()
