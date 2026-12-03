"""CPU evidence audit, frozen scoring and descriptive statistics for the paper queue."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import agrimoe_paper_campaign_v1 as p
from scripts.agrimoe_replay_evidence_v2 import durable_json


def cluster_interval(candidate, baseline, groups, *, repeats=10000, seed=20261117, macro=True):
    """Resample visual-identity clusters within tasks; never count same-image QAs as seeds."""
    d = p.d
    d.require(len(candidate) == len(baseline) == len(groups) > 0, "Matched cluster observations")
    strata = defaultdict(lambda: defaultdict(list))
    for a, b, (task, image) in zip(candidate, baseline, groups):
        strata[task][image].append(float(a) - float(b))
    rng = np.random.default_rng(seed)
    draws = np.zeros(repeats)
    means = []
    sizes = []
    for images in strata.values():
        totals = np.array([sum(v) for v in images.values()])
        counts = np.array([len(v) for v in images.values()])
        values = np.empty(repeats)
        for start in range(0, repeats, 64):
            chosen = rng.integers(0, len(totals), size=(min(64, repeats - start), len(totals)))
            values[start : start + len(chosen)] = totals[chosen].sum(1) / counts[chosen].sum(1)
        means.append(float(totals.sum() / counts.sum()))
        sizes.append(int(counts.sum()))
        draws += values * (1 if macro else counts.sum())
    draws /= len(strata) if macro else sum(sizes)
    observed = float(np.mean(means) if macro else np.average(means, weights=sizes))
    low, high = np.quantile(draws, [0.025, 0.975])
    pv = min(
        1.0,
        2
        * min(
            (np.count_nonzero(draws <= 0) + 1) / (repeats + 1),
            (np.count_nonzero(draws >= 0) + 1) / (repeats + 1),
        ),
    )
    return {
        "difference": observed,
        "ci95_lower": float(low),
        "ci95_upper": float(high),
        "two_sided_p": float(pv),
        "repeats": repeats,
        "cluster": "cached visual identity within task",
        "independent_training_seed_inference": False,
        "macro_task": macro,
    }


def read_predictions(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def native_value(dataset, scored):
    return scored["token_f1"] if dataset in ("CDDM", "PlantExpertVQA") else scored["task_correct"]


def aggregate(c, path):
    if c.get("experiment_id") in {"agrimoe_four_dataset_ablation_20261201_v1", "agrimoe_four_dataset_ablation_20261201_v2", "agrimoe_four_dataset_ablation_20261202_v3", "agrimoe_four_dataset_ablation_20261202_v4", "agrimoe_four_dataset_ablation_20261202_v5", "agrimoe_four_dataset_ablation_20261202_v6", "agrimoe_agromind_prefix_recheck_20261203_v1"}:
        from scripts import agrimoe_four_dataset_ablation_v1 as ablation

        return ablation.aggregate(c, path)

    import os

    import torch

    from agrimoe.data.mmap_cache import load_private_mmap_cache
    from agrimoe.evaluation import formal_vlm as scorer
    from scripts.aggregate_agrimoe_direct_residual_formal_v1 import compact_metrics
    from scripts.evaluate_uft_r2s_w24_development_answer_modes import _primary_summary
    from scripts.external_compound_identity import for_scoring_rows
    from scripts.train_agrimoe_lora_scale_v1 import verify_seal

    d = p.d
    d.require(
        os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU scoring after all measurements"
    )
    root = p.validate(c, True)
    directory, jobs = p.prepared(c)
    d.require(
        not (root / "failure.json").exists() and not (root / "audit_summary.json").exists(),
        "No failed or repeated final scoring",
    )
    verify_seal(root, "measurement_seal.json")
    d.require(d.digest(path) == d.digest(root / "registration.json"), "Unchanged registration")
    predictions = {}
    requests = forwards = 0
    for job in jobs:
        out = root / job["id"]
        receipt = d.read(out / "receipt.json")
        inherited = job["id"] == "dev_correct" and c.get("baseline_inheritance") is not None
        resumed = job["id"] in c.get("resume_inheritance", {}).get("jobs", {})
        if inherited:
            from scripts.agrimoe_paper_campaign_v2 import verify_inheritance

            verify_inheritance(c, path, out, receipt)
        if resumed:
            if c.get("experiment_id") == "agrimoe_paper_final_20261126_v7":
                from scripts.agrimoe_paper_campaign_v7 import verify_inherited_job
            else:
                from scripts.agrimoe_paper_campaign_v3 import verify_inherited_job

            verify_inherited_job(c, path, out, job["id"])
        d.require(
            receipt["exit_code"] == 0
            and (inherited or resumed or receipt["config_sha256"] == d.digest(path))
            and receipt["gpu_uuid"] in p.GPU_UUIDS
            and 0 <= receipt["elapsed_seconds"] <= p.BUDGET["seconds_per_job"],
            "Real bounded receipt",
        )
        verify_seal(out, "measurement_seal.json")
        audit = p.audit_job(c, root, job, receipt)
        d.require(audit == d.read(out / "audit.json"), "Job audit drift")
        requests += audit["requests"]
        forwards += audit["generation_lm_forwards"]
        predictions[job["id"]] = read_predictions(out / "private_predictions.jsonl")
    d.require(
        requests == p.BUDGET["generation_requests"]
        and forwards <= p.BUDGET["generation_lm_forwards_max"],
        "Exact final workload",
    )
    cache = load_private_mmap_cache(d.checked(p.ROOT, c["test_cache"]))
    dev = torch.load(directory / "private_dev.pt", map_location="cpu", weights_only=False)
    metadata = d.read(directory / "metadata.json")
    ordered = [row for j in jobs if j["partition"] == "test" for row in predictions[j["id"]]]
    ordered.sort(key=lambda r: r["record_index"])
    d.require(
        [r["record_index"] for r in ordered] == list(range(188743)),
        "Every retained record exactly once",
    )
    rows = [
        {**ref, "reference": sample.answer, "prediction": pred["prediction"]}
        for ref, sample, pred in zip(cache["records"], cache["samples"], ordered)
    ]
    metrics = {}
    corpus = {}
    scored_by_dataset = {}
    resources = c["metrics_resources"]
    bert = resources["bert"]
    nltk = resources["nltk"]
    for name, h in bert["files"].items():
        d.checked(p.ROOT, {"path": str(Path(bert["path"]) / name), "sha256": h})
    for name, h in nltk["files"].items():
        d.checked(p.ROOT, {"path": str(Path(nltk["path"]) / "corpora" / name), "sha256": h})
    for dataset in p.COUNTS:
        selected = [r for r in rows if r["dataset"] == dataset]
        scored = scorer.score_prediction_rows(for_scoring_rows(selected))
        scored_by_dataset[dataset] = scored["per_sample"]
        metrics[dataset] = compact_metrics(scored)
        metrics[dataset]["by_answer_mode"] = {
            mode: compact_metrics(
                scorer.score_prediction_rows(
                    for_scoring_rows([r for r in selected if r["answer_mode"] == mode])
                )
            )
            for mode in sorted({r["answer_mode"] for r in selected})
        }
        if dataset in ("CDDM", "PlantExpertVQA"):
            pred = [r["prediction"] for r in selected]
            refs = [r["reference"] for r in selected]
            bert_values = scorer.bertscore_f1(
                pred, refs, model_path=bert["path"], device="cpu", batch_size=32
            )
            corpus[dataset] = {
                "bleu4_0_100": scorer.corpus_bleu_4(pred, refs),
                "meteor": scorer.corpus_meteor(pred, refs, nltk_data_root=nltk["path"]),
                "cider_d": scorer.cider_d(pred, refs)["score"],
                "bertscore_f1": float(np.mean(bert_values)),
                "scope": "all registered dataset rows including short; CPU frozen metric encoder",
                "bertscore_cpu_encoder_forwards": 2 * ((len(pred) + 31) // 32),
            }
    dev_scores = {}
    dev_stats = {}
    for condition in p.CONDITIONS:
        predicted = predictions["dev_" + condition]
        selected = [
            {**ref, "prediction": r["prediction"]} for ref, r in zip(dev["references"], predicted)
        ]
        s = scorer.score_prediction_rows(selected)
        dev_scores[condition] = {"scores": compact_metrics(s), "primary": _primary_summary(s)}
        if condition == "correct":
            base = s["per_sample"]
        else:

            def primary(x):
                return x["token_f1"] if x["answer_mode"] == "generation" else x["task_correct"]

            dev_stats[condition] = cluster_interval(
                [primary(x) for x in base],
                [primary(x) for x in s["per_sample"]],
                [
                    (str(r["dataset"]) + "::" + str(r["task_category"]), m["visual_sha256"])
                    for r, m in zip(dev["references"], metadata["dev"])
                ],
            )
    external = []
    comparisons = {}
    reference_map = {p.identity(r): r for r in rows}
    image_map = {p.identity(r): m["visual_sha256"] for r, m in zip(rows, metadata["test"])}
    for spec in c["external_runs"]:
        summary = d.read(d.checked(p.ROOT, spec["summary"]))
        source = read_predictions(d.checked(p.ROOT, spec["predictions"]))
        d.require(
            len(source) == len(reference_map) == 188743
            and {p.identity(r) for r in source} == set(reference_map),
            "Complete matched external cohort",
        )
        external.append(
            {
                "name": spec["name"],
                "track": spec["track"],
                "seed": spec["seed"],
                "summary": spec["summary"],
                "predictions": spec["predictions"],
                "historical_metrics_unchanged": True,
            }
        )
        for dataset in p.COUNTS:
            selected = [
                {**reference_map[p.identity(r)], "prediction": r["prediction"]}
                for r in source
                if r["dataset"] == dataset
            ]
            ext = scorer.score_prediction_rows(for_scoring_rows(selected))
            # Paired row scores do not overwrite historical external tables.
            actual = ext["micro"]["token_f1"]
            expected = summary["metrics"]["by_dataset"][dataset]["micro"]["token_f1"]
            d.require(
                abs(actual - expected) < 1e-9, "Historical external scorer/denominator mismatch"
            )
            other = {r["sample_id"]: r for r in ext["per_sample"]}
            our = scored_by_dataset[dataset]
            ordered_source = {
                json.dumps(list(p.identity(r)), ensure_ascii=False, separators=(",", ":")): r
                for r in selected
            }
            groups = [
                (r["task_category"], image_map[p.identity(ordered_source[r["sample_id"]])])
                for r in our
            ]
            key = spec["name"] + "/" + str(spec["seed"]) + "/" + dataset
            comparisons[key] = cluster_interval(
                [native_value(dataset, r) for r in our],
                [native_value(dataset, other[r["sample_id"]]) for r in our],
                groups,
                macro=dataset != "AgMMU",
            )
    from scripts import agrimoe_lora_balance_v1 as source_data
    from scripts.agrimoe_plant_name_sampling_v1 import name_slices

    frozen = d.read(d.checked(p.ROOT, c["model_freeze"]))
    balance = d.read(d.checked(p.ROOT, frozen["source_registration"]))
    _, _, _, train_records, _ = source_data.prior_data(balance)
    slices = name_slices(
        balance,
        train_records,
        dev["references"],
        {cond: predictions["dev_" + cond] for cond in p.CONDITIONS},
    )
    efficiency_rows = predictions["efficiency"][8:]
    d.require(len(efficiency_rows) == 384, "Benchmark warmup excluded;three complete repeats")
    for offset in range(128):
        d.require(
            len({efficiency_rows[offset + 128 * r]["prediction"] for r in range(3)}) == 1,
            "Repeated benchmark generations are deterministic",
        )
    latency = np.array([r["elapsed_seconds"] for r in efficiency_rows])
    setup = d.read(root / "efficiency/setup.json")
    efficiency = {
        "sample_count": 128,
        "repeats": 3,
        "warmup_requests": 8,
        "batch_size": 1,
        "e2e_mean_ms": float(latency.mean() * 1000),
        "e2e_p50_ms": float(np.median(latency) * 1000),
        "e2e_p95_ms": float(np.quantile(latency, 0.95) * 1000),
        "generation_lm_steps_per_second": sum(r["trace"]["lm"] for r in efficiency_rows)
        / float(latency.sum()),
        "prefill_mean_ms": float(np.mean([r["prefill_ms"] for r in efficiency_rows])),
        "decode_tokens_per_second": sum(r["decode_tokens"] for r in efficiency_rows)
        / (sum(r["decode_ms"] for r in efficiency_rows) / 1000),
        "gpu_name": setup["gpu_name"],
        "gpu_uuid": setup["gpu_uuid"],
        "parameters": setup["parameters"],
        "peak_reserved_bytes": d.read(root / "efficiency/runtime.json")["peak_reserved_bytes"],
        "scope": "clean-start own-model timing;no matched external efficiency comparison",
        "flops_profile": d.read(root / "efficiency/flops_profile.json"),
    }
    result = {
        "status": "CPU_EVIDENCE_AUDIT_PASS",
        "experiment_id": c["experiment_id"],
        "config_sha256": d.digest(path),
        "measurement_seal_sha256": d.digest(root / "measurement_seal.json"),
        "model_freeze": c["model_freeze"],
        "metrics": metrics,
        "corpus_metrics": corpus,
        "dev_interventions": dev_scores,
        "dev_name_slices": slices,
        "dev_cluster_statistics": dev_stats,
        "dev_holm": scorer.holm_bonferroni({k: v["two_sided_p"] for k, v in dev_stats.items()}),
        "external_unchanged": external,
        "paired_external_retained_statistics": comparisons,
        "external_holm": scorer.holm_bonferroni(
            {k: v["two_sided_p"] for k, v in comparisons.items()}
        ),
        "efficiency": efficiency,
        "actual_budget": {
            "generation_requests": requests,
            "stage2_forwards": requests,
            "generation_lm_forwards": forwards,
            "optimizer_updates": 0,
            "backward_calls": 0,
            "worker_wall_seconds": sum(
                d.read(root / j["id"] / "receipt.json")["elapsed_seconds"] for j in jobs
            ),
        },
        "independent_confirmation": False,
        "automatic_next_stage_training": False,
        "promote": False,
        "limitations": [
            "One accumulated-training checkpoint;not equal-budget TrackB or three seeds.",
            "Consumed retained population/pilot;no independent confirmation.",
            "Inference interventions;not retrained architecture ablations.",
            "Cached visual feature noise/masking is not raw-pixel weather/occlusion robustness.",
            "Unified parsing metrics are not independent official native scorer certifications.",
            "Image-cluster uncertainty is not seed variability;external tracks stay separate.",
            "Human evaluation,Stage1 probes,retraining and multi-seed training remain open.",
        ],
    }
    if c.get("baseline_inheritance"):
        result["baseline_inheritance"] = d.read(root / "dev_correct/inheritance.json")
        result["actual_budget"]["new_generation_requests"] = requests - 2283
        result["actual_budget"]["inherited_generation_requests"] = 2283
        result["actual_budget"]["prior_discarded_requests_max"] = 1
        result["actual_budget"]["prior_discarded_lm_forwards_max"] = 96
        result["actual_budget"]["prior_discarded_worker_seconds_upper_bound"] = 361
    if c.get("experiment_id") in {"agrimoe_paper_final_20261126_v6", "agrimoe_paper_final_20261126_v7", "agrimoe_paper_final_20261127_v8", "agrimoe_paper_final_20261127_v9"}:
        spec = c["resume_inheritance"]
        inherited_requests = sum(
            d.read(root / job_id / "audit.json")["requests"] for job_id in spec["jobs"]
        )
        new_seconds = sum(
            d.read(root / j["id"] / "receipt.json")["elapsed_seconds"]
            for j in jobs if j["id"] not in c.get("initial_completed_jobs", spec["jobs"])
        )
        ledger = c["recovery_accounting"]
        d.require(
            new_seconds <= c["budget"]["total_gpu_seconds"]
            and new_seconds + ledger["prior_worker_seconds_upper_bound"] <= ledger["original_gpu_seconds"],
            "Cumulative recovery budget audit",
        )
        result["resume_inheritance"] = {
            "source_run": spec["source_run"],
            "source_registration_sha256": spec["source_registration_sha256"],
            "inherited_jobs": len(spec["jobs"]),
        }
        result["actual_budget"].update(
            inherited_generation_requests=inherited_requests,
            new_generation_requests=requests - inherited_requests,
            new_worker_wall_seconds=new_seconds,
            cumulative_worker_wall_seconds_upper_bound=new_seconds + ledger["prior_worker_seconds_upper_bound"],
            prior_failed_and_interrupted_work_included=True,
        )
    durable_json(root / "audit_summary.json", result)
    # Publish scalar evidence without raw answers or predictions.
    lines = [
        "# Fixed-weight paper evaluation results",
        "",
        str(c["model_freeze"]),
        "",
        "|Dataset|N|Token F1|Task correct|Task macro correct|",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset, m in metrics.items():
        lines.append(
            f"|{dataset}|{m['sample_count']}|{m['micro']['token_f1']:.6f}|"
            f"{m['micro']['task_correct']:.6f}|{m['macro_task']['task_correct']:.6f}|"
        )
    lines.extend(
        ["", "Single fixed checkpoint;historically consumed retained data;see JSON limitations."]
    )
    with (root / "paper_tables.md").open("x") as f:
        f.write("\n".join(lines) + "\n")
    print("CPU_EVIDENCE_AUDIT_PASS;paper scalar tables sealed;no automatic training", flush=True)
