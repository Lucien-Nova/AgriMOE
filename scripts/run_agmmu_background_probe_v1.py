"""Evaluate v9 with the released AgMMU background and its sealed baseline."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from scripts import compare_agrimoe_short_decode_v1 as d

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def prepare(config, root):
    if config.get("per_image"):
        from scripts import agrimoe_agmmu_per_image_v1

        agrimoe_agmmu_per_image_v1.prepare(config, root)
        return
    source = Path(config["paper_run"])
    seal = d.read(d.checked(ROOT, config["paper_seal"]))
    registration = d.read(
        d.checked(
            source,
            {
                "path": "registration.json",
                "sha256": seal["registration.json"],
            },
        )
    )
    prepared = d.checked(ROOT, registration["prepared"])
    metadata = d.read(
        d.checked(
            prepared.parent,
            {
                "path": "metadata.json",
                "sha256": d.read(prepared)["evidence"]["metadata.json"],
            },
        )
    )["test"]
    manifest = d.read(d.checked(ROOT, config["retained_manifest"]))["records"]
    annotations = d.read(d.checked(ROOT, config["annotations"]))
    backgrounds = {str(row["faq-id"]): row["question_background"].strip() for row in annotations}
    ids = {
        f"AgMMU::filtered_eval::{row['question_id']}": str(row["question_id"]) for row in manifest
    }
    selected = {i: row for i, row in enumerate(metadata) if row["dataset"] == "AgMMU"}
    d.require(
        len(selected) == len(ids) == config["sample_count"]
        and {r["sample_id"] for r in selected.values()} == set(ids),
        "Exact AgMMU cohort",
    )
    baseline = {}
    for shard in range(48):
        start = shard * len(metadata) // 48
        end = (shard + 1) * len(metadata) // 48
        indices = {i for i in selected if start <= i < end}
        if not indices:
            continue
        folder = source / f"test_{shard:02d}"
        key = f"{folder.name}/measurement_seal.json"
        files = d.read(d.checked(source, {"path": key, "sha256": seal[key]}))
        rows = read_jsonl(
            d.checked(
                folder,
                {
                    "path": "private_predictions.jsonl",
                    "sha256": files["private_predictions.jsonl"],
                },
            )
        )
        baseline.update({r["record_index"]: r for r in rows if r["record_index"] in indices})
    d.require(set(baseline) == set(selected), "All selected predictions sealed")
    cases = []
    for index, meta in selected.items():
        row = baseline[index]
        sample_id = meta["sample_id"]
        background = backgrounds[ids[sample_id]]
        d.require(
            bool(background)
            and all(
                row[key] == meta[key] for key in ("sample_id", "prompt_sha256", "visual_sha256")
            ),
            "Baseline input identity",
        )
        cases.append(
            {**meta, "index": index, "background": background, "baseline": row["prediction"]}
        )
    d.write(root / "private_cases.json", cases)
    cache = Path(registration["test_cache"]["path"])
    d.checked(ROOT, registration["test_cache_audit"])
    d.require(cache.is_file(), "Registered cache exists")
    d.write(
        root / "prepared.json",
        {
            "case_sha256": d.digest(root / "private_cases.json"),
            "cache_size": cache.stat().st_size,
            "cache_mtime_ns": cache.stat().st_mtime_ns,
            "paper_registration_sha256": seal["registration.json"],
        },
    )


def run_worker(config, root, shard):
    import torch

    from agrimoe.data.mmap_cache import load_private_mmap_cache
    from agrimoe.data.stage4_cache import atomic_write_json
    from agrimoe.evaluation.formal_vlm import parse_choice_answer
    from scripts import agrimoe_lora_scale_data_v1 as data
    from scripts.agrimoe_deterministic_update_v1 import strict_determinism
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_paper_campaign_v1 import plain_controls
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    uuid = config["gpu_uuids"][shard]
    d.require(os.environ.get("CUDA_VISIBLE_DEVICES") == uuid, "Registered GPU")
    check_gpu_resource(
        dict(gpu_uuid=uuid, min_free_bytes=24 * 1024**3, require_no_compute_apps=True)
    )
    props = torch.cuda.get_device_properties(0)
    d.require(torch.cuda.device_count() == 1 and normalized_uuid(props.uuid) == uuid, "GPU binding")
    torch.cuda.set_per_process_memory_fraction(20 * 1024**3 / props.total_memory)
    torch.set_num_threads(1)

    output = root / f"worker_{shard}"
    output.mkdir(exist_ok=False)
    prepared = d.read(root / "prepared.json")
    cases = d.read(
        d.checked(root, {"path": "private_cases.json", "sha256": prepared["case_sha256"]})
    )
    cases = cases[shard :: len(config["gpu_uuids"])]
    total = len(cases)

    def progress(phase, completed=0):
        atomic_write_json(
            output / "progress.json", dict(phase=phase, completed=completed, total=total)
        )

    progress("cache")
    registration = d.read(
        d.checked(
            Path(config["paper_run"]),
            {
                "path": "registration.json",
                "sha256": prepared["paper_registration_sha256"],
            },
        )
    )
    cache_path = Path(registration["test_cache"]["path"])
    stat = cache_path.stat()
    d.require(
        (stat.st_size, stat.st_mtime_ns) == (prepared["cache_size"], prepared["cache_mtime_ns"]),
        "Cache changed after preparation",
    )
    cache = load_private_mmap_cache(cache_path)
    progress("model")
    with strict_determinism():
        frozen = d.read(d.checked(ROOT, registration["model_freeze"]))
        balance = d.read(d.checked(ROOT, frozen["source_registration"]))
        reg, rec, _, _, _, _ = data.base_inputs(balance)
        model, collator, crop, blind = d.load_model(reg, rec, Path(balance["asset_root"]))
        bank = torch.load(
            d.checked(ROOT, frozen["checkpoint"]), map_location="cpu", weights_only=False
        )
        d.restore_bank(model, bank["trainable_model"])
        del bank
        model.requires_grad_(False).eval()
        before = fingerprint(model.state_dict())
        controls = plain_controls(model)
        expected = d.read(Path(frozen["completed_run"]) / "candidate/final_runtime.json")
        d.require(
            before == expected["after_model"] and controls["runtime"] == expected["after_controls"],
            "Exact selected full checkpoint and runtime",
        )
        visual_encoder = None
        if config.get("per_image"):
            from scripts.agrimoe_agmmu_per_image_v1 import PerImageEncoder

            d.require(before == prepared["background_model_sha256"], "Same model as paired arm")
            progress("visual_encoder")
            visual_encoder = PerImageEncoder(
                config, registration["test_cache_audit"], torch.device("cuda:0")
            )
        progress("generating")
        predictions = output / "private_predictions.jsonl"
        with predictions.open("x", buffering=1) as stream:
            for position, case in enumerate(cases, 1):
                index = case["index"]
                sample, record = cache["samples"][index], cache["records"][index]
                d.require(
                    sample.stage2.sample_id == record["sample_id"] == case["sample_id"]
                    and visual_sha(sample) == case["visual_sha256"]
                    and d.prompt_hash(sample.question) == case["prompt_sha256"]
                    and sample.answer_mode == "choice",
                    "Exact sealed baseline input",
                )
                question = f"Background: {case['background']}\n\n{sample.question}"
                if visual_encoder is not None:
                    d.require(
                        d.prompt_hash(question) == case["background_prompt_sha256"]
                        and sample.answer.strip() == case["source_answer"],
                        "Identical background prompt and reference",
                    )
                    sample = visual_encoder.encode(sample, record, case)
                clean = replace(
                    sanitize_sample(sample, format_question=False),
                    question=question,
                    answer="__INFERENCE_ONLY__",
                )
                batch = collator([clean]).to("cuda:0")
                blind.assert_label_blind(batch)
                d.require(
                    batch.questions == (question,)
                    and batch.answers == ("__INFERENCE_ONLY__",)
                    and torch.equal(
                        batch.stage2.visual_tokens[0].cpu(), sample.stage2.visual_tokens
                    ),
                    "Actual prompt and visual tensor",
                )
                crop.mode_guard(model)
                seed_everything(20261117 + index)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    (answer,) = model.generate(batch, max_new_tokens=96, min_new_tokens=1)
                letters, options = sample.valid_letters, sample.options
                parsed = [
                    parse_choice_answer(value, valid_letters=letters, options=options)
                    for value in (sample.answer, case["baseline"], answer)
                ]
                reference, baseline, candidate = parsed
                if visual_encoder is not None:
                    reference = case["reference_letter"]
                d.require(bool(reference and baseline), "Frozen choice and reference parse")
                row = dict(
                    sample_id=case["sample_id"],
                    task=record["task_category"],
                    baseline_correct=baseline == reference,
                    correct=candidate == reference,
                    parsed=bool(candidate),
                    prediction=answer,
                    prompt_sha256=d.prompt_hash(question),
                )
                if visual_encoder is not None:
                    row.update(
                        images=len(case["image_paths"]),
                        visual_tokens=len(sample.stage2.visual_tokens),
                        visual_sha256=visual_sha(sample),
                    )
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                progress("generating", position)
        d.require(
            fingerprint(model.state_dict()) == before and plain_controls(model) == controls,
            "Frozen model and runtime",
        )
        if visual_encoder is not None:
            visual_encoder.verify_frozen()
    d.write(
        output / "receipt.json",
        dict(
            status="COMPLETE",
            sample_count=total,
            prediction_sha256=d.digest(predictions),
            model_sha256=before,
            **(
                {"stage1_sha256": visual_encoder.initial_sha256}
                if visual_encoder is not None
                else {}
            ),
        ),
    )
    progress("complete", total)


def summarize(config, root):
    cases = d.read(root / "private_cases.json")
    tasks = defaultdict(Counter)
    overall = Counter()
    model_hashes = set()
    stage1_hashes = set()
    for shard in range(len(config["gpu_uuids"])):
        folder = root / f"worker_{shard}"
        receipt = d.read(folder / "receipt.json")
        model_hashes.add(receipt["model_sha256"])
        if config.get("per_image"):
            stage1_hashes.add(receipt["stage1_sha256"])
        predictions = read_jsonl(
            d.checked(
                folder,
                {
                    "path": "private_predictions.jsonl",
                    "sha256": receipt["prediction_sha256"],
                },
            )
        )
        d.require(
            [r["sample_id"] for r in predictions]
            == [c["sample_id"] for c in cases[shard :: len(config["gpu_uuids"])]],
            "Exact shard coverage",
        )
        for row in predictions:
            before, after = row["baseline_correct"], row["correct"]
            counts = dict(
                samples=1,
                baseline_correct=int(before),
                background_correct=int(after),
                wrong_to_right=int(not before and after),
                right_to_wrong=int(before and not after),
                background_parse_failures=int(not row["parsed"]),
            )
            tasks[row["task"]].update(counts)
            overall.update(counts)
    d.require(
        len(model_hashes) == 1
        and overall["samples"] == config["sample_count"]
        and (
            len(stage1_hashes) == 1
            if config.get("per_image")
            else overall["baseline_correct"] == 333
        ),
        "Known official baseline and frozen model",
    )

    def metrics(counts):
        n = counts["samples"]
        return {
            **counts,
            "baseline_accuracy": counts["baseline_correct"] / n,
            "background_accuracy": counts["background_correct"] / n,
            "difference_pp": 100 * (counts["background_correct"] - counts["baseline_correct"]) / n,
        }

    summary = dict(
        status="COMPLETE",
        scope=config["scope"],
        optimizer_updates=0,
        overall=metrics(overall),
        by_task={k: metrics(v) for k, v in sorted(tasks.items())},
    )
    if config.get("per_image"):
        summary["condition"] = "per_image_tokens_vs_contact_sheet_with_identical_background"
        summary["scoring"] = (
            "source reference option mapped by exact text; frozen prediction parser"
        )
        summary["projected_full_retained_correct"] = config["full_baseline_correct"] + (
            overall["background_correct"] - overall["baseline_correct"]
        )
    d.write(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("action", choices=["prepare", "worker", "summarize"])
    parser.add_argument("--shard", type=int, choices=range(3))
    args = parser.parse_args()
    config = d.read(
        d.checked(ROOT, {"path": str(args.config.resolve()), "sha256": args.config_sha256})
    )
    root = ROOT / config["output_dir"]
    if args.action == "prepare":
        root.mkdir(exist_ok=False)
        (root / "registration.json").write_bytes(args.config.read_bytes())
        prepare(config, root)
    elif args.action == "worker":
        d.require(args.shard is not None, "A shard is required for a worker")
        d.require(
            d.digest(root / "registration.json") == args.config_sha256, "Prepared registration"
        )
        run_worker(config, root, args.shard)
    else:
        d.require(
            d.digest(root / "registration.json") == args.config_sha256, "Prepared registration"
        )
        summarize(config, root)


if __name__ == "__main__":
    main()
