"""Paired no-update coordinate-format diagnostic on the existing BD subset."""
from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path

from agrimoe.evaluation.formal_vlm import score_prediction_rows
from scripts import agrimoe_four_dataset_ablation_v1 as ablation
from scripts import compare_agrimoe_short_decode_v1 as d

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_FORMAT = (
    "Answer with only [xmin, ymin, xmax, ymax] using normalized coordinates."
)
DECIMAL_FORMAT = (
    "Output exactly four decimal numbers separated by commas, without brackets, "
    "labels, units, or explanation. Use fractions from 0 to 1, not pixels or percentages. "
    "Give the left edge, top edge, right edge, and bottom edge in that order. "
    "The left edge must be smaller than the right edge, and the top edge smaller than the bottom edge."
)


def decimal_prompt(question):
    if not question.endswith(ORIGINAL_FORMAT):
        raise ValueError("Expected the frozen bounding-box format instruction")
    return question[: -len(ORIGINAL_FORMAT)] + DECIMAL_FORMAT


def box_metrics(rows):
    scores = score_prediction_rows(rows)
    return {
        **scores["bbox"],
        "parsed_count": sum(not row["parse_failure"] for row in scores["per_sample"]),
    }


def run(registration, digest):
    import torch

    from agrimoe.data.mmap_cache import load_private_mmap_cache
    from agrimoe.data.stage4_cache import atomic_write_json
    from scripts import agrimoe_lora_scale_data_v1 as data
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_deterministic_update_v1 import strict_determinism
    from scripts.agrimoe_paper_campaign_v1 import plain_controls
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint, tree_digest
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    d.require(d.digest(registration) == digest, "Immutable registration")
    c = d.read(registration)
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    d.require(c["source_tree_sha256"] == tree_digest(), "Committed source")
    uuid = c["gpu_uuid"]
    d.require(os.environ.get("CUDA_VISIBLE_DEVICES") == uuid, "Registered GPU")
    check_gpu_resource(
        dict(
            gpu_uuid=uuid, min_free_bytes=24 * 1024 ** 3, require_no_compute_apps=False
        )
    )
    props = torch.cuda.get_device_properties(0)
    d.require(
        normalized_uuid(props.uuid) == uuid and torch.cuda.device_count() == 1,
        "GPU binding",
    )
    torch.cuda.set_per_process_memory_fraction(20 * 1024 ** 3 / props.total_memory)
    torch.set_num_threads(1)
    root = ROOT / c["output_dir"]
    root.mkdir(exist_ok=False)
    (root / "registration.json").write_bytes(registration.read_bytes())
    atomic_write_json(
        root / "progress.json", {"phase": "loading", "completed": 0, "total": 20}
    )
    source = d.read(d.checked(ROOT, c["ablation_registration"]))
    _, _, _, meta, cohort = ablation.planned_inputs(source)
    d.require(
        ablation.cohort_digest(cohort) == source["cohort_sha256"],
        "Frozen source cohort",
    )
    cache = load_private_mmap_cache(d.checked(ROOT, source["test_cache"]))
    chosen = [
        (i, sample_id)
        for i, dataset, task, sample_id in cohort
        if dataset == "AgroMind"
        and task == "BD"
        and cache["records"][i]["answer_mode"] == "bbox"
    ]
    d.require(len(chosen) == 20, "Registered 20 bounding boxes")
    predictions = {"original": [], "explicit_decimal": []}
    with strict_determinism():
        frozen = d.read(d.checked(ROOT, source["model_freeze"]))
        balance = d.read(d.checked(ROOT, frozen["source_registration"]))
        reg, rec, _, _, _, _ = data.base_inputs(balance)
        model, collator, crop, blind = d.load_model(
            reg, rec, Path(balance["asset_root"])
        )
        bank = torch.load(
            d.checked(ROOT, frozen["checkpoint"]),
            map_location="cpu",
            weights_only=False,
        )
        d.restore_bank(model, bank["trainable_model"])
        del bank
        before = fingerprint(model.state_dict())
        controls = plain_controls(model)
        expected = d.read(
            Path(frozen["completed_run"]) / "candidate/final_runtime.json"
        )
        d.require(
            before == expected["after_model"]
            and controls["runtime"] == expected["after_controls"],
            "Exact v9",
        )
        for position, (i, sample_id) in enumerate(chosen, 1):
            sample = cache["samples"][i]
            d.require(
                sample.stage2.sample_id == sample_id == meta[i]["sample_id"]
                and visual_sha(sample) == meta[i]["visual_sha256"]
                and d.prompt_hash(sample.question) == meta[i]["prompt_sha256"],
                "Original input",
            )
            clean = replace(
                sanitize_sample(sample, format_question=False),
                answer="__INFERENCE_ONLY__",
            )
            for condition in predictions:
                question = (
                    decimal_prompt(clean.question)
                    if condition == "explicit_decimal"
                    else clean.question
                )
                batch = collator([replace(clean, question=question)]).to("cuda:0")
                blind.assert_label_blind(batch)
                crop.mode_guard(model)
                seed_everything(20261117 + i)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    answer = model.generate(batch, max_new_tokens=96, min_new_tokens=1)[
                        0
                    ]
                predictions[condition].append(
                    {
                        **cache["records"][i],
                        "sample_id": sample_id,
                        "reference": sample.answer,
                        "prediction": answer,
                    }
                )
            atomic_write_json(
                root / "progress.json",
                {"phase": "generating", "completed": position, "total": 20},
            )
        d.require(
            fingerprint(model.state_dict()) == before
            and plain_controls(model) == controls,
            "Frozen model",
        )
    summary = {name: box_metrics(rows) for name, rows in predictions.items()}
    d.require(
        all(row["sample_count"] == 20 for row in summary.values()),
        "20 scored references",
    )
    d.require(
        summary["original"]["parsed_count"] == 0, "Historical baseline parse replay"
    )
    atomic_write_json(root / "private_predictions.json", predictions)
    atomic_write_json(
        root / "summary.json",
        dict(status="COMPLETE_EXPLORATORY", optimizer_updates=0, metrics=summary),
    )
    seal_directory(
        root,
        "measurement_seal.json",
        ["registration.json", "private_predictions.json", "summary.json"],
    )
    atomic_write_json(
        root / "progress.json", {"phase": "complete", "completed": 20, "total": 20}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    args = parser.parse_args()
    run(args.config.resolve(), args.config_sha256)
