"""Rank Train-only CDDM disease names on the retained Development probe cohort."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from agrimoe.data.formal import formal_text_sha256
from agrimoe.data.stage4_cache import atomic_write_json
from scripts import agrimoe_lora_scale_data_v1 as data
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts.agrimoe_deterministic_update_v1 import strict_determinism
from scripts.agrimoe_development_repair import sanitize_sample
from scripts.agrimoe_paper_campaign_v1 import plain_controls
from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
from scripts.diagnose_agrimoe_supervision import normalized_uuid
from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint, load_module
from scripts.run_agrimoe_track_b import seed_everything
from scripts.run_cddm_layer_probe_v1 import cohort
from scripts.train_agrimoe_lora_scale_v1 import seal_directory, verify_seal
from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("free_generation", "sentence_with_image", "sentence_no_prefix", "name_with_image")


def train_inventory(train, rows, labels):
    by_id = {item.stage2.sample_id: item for item in train}
    choices = defaultdict(set)
    templates = defaultdict(Counter)
    for row in rows:
        crop, disease = labels(row)
        if disease == "healthy":
            continue
        answer = by_id["cddm::" + row["question_id"]].answer.strip()
        d.require(
            formal_text_sha256(answer) == row["answer_sha256"], "Pinned Train answer identity"
        )
        choices[crop].add(disease)
        hits = list(re.finditer(r"(?<!\w)" + re.escape(disease) + r"(?!\w)", answer, re.I))
        if len(hits) == 1:
            hit = hits[0]
            templates[crop][(answer[: hit.start()], answer[hit.end() :])] += 1
    patterns = {}
    for crop in choices:
        templates[crop].setdefault(("The disease is ", "."), 0)
        pattern, count = sorted(templates[crop].items(), key=lambda item: (-item[1], item[0]))[0]
        patterns[crop] = {"prefix": pattern[0], "suffix": pattern[1], "train_occurrences": count}
    return {crop: tuple(sorted(names)) for crop, names in choices.items()}, patterns


def load_baseline(config, dev):
    path = d.checked(ROOT, config["free_generation_seal"])
    verify_seal(path.parent, path.name)
    predictions = d.read(path.parent / "baseline_predictions.json")
    inputs = d.read(path.parent / "baseline_inputs.json")
    d.require(len(dev) == len(predictions) == len(inputs) == 2283, "Frozen Development coverage")
    d.require(
        [r["sample_id"] for r in predictions] == [item.stage2.sample_id for item in dev],
        "Same Development identities and order as free generation",
    )
    return {
        row["sample_id"]: (i, row["prediction"], inputs[i]) for i, row in enumerate(predictions)
    }


def prepare_cases(config, dev, train, layer_config, matcher):
    rows = cohort(layer_config)
    choices, patterns = train_inventory(train, rows["train"], matcher.labels)
    baseline = load_baseline(config, dev)
    concepts = sorted(
        {
            matcher.labels(row)[1]
            for split in ("cddm_train", "cddm_dev")
            for row in d.read(d.checked(ROOT, layer_config[split]))["records"]
        }
    )
    cases = []
    for row in rows["dev"]:
        crop, disease = matcher.labels(row)
        if crop not in choices or len(choices[crop]) < 2 or disease not in choices[crop]:
            continue
        sample_id = "cddm::" + row["question_id"]
        index, answer, hashes = baseline[sample_id]
        sample = dev[index]
        d.require(
            formal_text_sha256(sample.answer) == row["answer_sha256"]
            and matcher._literal(sample.answer, concepts) == disease,
            "Unambiguous source label",
        )
        clean = replace(sanitize_sample(sample), answer="__INFERENCE_ONLY__")
        d.require(
            d.prompt_hash(clean.question) == hashes["prompt_sha256"]
            and visual_sha(clean) == hashes["visual_sha256"],
            "Exact historical free-generation prompt and vision",
        )
        names = choices[crop]
        pattern = patterns[crop]
        sentences = tuple(pattern["prefix"] + name + pattern["suffix"] for name in names)
        cases.append(
            dict(
                sample_id=sample_id,
                index=index,
                crop=crop,
                label=disease,
                names=names,
                sentences=sentences,
                free_correct=matcher._literal(answer, concepts) == disease,
            )
        )
    d.require(
        len(cases) == config["samples"] and sum(c["free_correct"] for c in cases) == 66,
        "Exact eligible 127-image layer-probe cohort and baseline",
    )
    return cases, {crop: patterns[crop] for crop in sorted({r["crop"] for r in cases})}


def contrast(left, right, crops, seed):
    diff = left.astype(int) - right.astype(int)
    gained, lost = int((diff == 1).sum()), int((diff == -1).sum())
    n = gained + lost
    rng = np.random.default_rng(seed)
    strata = [diff[crops == crop] for crop in sorted(set(crops))]
    draws = sum(x[rng.integers(len(x), size=(10000, len(x)))].sum(axis=1) for x in strata)
    return {
        "difference_pp": float(100 * diff.mean()),
        "wrong_to_right": gained,
        "right_to_wrong": lost,
        "paired_95_ci_pp": (100 * np.quantile(draws, (0.025, 0.975)) / len(diff)).tolist(),
        "exact_mcnemar_p": min(
            1.0, 2 * sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2**n
        ),
    }


def summarize(rows, seed):
    crops = np.array([row["crop"] for row in rows])
    labels = np.array([row["label"] for row in rows])
    correct = {"free_generation": np.array([row["free_correct"] for row in rows])}
    correct.update(
        {arm: np.array([row["predictions"][arm] for row in rows]) == labels for arm in ARMS[1:]}
    )
    return {
        "samples": len(rows),
        "metrics": {
            arm: {"correct": int(values.sum()), "accuracy": float(values.mean())}
            for arm, values in correct.items()
        },
        "contrasts": {
            f"{a}_vs_{b}": contrast(correct[a], correct[b], crops, seed)
            for a, b in (
                ("sentence_with_image", "free_generation"),
                ("sentence_with_image", "sentence_no_prefix"),
                ("name_with_image", "free_generation"),
            )
        },
        "by_crop": {
            crop: {
                "samples": int((crops == crop).sum()),
                **{arm: int(values[crops == crop].sum()) for arm, values in correct.items()},
            }
            for crop in sorted(set(crops))
        },
    }


def run(config, root):
    uuid = config["gpu_uuid"]
    d.require(os.environ.get("CUDA_VISIBLE_DEVICES") == uuid, "Pinned CUDA GPU")
    check_gpu_resource(
        dict(gpu_uuid=uuid, min_free_bytes=24 * 1024**3, require_no_compute_apps=False)
    )
    props = torch.cuda.get_device_properties(0)
    d.require(
        torch.cuda.device_count() == 1 and normalized_uuid(props.uuid) == uuid, "CUDA binding"
    )
    torch.cuda.set_per_process_memory_fraction(config["cap_gib"] * 1024**3 / props.total_memory)
    torch.set_num_threads(1)

    def progress(phase, completed=0):
        atomic_write_json(
            root / "progress.json", dict(phase=phase, completed=completed, total=config["samples"])
        )

    layer_config = d.read(d.checked(ROOT, config["layer_registration"]))
    matcher = load_module("cddm_probe_literal_matcher", d.checked(ROOT, config["disease_matcher"]))
    progress("loading_cache")
    frozen = d.read(d.checked(ROOT, layer_config["model_freeze"]))
    balance = d.read(d.checked(ROOT, frozen["source_registration"]))
    source, record, _, train, dev, _ = data.base_inputs(balance)
    cases, patterns = prepare_cases(config, dev, train, layer_config, matcher)
    del train
    d.write(root / "private_template_contract.json", patterns)
    progress("loading_model")
    with strict_determinism():
        model, collator, crop, blind = d.load_model(source, record, Path(balance["asset_root"]))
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
            "Exact frozen v9",
        )
        rows = []
        trace = root / "private_scores.jsonl"
        with trace.open("x", buffering=1) as stream:
            for idx, case in enumerate(cases, 1):
                sample = dev[case["index"]]
                clean = replace(sanitize_sample(sample), answer="__INFERENCE_ONLY__")
                batch = collator([clean]).to("cuda:0")
                blind.assert_label_blind(batch)
                d.require(batch.answers == ("__INFERENCE_ONLY__",), "No reference answer input")
                crop.mode_guard(model)
                seed_everything(config["seed"] + case["index"])
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    (imaged,) = model.score_candidate_answers(batch, (case["sentences"],))
                    (names,) = model.score_candidate_answers(batch, (case["names"],))
                    with model.without_visual_prefix():
                        (no_prefix,) = model.score_candidate_answers(batch, (case["sentences"],))
                scores = dict(
                    sentence_with_image=imaged, name_with_image=names, sentence_no_prefix=no_prefix
                )
                d.require(
                    all(
                        len(x) == len(case["names"]) and all(map(math.isfinite, x))
                        for x in scores.values()
                    ),
                    "Complete finite likelihoods for the frozen candidate set",
                )
                selected = {
                    method: case["names"][max(range(len(s)), key=s.__getitem__)]
                    for method, s in scores.items()
                }
                row = dict(
                    sample_id=case["sample_id"],
                    crop=case["crop"],
                    label=case["label"],
                    candidates=case["names"],
                    free_correct=case["free_correct"],
                    predictions=selected,
                    scores=scores,
                )
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                rows.append(row)
                progress("scoring", idx)
        d.require(
            fingerprint(model.state_dict()) == before and plain_controls(model) == controls,
            "Frozen model",
        )
    summary = dict(
        status="COMPLETE_DEVELOPMENT_DIAGNOSTIC",
        model_sha256=before,
        optimizer_updates=0,
        candidate_labels_from="CDDM Train disease-only labels grouped by known crop",
        sentence_template_from="Most frequent exact canonical-name template in CDDM Train per crop",
        rank_metric="Mean answer token log-likelihood including EOS",
        candidate_scoring_forwards=3 * sum(len(case["names"]) for case in cases),
        **summarize(rows, config["seed"]),
    )
    d.write(root / "summary.json", summary)
    seal_directory(
        root,
        "measurement_seal.json",
        [
            "registration.json",
            "private_template_contract.json",
            "private_scores.jsonl",
            "summary.json",
        ],
    )
    progress("complete", len(rows))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    args = parser.parse_args()
    _clean_git(ROOT, ["scripts", "configs", "agrimoe", "tests"])
    path = d.checked(ROOT, {"path": str(args.config.resolve()), "sha256": args.config_sha256})
    config = d.read(path)
    root = ROOT / config["output_dir"]
    root.mkdir(exist_ok=False)
    (root / "registration.json").write_bytes(path.read_bytes())
    run(config, root)


if __name__ == "__main__":
    main()
