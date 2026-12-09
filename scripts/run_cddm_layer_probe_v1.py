"""Compare train-only CDDM disease probes at three frozen v9 representations."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from agrimoe.data import AgriculturalSemantics, ConceptVocabulary, Stage2Collator
from agrimoe.data.formal import formal_text_sha256
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json
from agrimoe.models.query_former import Stage2QueryModel
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint
from scripts.train_stage2_vlm_acceptance import TASK_TO_ID, UNIFIED_TASKS, load_query_config

ROOT = Path(__file__).resolve().parents[1]
LAYERS = ("stage1", "pre_attention_projection", "query_former")


def cohort(config):
    manifests = {
        split: d.read(d.checked(ROOT, config[f"cddm_{split}"]))["records"]
        for split in ("train", "dev")
    }
    train_images = {row["image_key"] for row in manifests["train"]}
    dev_images = {row["image_key"] for row in manifests["dev"]}
    d.require(train_images.isdisjoint(dev_images), "No shared image identity across splits")
    for split, rows in manifests.items():
        selected = [r for r in rows if r["task"] == "disease_identification"]
        d.require(
            len(selected) == len({r["image_key"] for r in selected}) == config[f"{split}_count"],
            "One diagnosis record per image in the declared cohort",
        )
        manifests[split] = selected
    return manifests


def load_query_model(config):
    frozen = d.read(d.checked(ROOT, config["model_freeze"]))
    vocab = ConceptVocabulary.load(d.checked(ROOT, config["vocabulary"]))
    _, query_config = load_query_config(d.checked(ROOT, config["query_config"]))
    d.require(
        not query_config.use_text and not query_config.use_task,
        "Pinned v9 configuration has no active question or task queries",
    )
    query = Stage2QueryModel(
        visual_dim=256,
        hidden_dim=128,
        output_dim=256,
        num_tasks=len(UNIFIED_TASKS),
        concept_vocabulary_size=vocab.size,
        text_embedding_dim=2048,
        query_config=query_config,
        num_layers=2,
        num_heads=4,
    )
    checkpoint = torch.load(
        d.checked(ROOT, frozen["checkpoint"]), map_location="cpu", mmap=True, weights_only=False
    )
    namespace = "stage2_model.query_model."
    weights = {
        name.removeprefix(namespace): value
        for name, value in checkpoint["trainable_model"].items()
        if name.startswith(namespace)
    }
    query.load_state_dict(weights, strict=True)
    d.require(
        all(torch.equal(param, weights[name]) for name, param in query.state_dict().items()),
        "Every query model tensor is restored exactly from the v9 bank",
    )
    query.set_concept_conditioning(False)
    return query.eval().requires_grad_(False), Stage2Collator(vocab)


def summarize_tokens(tokens, mask):
    terms = tokens.float().masked_fill(~mask[:, :, None], 0.0)
    n = mask.sum(dim=1, keepdim=True)
    d.require(bool((n > 0).all()), "Every input has a nonempty token sequence")
    mean = terms.sum(dim=1) / n
    centered = (terms - mean[:, None, :]).masked_fill(~mask[:, :, None], 0.0)
    std = (centered.square().sum(dim=1) / n).sqrt()
    return torch.cat((mean, std), dim=1).numpy()


@torch.inference_mode()
def extract(query, collator, cache_rows, manifest, batch_size, progress):
    index = {s.stage2.sample_id: s for s in cache_rows}
    d.require(len(index) == len(cache_rows), "Unique cached question IDs")
    samples, labels = [], []
    for row in manifest:
        item = index["cddm::" + row["question_id"]]
        stage = item.stage2
        d.require(
            stage.semantics.task_id == TASK_TO_ID["disease_identification"]
            and formal_text_sha256(item.answer) == row["answer_sha256"],
            "Cache task and answer match the CDDM source manifest",
        )
        labels.append(
            tuple(
                s.strip() for s in Path(row["image_reference"]).parent.name.casefold().split(",", 1)
            )
        )
        samples.append(
            replace(
                stage,
                semantics=AgriculturalSemantics(task_id=stage.semantics.task_id),
                text_embedding=None,
            )
        )
    parts = {key: [] for key in LAYERS}
    captured = []
    hook = query.visual_projector.register_forward_hook(
        lambda _m, _args, output: captured.append(output)
    )
    try:
        for start in range(0, len(samples), batch_size):
            batch = collator(samples[start : start + batch_size])
            d.require(
                not bool(batch.concept_mask.any()) and batch.text_embeddings is None,
                "No label or answer text supplied to the frozen model",
            )
            output = query(
                batch.visual_tokens,
                batch.visual_mask,
                batch.task_ids,
                batch.task_mask,
                batch.concept_targets,
                batch.concept_mask,
                modality_ids=batch.modality_ids,
                token_type_ids=batch.token_type_ids,
            )
            d.require(
                len(captured) == 1, "Capture the exact input projection used by the Query-Former"
            )
            parts["stage1"].append(summarize_tokens(batch.visual_tokens, batch.visual_mask))
            parts["pre_attention_projection"].append(
                summarize_tokens(captured.pop(), batch.visual_mask)
            )
            parts["query_former"].append(
                summarize_tokens(output["query_tokens"], output["query_mask"])
            )
            progress(min(start + batch_size, len(samples)))
    finally:
        hook.remove()
    return {key: np.concatenate(value) for key, value in parts.items()}, labels


def evaluate(features, train, dev, config, *, include_healthy):
    train_crop, train_label = np.asarray(train).T
    dev_crop, dev_label = np.asarray(dev).T
    train_mask = np.ones(len(train), dtype=bool) if include_healthy else train_label != "healthy"
    dev_mask = np.ones(len(dev), dtype=bool) if include_healthy else dev_label != "healthy"
    choices = {
        crop: set(train_label[train_mask & (train_crop == crop)]) for crop in set(train_crop)
    }
    crops = sorted(crop for crop, labels in choices.items() if len(labels) >= 2)
    train_mask &= np.isin(train_crop, crops)
    eligible = (
        np.array([crop in crops and label in choices[crop] for crop, label in dev]) & dev_mask
    )
    predictions = {view: np.full(len(dev), "", dtype=object) for view in (*LAYERS, "majority")}
    for crop in crops:
        selected = train_mask & (train_crop == crop)
        mode = sorted(Counter(train_label[selected]).items(), key=lambda item: (-item[1], item[0]))[
            0
        ][0]
        predictions["majority"][eligible & (dev_crop == crop)] = mode
    for view in LAYERS:
        x_train, x_dev = features["train"][view], features["dev"][view]
        reducer = make_pipeline(
            StandardScaler(),
            PCA(
                n_components=config["pca_components"],
                svd_solver="randomized",
                random_state=config["seed"],
                whiten=True,
            ),
        )
        z_train = reducer.fit_transform(x_train[train_mask])
        z_dev = reducer.transform(x_dev[eligible])
        reduced_train_crop, reduced_dev_crop = train_crop[train_mask], dev_crop[eligible]
        for crop in sorted(set(reduced_dev_crop)):
            fit = reduced_train_crop == crop
            probe = LogisticRegression(
                C=config["regularization_c"], class_weight="balanced", max_iter=2000
            )
            probe.fit(z_train[fit], train_label[train_mask][fit])
            predictions[view][eligible & (dev_crop == crop)] = probe.predict(
                z_dev[reduced_dev_crop == crop]
            )
    correct = {key: (value == dev_label) for key, value in predictions.items()}
    groups = sorted({key for key, ok in zip(dev, eligible) if ok})
    disease_masks = [eligible & (dev_crop == crop) & (dev_label == label) for crop, label in groups]
    crop_masks = {crop: eligible & (dev_crop == crop) for crop in sorted(set(dev_crop[eligible]))}
    metrics = {
        key: {
            "correct": int(value[eligible].sum()),
            "accuracy": float(value[eligible].mean()),
            "macro_crop_disease_accuracy": float(
                np.mean([value[mask].mean() for mask in disease_masks])
            ),
        }
        for key, value in correct.items()
    }
    gains = correct["query_former"][eligible]
    before = correct["stage1"][eligible]
    rescued, lost = int((gains & ~before).sum()), int((before & ~gains).sum())
    n = rescued + lost
    boot = np.random.default_rng(config["seed"])
    deltas = [
        (correct["query_former"][mask].astype(int) - correct["stage1"][mask])
        for mask in crop_masks.values()
    ]
    draws = sum(
        delta[boot.integers(len(delta), size=(10000, len(delta)))].sum(1) for delta in deltas
    )
    interval = (np.quantile(draws, (0.025, 0.975)) * 100 / eligible.sum()).tolist()
    return {
        "train_images": int(train_mask.sum()),
        "development_images": int(eligible.sum()),
        "development_candidates": int(dev_mask.sum()),
        "development_crop_disease_classes": len(groups),
        "metrics": metrics,
        "by_crop": {
            crop: {
                "count": int(mask.sum()),
                **{key: int(value[mask].sum()) for key, value in correct.items()},
            }
            for crop, mask in crop_masks.items()
        },
        "query_minus_stage1": {
            "difference_pp": 100 * (rescued - lost) / int(eligible.sum()),
            "paired_bootstrap_ci_pp": interval,
            "wrong_to_right": rescued,
            "right_to_wrong": lost,
            "exact_mcnemar_p": min(
                1.0, 2 * sum(math.comb(n, k) for k in range(min(rescued, lost) + 1)) / 2**n
            ),
        },
    }


def run(config, root):
    torch.set_num_threads(config["cpu_threads"])
    selection = cohort(config)
    cache_audit = d.read(d.checked(ROOT, config["cache_audit"]))
    d.require(
        cache_audit["status"] == "PASS"
        and cache_audit["sealed_test_used"] is False
        and cache_audit["cache_sha256"] == config["cache"]["sha256"],
        "Audited Train/Development only",
    )
    atomic_write_json(root / "progress.json", {"phase": "loading_cache"})
    cache = load_private_mmap_cache(d.checked(ROOT, config["cache"]))
    d.require(
        cache["provenance"]["selection"]["sealed_test_used"] is False
        and set(cache) == {"train", "calibration", "provenance", "format_version"},
        "Train/Development cache schema",
    )
    query, collator = load_query_model(config)
    before = fingerprint(query.state_dict())
    features, labels = {}, {}
    for split, partition in (("train", "train"), ("dev", "calibration")):

        def progress(completed):
            atomic_write_json(
                root / "progress.json",
                {
                    "phase": "extracting",
                    "split": split,
                    "completed": completed,
                    "total": len(selection[split]),
                },
            )

        features[split], labels[split] = extract(
            query, collator, cache[partition], selection[split], config["batch_size"], progress
        )
    d.require(fingerprint(query.state_dict()) == before, "The v9 Query-Former stayed frozen")
    atomic_write_json(root / "progress.json", {"phase": "fitting_train_only_probes"})
    result = {
        "status": "COMPLETE_DEVELOPMENT_DIAGNOSTIC",
        "query_model_sha256": before,
        "frozen_model_updates": 0,
        "train_development_image_overlap": 0,
        "feature_summary": "masked mean and standard deviation, Train-only scaling and matched PCA",
        "latent_dimensions": config["pca_components"],
        "primary_disease_only": evaluate(
            features, labels["train"], labels["dev"], config, include_healthy=False
        ),
        "secondary_including_healthy": evaluate(
            features, labels["train"], labels["dev"], config, include_healthy=True
        ),
    }
    d.write(root / "summary.json", result)
    atomic_write_json(root / "progress.json", {"phase": "complete"})
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    args = parser.parse_args()
    _clean_git(ROOT, ["scripts", "configs", "agrimoe", "tests"])
    config_path = d.checked(
        ROOT, {"path": str(args.config.resolve()), "sha256": args.config_sha256}
    )
    config = d.read(config_path)
    root = ROOT / config["output_dir"]
    root.mkdir(exist_ok=False)
    (root / "registration.json").write_bytes(config_path.read_bytes())
    run(config, root)


if __name__ == "__main__":
    main()
