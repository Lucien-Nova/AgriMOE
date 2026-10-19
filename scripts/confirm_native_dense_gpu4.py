#!/usr/bin/env python3
"""One-use, GPU4-only cross-source confirmation of a frozen native Dense adapter."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from scripts.prepare_w35_candidate_head_pilot import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
GPU4 = "GPU-a680361b-b871-e0f3-0e03-2e317749d1b6"


class ResourceUnavailable(RuntimeError):
    """A pre-inference GPU4 memory gate may be retried without consuming the cohort."""


def capacity_gate(config):
    from scripts import run_w35_native_dense_fallback_gpu5 as resources

    resources.GPU5_UUID = GPU4
    try:
        return resources.require_gpu5(config)
    except RuntimeError as error:
        if "MiB free; need" in str(error):
            raise ResourceUnavailable(f"Physical GPU4 memory gate: {error}") from error
        raise


def checked(spec):
    p = Path(spec["path"])
    p = p if p.is_absolute() else ROOT / p
    if digest(p) != spec["sha256"]:
        raise ValueError(f"Frozen confirmation artifact changed: {p}")
    return p


def claim(path, payload):
    with path.open("x") as f:
        json.dump(payload, f)
        f.write("\n")


def validate(config):
    if (
        config.get("status") != "NATIVE_DENSE_GPU4_CONFIRMATION_REGISTERED"
        or config.get("test_allowed") is not False
    ):
        raise PermissionError("New Train cross-source confirmation only")
    if config.get("gpu_uuid") != GPU4 or os.environ.get("CUDA_VISIBLE_DEVICES") != GPU4:
        raise PermissionError("Frozen confirmation may run only on physical GPU4")
    freeze = json.loads(checked(config["freeze_manifest"]).read_text())
    if freeze.get("status") != "NATIVE_DENSE_JOINT_CANDIDATE_FROZEN":
        raise ValueError("Dense candidate is not frozen")
    for spec in freeze["files"].values():
        checked(spec)
    for name, sha in freeze["official_model_files"].items():
        if digest(Path(freeze["model_root"]) / name) != sha:
            raise ValueError("Native base model changed")
    cohort = json.loads(checked(config["cohort_manifest"]).read_text())
    if (
        cohort.get("status") != "NATIVE_DENSE_CONFIRMATION_COHORT_FROZEN"
        or cohort.get("passed") is not True
    ):
        raise PermissionError("New cohort data gate did not pass")
    public = json.loads(checked(cohort["files"]["public"]).read_text())["records"]
    if len(public) != 400 or len({r["image_sha256"] for r in public}) != 400:
        raise ValueError("Frozen confirmation expected400 distinct image groups")
    if any(
        r.get("dataset") != "PlantDoc"
        or r.get("split") != "train"
        or "answer" in r
        or "semantic_label" in r
        for r in public
    ):
        raise PermissionError("Confirmation public inputs contain labels or wrong data role")
    for spec in config["implementation"]:
        checked(spec)
    return freeze, cohort, public


def blind_donors(rows, seed):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["public_subtype"]].append(i)
    donors = list(range(len(rows)))
    rng = random.Random(seed)
    for group in groups.values():
        if len(group) < 2:
            raise ValueError("Wrong-image subtype has fewer than2 images")
        group = sorted(group, key=lambda i: rows[i]["image_sha256"])
        rng.shuffle(group)
        for j, i in enumerate(group):
            donors[i] = group[(j + 1) % len(group)]
    return donors


def load_native_direct(model_root, adapter_path=None):
    """Load shards straight to the sole authorized GPU, without a final model.to()."""
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    device = torch.device("cuda:0")
    processor = AutoProcessor.from_pretrained(
        model_root,
        local_files_only=True,
        trust_remote_code=False,
        min_pixels=224 * 224,
        max_pixels=224 * 224,
        use_fast=False,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_root,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda:0"},
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.requires_grad_(False).eval()
    model.config.use_cache = True
    return SimpleNamespace(processor=processor, model=model, device=device)


def generate(adapter, rows, no_image=False, donors=None):
    import torch
    from PIL import Image

    from scripts.native_dense_joint_pilot_gpu5 import prompt_for

    predictions = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            prompt = prompt_for(row)
            content = []
            images = []
            if not no_image:
                image_row = rows[donors[i]] if donors is not None else row
                if digest(Path(image_row["image_path"])) != image_row["image_sha256"]:
                    raise ValueError("Confirmation image bytes changed")
                with Image.open(image_row["image_path"]) as im:
                    images.append(im.convert("RGB").copy())
                content.append({"type": "image"})
            content.append({"type": "text", "text": prompt.user})
            text = adapter.processor.apply_chat_template(
                [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": content},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            kwargs = {"return_tensors": "pt"}
            if images:
                kwargs["images"] = images
            inputs = adapter.processor(text=[text], **kwargs)
            inputs = {k: v.to(adapter.device) for k, v in inputs.items()}
            output = adapter.model.generate(
                **inputs,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                num_beams=1,
                repetition_penalty=1.0,
                max_new_tokens=96,
                use_cache=True,
            )
            answer = adapter.processor.batch_decode(
                output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )[0].strip()
            predictions.append({"sample_id": row["sample_id"], "prediction": answer})
            if (i + 1) % 25 == 0:
                print("CONFIRM_PREDICT", i + 1, len(rows), flush=True)
    return predictions


def score(rows, refs, pred, seed):
    import numpy as np

    from agrimoe.evaluation.formal_vlm import paired_stratified_bootstrap, score_prediction_rows
    from scripts.native_confirmation_schema import semantic_prediction

    ids = [r["sample_id"] for r in rows]
    if set(refs) != set(ids):
        raise ValueError("Confirmation reference IDs differ")
    semantic = {}
    metrics = {}
    by_task = {}
    for arm, output in pred.items():
        if [r["sample_id"] for r in output] != ids:
            raise ValueError("Sealed prediction order differs")
        correct = []
        scored = []
        for row, answer in zip(rows, output):
            label = semantic_prediction(answer["prediction"], row)
            value = float(label == refs[row["sample_id"]]["semantic_label"])
            correct.append(value)
            scored.append(
                {
                    "sample_id": row["sample_id"],
                    "public_subtype": row["public_subtype"],
                    "semantic_correct": value,
                }
            )
        semantic[arm] = scored
        groups = {
            t: float(np.mean([v for r, v in zip(rows, correct) if r["public_subtype"] == t]))
            for t in ("health", "direct", "named")
        }
        raw = score_prediction_rows(
            [
                {
                    **answer,
                    "dataset": "PlantDoc",
                    "task_category": row["public_subtype"],
                    "answer_mode": "short",
                    "reference": refs[row["sample_id"]]["answer"],
                    "options": [],
                    "valid_letters": [],
                }
                for row, answer in zip(rows, output)
            ]
        )
        metrics[arm] = {
            "semantic_micro": float(np.mean(correct)),
            "semantic_macro": float(np.mean(list(groups.values()))),
            "per_task": groups,
            "raw_strict": raw["micro"]["task_correct"],
            "raw_token_f1": raw["micro"]["token_f1"],
        }
        by_task[arm] = groups
    delta = metrics["adapted"]["semantic_macro"] - metrics["native"]["semantic_macro"]
    bootstrap = paired_stratified_bootstrap(
        semantic["adapted"],
        semantic["native"],
        metric="semantic_correct",
        repeats=2000,
        seed=seed,
        stratum_keys=("public_subtype",),
    )
    no_image = metrics["adapted"]["semantic_macro"] - metrics["adapted_no_image"]["semantic_macro"]
    wrong = metrics["adapted"]["semantic_macro"] - metrics["adapted_wrong_image"]["semantic_macro"]
    gates = {
        "semantic_macro_delta_vs_native_ge_0_05": delta >= 0.05 - 1e-12,
        "paired_bootstrap_low_positive": bootstrap["ci95_lower"] > 0,
        "each_task_not_down_more_than_0_02": all(
            by_task["adapted"][t] - by_task["native"][t] >= -0.02 - 1e-12 for t in by_task["native"]
        ),
        "no_image_macro_drop_ge_0_02": no_image >= 0.02 - 1e-12,
        "wrong_image_macro_drop_ge_0_02": wrong >= 0.02 - 1e-12,
    }
    return {
        "arms": metrics,
        "semantic_delta_vs_native": delta,
        "paired_bootstrap": bootstrap,
        "no_image_drop": no_image,
        "wrong_image_drop": wrong,
    }, gates


def run(config, sha):
    out = ROOT / config["output"]
    if out.exists():
        raise FileExistsError("Confirmation output already consumed")
    capacity_gate(config)
    freeze, cohort, public = validate(config)
    if out.exists():
        raise FileExistsError("Confirmation output already consumed")
    capacity_gate(config)
    donors = blind_donors(public, config["seed"])
    import torch

    torch.cuda.set_per_process_memory_fraction(config["memory_fraction"])
    pred = {}
    for family, adapter_path in [("native", None), ("adapted", Path(freeze["adapter_dir"]))]:
        try:
            adapter = load_native_direct(Path(freeze["model_root"]), adapter_path)
        except torch.OutOfMemoryError as error:
            if family == "native" and not out.exists():
                raise ResourceUnavailable(
                    "GPU4 load OOM before any confirmation forward"
                ) from error
            raise
        if family == "native":
            out.mkdir(parents=True, exist_ok=False)
            claim(
                out / "inference_started.json",
                {
                    "config_sha256": sha,
                    "native_model_resident_before_consumption": True,
                },
            )
            write_json(
                out / "donors.json",
                {
                    "recipient_ids": [r["sample_id"] for r in public],
                    "donor_ids": [public[i]["sample_id"] for i in donors],
                    "policy": "public-only seeded cycle within subtype, not truth-label-aware",
                },
            )
        adapter.model.requires_grad_(False).eval()
        versions = {n: p._version for n, p in adapter.model.named_parameters()}
        arms = (
            [("native", False, None)]
            if family == "native"
            else [
                ("adapted", False, None),
                ("adapted_no_image", True, None),
                ("adapted_wrong_image", False, donors),
            ]
        )
        for name, no_image, wrong in arms:
            write_json(
                out / "progress.json",
                {"phase": "FROZEN_CONFIRM_PREDICT", "arm": name, "references_read": False},
            )
            print("CONFIRM_ARM", name, flush=True)
            pred[name] = generate(adapter, public, no_image, wrong)
            write_json(
                out / f"{name}_predictions.json",
                {"status": "SEALED_REFERENCE_FREE", "records": pred[name]},
            )
        if versions != {n: p._version for n, p in adapter.model.named_parameters()}:
            raise RuntimeError("Frozen parameters changed")
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
    write_json(
        out / "prediction_seal.json",
        {
            "status": "ALL_FOUR_ARMS_SEALED",
            "sha256": {
                f"{name}_predictions.json": digest(out / f"{name}_predictions.json")
                for name in pred
            },
        },
    )
    claim(out / "scoring_started.json", {"config_sha256": sha})
    refs = {
        r["sample_id"]: r
        for r in json.loads(checked(cohort["files"]["references"]).read_text())["records"]
    }
    metrics, gates = score(public, refs, pred, config["seed"])
    # Author classes confound some crop identities with health. Report an
    # additional crop-overlap diagnostic, without changing the frozen main gate.
    health_rows = [r for r in public if r["public_subtype"] == "health"]
    crop_states = defaultdict(set)
    for row in health_rows:
        ref = refs[row["sample_id"]]
        crop_states[ref["crop_label"]].add(ref["semantic_label"])
    shared = {c for c, states in crop_states.items() if states == {"healthy", "diseased"}}
    from scripts.native_confirmation_schema import semantic_prediction

    shared_diagnostics = {}
    for arm, outputs in pred.items():
        by_id = {r["sample_id"]: r["prediction"] for r in outputs}
        recalls = {}
        for state in ("healthy", "diseased"):
            subset = [
                row
                for row in health_rows
                if refs[row["sample_id"]]["crop_label"] in shared
                and refs[row["sample_id"]]["semantic_label"] == state
            ]
            recalls[state] = {
                "n": len(subset),
                "recall": (
                    sum(
                        semantic_prediction(by_id[row["sample_id"]], row) == state for row in subset
                    )
                    / len(subset)
                )
                if subset
                else None,
            }
        shared_diagnostics[arm] = recalls
    metrics["shared_crop_health_diagnostic"] = {
        "crops": sorted(shared),
        "arms": shared_diagnostics,
        "not_a_posthoc_selection_gate": True,
    }
    health_ids = [i for i, r in enumerate(public) if r["public_subtype"] == "health"]
    same_health = sum(
        refs[public[i]["sample_id"]]["semantic_label"]
        == refs[public[donors[i]]["sample_id"]]["semantic_label"]
        for i in health_ids
    )
    result = {
        "status": "NATIVE_DENSE_GPU4_CONFIRMATION_COMPLETE",
        "passed": all(gates.values()),
        "metrics": metrics,
        "gates": gates,
        "confirmation_only_not_sota": True,
        "health_donor_same_label_count": same_health,
        "health_donor_n": len(health_ids),
        "sample_count": 400,
        "parameter_updates": 0,
        "references_read_after_four_arm_seal": True,
        "test_forwards": 0,
        "development_forwards": 0,
        "config_sha256": sha,
        "next_action": "INDEPENDENT_MULTI_SEED_REPLICATION"
        if all(gates.values())
        else "RETURN_TO_TRAIN_ONLY_CONTRACT_OR_COVERAGE_REPAIR",
    }
    write_json(out / "confirmation_report.json", result)
    write_json(out / "progress.json", {"phase": "FINISHED", "passed": result["passed"]})
    print(json.dumps(result, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    if digest(a.config) != a.sha256:
        raise ValueError("Confirmation registration changed")
    c = json.loads(a.config.read_text())
    try:
        run(c, a.sha256)
    except ResourceUnavailable as error:
        print(
            json.dumps({"status": "PRE_INFERENCE_GPU4_RESOURCE_WAIT", "reason": str(error)}),
            flush=True,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
