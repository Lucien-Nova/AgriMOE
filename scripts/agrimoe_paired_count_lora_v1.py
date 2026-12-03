"""Small v9 LoRA pilot on paired Agriculture-Vision RGB counts."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
DATA = WORKSPACE / "datasets/Agriculture-Vision/Agriculture-Vision-2021/train"
EXCLUSIONS = (
    WORKSPACE
    / "AgriMoE/outputs/uft_data_audit_v2/agriculture_vision_train_exclusions.json"
)
SEED = 20261203
CATEGORIES = {"weed_cluster": "weed cluster"}
QUOTAS = {"train": 48, "dev": 16}
FAMILIES = ("size", "grid")
UPDATES = 48


def digest(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def stable_key(value):
    return hashlib.sha256(f"{SEED}/{value}".encode()).digest()


def field_id(stem):
    return stem.split("_", 1)[0]


def count_regions(mask):
    """Count connected components with an area or centroid condition."""
    components, count = label(mask, structure=np.ones((3, 3)))
    ys, xs = np.nonzero(mask)
    ids = components[ys, xs]
    area = np.bincount(ids, minlength=count + 1)[1:]
    center_y = np.bincount(ids, weights=ys + 0.5, minlength=count + 1)[1:] / area
    center_x = np.bincount(ids, weights=xs + 0.5, minlength=count + 1)[1:] / area
    large = area >= mask.size * 0.02
    top_left = (center_y < mask.shape[0] / 2) & (center_x < mask.shape[1] / 2)
    return {
        "size": int(large.sum()),
        "grid": int((top_left & (area >= mask.size * 0.005)).sum()),
    }


def select_pairs(rows, quota):
    """Balance adjacent count answers and never pair images from the same field."""
    pools = defaultdict(list)
    for row in sorted(rows, key=lambda r: stable_key(r["stem"])):
        pools[row["count"]].append(row)
    used = set()
    pairs = []
    for position in range(quota):
        counts = (0, 1) if position % 2 == 0 else (1, 2)
        pair = next(
            (
                (left, right)
                for left in pools[counts[0]]
                for right in pools[counts[1]]
                if left["sha256"] not in used
                and right["sha256"] not in used
                and left["sha256"] != right["sha256"]
                and left["field"] != right["field"]
            ),
            None,
        )
        if pair is None:
            raise ValueError(
                f"Insufficient distinct count examples for {counts} at pair {position + 1}"
            )
        used.update(row["sha256"] for row in pair)
        pairs.append(list(pair if position % 2 == 0 else pair[::-1]))
    return pairs


def prepare(output):
    exclusions = json.loads(EXCLUSIONS.read_text())
    excluded_fields = {field_id(Path(row["training_image"]).stem) for row in exclusions}
    excluded_hashes = {row["image_sha256"] for row in exclusions}
    pools = defaultdict(list)
    for category in CATEGORIES:
        masks = list((DATA / "labels" / category).glob("*.png"))
        sizes = {path: path.stat().st_size for path in masks}
        common_size = Counter(sizes.values()).most_common(1)[0][0]
        # Most files are empty masks. Use file size only to order the scan; pixel labels decide inclusion.
        scan = sorted(
            masks, key=lambda path: (sizes[path] == common_size, stable_key(path.stem))
        )
        qualified = Counter()
        for mask_path in scan:
            stem = mask_path.stem
            field = field_id(stem)
            if field in excluded_fields:
                continue
            split = "dev" if stable_key(field)[0] < 64 else "train"
            with Image.open(mask_path) as image:
                mask = np.asarray(image.convert("L")) > 0
            if not mask.any():
                continue
            counts = count_regions(mask)
            if not any(0 <= count <= 2 for count in counts.values()):
                continue
            rgb = DATA / "images" / "rgb" / f"{stem}.jpg"
            if not rgb.is_file():
                continue
            image_sha = digest(rgb)
            if image_sha in excluded_hashes:
                continue
            for family, count in counts.items():
                if 0 <= count <= 2:
                    pools[split, category, family].append(
                        dict(
                            stem=stem,
                            field=field,
                            count=count,
                            sha256=image_sha,
                            mask_sha256=digest(mask_path),
                        )
                    )
                    qualified[split, family, count] += 1
            if all(
                qualified[partition, family, count]
                >= (quota if count == 1 else quota // 2) + 4
                for partition, quota in QUOTAS.items()
                for family in FAMILIES
                for count in (0, 1, 2)
            ):
                break
        print(f"{category}: eligible rows {sum(qualified.values())}", flush=True)
    result = {split: [] for split in QUOTAS}
    for split, quota in QUOTAS.items():
        for category in CATEGORIES:
            for family in FAMILIES:
                for pair in select_pairs(pools[split, category, family], quota):
                    result[split].append(
                        dict(category=category, family=family, rows=pair)
                    )
    for key in ("field", "sha256"):
        identities = [
            {r[key] for p in pairs for r in p["rows"]} for pairs in result.values()
        ]
        if identities[0] & identities[1]:
            raise ValueError(f"Train/Dev {key} overlap")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: len(v) for k, v in result.items()}), flush=True)


def question(pair):
    category = CATEGORIES[pair["category"]]
    if pair["family"] == "size":
        return f"How many separate {category} regions each cover at least 2 percent of the entire image?"
    return (
        f"How many separate {category} regions each cover at least 0.5 percent of the entire "
        "image and have their center in the top-left quadrant?"
    )


def run(config_path, config_sha256):
    import torch

    from agrimoe.data.semantics import AgriculturalSemantics
    from agrimoe.data.stage2 import Stage2Sample
    from agrimoe.data.vision_language import VisionLanguageSample
    from agrimoe.evaluation.formal_vlm import parse_prediction
    from scripts import agrimoe_lora_scale_data_v1 as data
    from scripts import compare_agrimoe_short_decode_v1 as d
    from scripts.agrimoe_arm_integrity_v1 import (
        capture_arm_integrity,
        assert_arm_integrity,
    )
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_training_targets_v1 import training_batch
    from scripts.build_agrimoe_track_b_cache import (
        _build_visual_tokenizer,
        _encode_group,
        _load_question_embeddings,
    )
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint, tree_digest
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.train_agrimoe_direct_residual_formal_v1 import _ce_loss
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    d.require(digest(config_path) == config_sha256, "Frozen registration bytes")
    c = json.loads(config_path.read_text())
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    d.require(
        c["updates"] == UPDATES and c["source_tree_sha256"] == tree_digest(),
        "Frozen execution budget and source",
    )
    root = ROOT / c["output_dir"]
    root.mkdir(exist_ok=False)
    (root / "registration.json").write_bytes(config_path.read_bytes())

    def progress(phase, **values):
        tmp = root / ".progress.tmp"
        tmp.write_text(
            json.dumps(
                dict(phase=phase, elapsed_seconds=time.monotonic() - started, **values)
            )
        )
        tmp.replace(root / "progress.json")

    started = time.monotonic()
    progress("admission")
    uuid = c["gpu_uuid"]
    check_gpu_resource(
        {
            "gpu_uuid": uuid,
            "min_free_bytes": 24 * 1024 ** 3,
            "require_no_compute_apps": False,
        }
    )
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    d.require(
        torch.cuda.device_count() == 1 and normalized_uuid(props.uuid) == uuid,
        "Bound GPU",
    )
    torch.cuda.set_per_process_memory_fraction(20 * 1024 ** 3 / props.total_memory)
    torch.set_num_threads(1)
    seed_everything(SEED)
    pair_file = d.checked(ROOT, c["manifest"])
    d.checked(ROOT, c["exclusions"])
    audit = d.read(d.checked(ROOT, c["encoder_audit"]))["provenance"]["runtime"]
    stage1 = d.checked(
        ROOT, {k: audit["stage1_checkpoint"][k] for k in ("path", "sha256")}
    )
    dofa = d.checked(ROOT, {k: audit["dofa_checkpoint"][k] for k in ("path", "sha256")})
    pairs = json.loads(pair_file.read_text())
    d.require(
        {key: len(value) for key, value in pairs.items()} == {"train": 96, "dev": 32},
        "Frozen pair counts",
    )
    progress("encoding")
    samples = {}
    for split, group in pairs.items():
        rows = []
        for index, pair in enumerate(group):
            text = question(pair)
            for side, row in enumerate(pair["rows"]):
                path = DATA / "images" / "rgb" / (row["stem"] + ".jpg")
                mask = DATA / "labels" / pair["category"] / (row["stem"] + ".png")
                d.require(
                    digest(path) == row["sha256"]
                    and digest(mask) == row["mask_sha256"],
                    "Image/mask binding",
                )
                with Image.open(mask) as label_image:
                    actual = count_regions(np.asarray(label_image.convert("L")) > 0)
                d.require(actual[pair["family"]] == row["count"], "Frozen count target")
                sample = Stage2Sample(
                    sample_id=f"{split}/{index}/{side}",
                    visual_tokens=torch.zeros((1, 256)),
                    modality_ids=torch.zeros(1, dtype=torch.long),
                    semantics=AgriculturalSemantics(
                        task_description="Count visible agricultural regions."
                    ),
                    pair_id=f"{split}::{path}",
                )
                rows.append(
                    VisionLanguageSample(
                        sample, text, str(row["count"]), answer_mode="numeric"
                    )
                )
        samples[split] = rows
    raw = samples["train"] + samples["dev"]
    texts = sorted({sample.question for sample in raw})
    embeddings = dict(
        zip(
            texts,
            _load_question_embeddings(texts, Path(audit["qwen_model"]), device, 4),
        )
    )
    encoder = _build_visual_tokenizer(
        SimpleNamespace(
            dofa_checkpoint=dofa,
            dofa_source_root=WORKSPACE / "DOFA",
            stage1_checkpoint=stage1,
        ),
        device,
    )
    encoded = _encode_group(
        raw, [embeddings[s.question] for s in raw], encoder, device, 8
    )
    # The visual encoder uses inference mode; normal tensors are needed for backpropagation.
    encoded = [
        replace(
            sample,
            stage2=replace(
                sample.stage2,
                visual_tokens=sample.stage2.visual_tokens.clone(),
                text_embedding=sample.stage2.text_embedding.clone(),
                modality_ids=sample.stage2.modality_ids.clone(),
                token_type_ids=sample.stage2.token_type_ids.clone(),
                token_wavelengths=sample.stage2.token_wavelengths.clone(),
            ),
        )
        for sample in encoded
    ]
    train = encoded[: len(samples["train"])]
    validation = encoded[len(train) :]
    del encoder
    torch.cuda.empty_cache()

    progress("loading_v9")
    frozen = d.read(d.checked(ROOT, c["model_freeze"]))
    balance = d.read(d.checked(ROOT, frozen["source_registration"]))
    source, record, original, _, parent_dev, refs = data.base_inputs(balance)
    model, collator, crop, blind = d.load_model(
        source, record, Path(balance["asset_root"])
    )
    bank = torch.load(
        d.checked(ROOT, frozen["checkpoint"]), map_location="cpu", weights_only=False
    )["trainable_model"]
    d.restore_bank(model, bank)
    previous = d.read(Path(frozen["completed_run"]) / "candidate/final_runtime.json")
    d.require(
        fingerprint(model.state_dict()) == previous["after_model"], "Exact v9 parent"
    )
    assets = Path(balance["asset_root"])
    parent = d.read(d.checked(assets, original["parent_registration"]))
    roles = d.read(d.checked(assets, parent["bindings"]["optimizer_audit"]))[
        "trainable_names"
    ]
    names = roles["lora"]
    params = dict(model.named_parameters())
    d.require(
        set(names) <= set(bank)
        and sum(params[name].numel() for name in names) == 3686400,
        "Existing LoRA whitelist",
    )
    plant = sorted(
        (
            sample
            for sample, ref in zip(parent_dev, refs)
            if str(ref.get("dataset", "")).lower() == "plantexpertvqa"
        ),
        key=lambda s: stable_key(s.stage2.sample_id),
    )[:32]
    d.require(len(plant) == 32, "Plant Dev regression sample")

    def evaluate(phase):
        from agrimoe.evaluation.formal_vlm import token_f1

        model.eval()
        correct = []
        plant_scores = []
        for index, sample in enumerate(validation + plant):
            is_count = index < len(validation)
            clean = (
                sanitize_sample(sample) if is_count else crop.base.blind([sample])[0]
            )
            clean = replace(clean, answer="__INFERENCE_ONLY__")
            batch = collator([clean]).to(device)
            blind.assert_label_blind(batch)
            crop.mode_guard(model)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model.generate(
                    batch, max_new_tokens=8 if is_count else 96, min_new_tokens=1
                )[0]
            if is_count:
                correct.append(
                    parse_prediction(prediction, answer_mode="numeric") == sample.answer
                )
            else:
                plant_scores.append(token_f1(prediction, sample.answer))
            if (index + 1) % 16 == 0:
                progress(phase, completed=index + 1, total=len(validation) + len(plant))
        result = {}
        for family in FAMILIES:
            offsets = [
                i * 2 for i, pair in enumerate(pairs["dev"]) if pair["family"] == family
            ]
            result[family] = dict(
                pairs=len(offsets),
                samples=2 * len(offsets),
                individual_correct=sum(correct[i] + correct[i + 1] for i in offsets),
                both_correct=sum(correct[i] and correct[i + 1] for i in offsets),
            )
        result["plant_dev_32_token_f1"] = float(np.mean(plant_scores))
        return result

    baseline = evaluate("baseline")
    for name in names:
        params[name].requires_grad_(True)
    integrity = capture_arm_integrity(model, names)
    optimizer = torch.optim.AdamW(
        [params[n] for n in names], lr=1e-5, weight_decay=0.01
    )
    order = list(range(len(train) // 2))
    random.Random(SEED).shuffle(order)
    d.require(len(order) == 2 * UPDATES, "Complete pair schedule")
    losses = []
    with (root / "loss.jsonl").open("x", buffering=1) as log:
        for step in range(UPDATES):
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            for pair_index in order[step * 2 : step * 2 + 2]:
                for sample in train[2 * pair_index : 2 * pair_index + 2]:
                    batch = training_batch([sample], collator).to(device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss, _ = _ce_loss(model, batch, (sample.answer,))
                    d.require(bool(torch.isfinite(loss)), "Finite training loss")
                    (loss / 4).backward()
                    loss_value += loss.item() / 4
            torch.nn.utils.clip_grad_norm_(
                [params[n] for n in names], 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            losses.append(loss_value)
            log.write(json.dumps(dict(step=step + 1, loss=loss_value)) + "\n")
            progress("training", completed=step + 1, total=UPDATES, loss=loss_value)
    assert_arm_integrity(model, integrity)
    model.requires_grad_(False).eval()
    optimizer.zero_grad(set_to_none=True)
    candidate = evaluate("candidate")
    torch.save(
        {"trainable_model": {name: model.state_dict()[name].cpu() for name in bank}},
        root / "candidate.pt",
    )
    summary = dict(
        baseline=baseline,
        candidate=candidate,
        updates=UPDATES,
        training_pairs=len(order),
        minimum_loss=min(losses),
        peak_gpu_bytes=torch.cuda.max_memory_reserved(device),
        status="complete",
        benchmark_access=False,
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    seal_directory(
        root,
        "measurement_seal.json",
        ["registration.json", "summary.json", "loss.jsonl", "candidate.pt"],
    )
    progress("complete", updates=UPDATES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", type=Path)
    modes.add_argument("--run", type=Path)
    parser.add_argument("--config-sha256")
    args = parser.parse_args()
    if args.prepare is not None:
        prepare(args.prepare)
    else:
        from scripts.agrimoe_deterministic_update_v1 import strict_determinism

        with strict_determinism():
            run(args.run, args.config_sha256)
