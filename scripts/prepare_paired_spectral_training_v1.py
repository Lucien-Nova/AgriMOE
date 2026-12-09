"""Encode the locked RGB/spectral arms from paired agricultural QA manifests."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
import torch
from PIL import Image
from torch.nn import functional

from agrimoe.data import (
    AgriculturalSemantics,
    MultimodalCollator,
    SickleTemporalDataset,
    Stage2Sample,
    UnifiedAgriSample,
    VisionLanguageSample,
    merge_temporal_stage2_samples,
)
from agrimoe.data.stage4_cache import atomic_write_json
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts.audit_sickle_spectral_holdout_v1 import Observation, match_donor
from scripts.prepare_sickle_temporal_vlm_cache import (
    build_visual_tokenizer,
    isolate_plot_acquisition,
)

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("agriculture_vision", "sickle")
ARMS = ("rgb", "spectral")
MISMATCH = "spectral_mismatch"


def load_rows(config, dataset, split):
    spec = config["manifests"][dataset][split]
    path = d.checked(ROOT, spec)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    d.require(
        len(rows) == len({r["sample_id"] for r in rows}) == spec["count"]
        and all(r["split"] == split for r in rows),
        "Locked unique split identities",
    )
    return rows


def paired_schedule(train, dataset, steps, batch, seed):
    rng = random.Random(seed)
    strata = (
        ("no", "yes")
        if dataset == "agriculture_vision"
        else ("crop_identification", "paddy_transplant_day")
    )
    key = "answer" if dataset == "agriculture_vision" else "task"
    d.require(
        batch % len(strata) == 0 and {r[key] for r in train} == set(strata),
        "Registered training strata",
    )
    half = batch // len(strata)
    orders = []
    for label in strata:
        pool = [i for i, row in enumerate(train) if row[key] == label]
        sequence = []
        while len(sequence) < steps * half:
            sequence.extend(rng.sample(pool, len(pool)))
        orders.append(sequence)
    exposures = [seq[j] for j in range(steps * half) for seq in orders]
    positions = list(dict.fromkeys(exposures))
    taken = {index: i for i, index in enumerate(positions)}
    order = [taken[index] for index in exposures]
    return [train[i] for i in positions], [
        order[i : i + batch] for i in range(0, len(order), batch)
    ]


def full_epoch_schedule(train, batch, seed):
    """Shuffle the complete manifest once and retain the final short batch."""
    d.require(batch > 0 and bool(train), "Positive batch and nonempty training manifest")
    order = list(train)
    random.Random(seed).shuffle(order)
    indices = list(range(len(order)))
    return order, [indices[i : i + batch] for i in range(0, len(indices), batch)]


def development_rows(rows, dataset, limit, seed):
    if dataset == "sickle":
        d.require(len(rows) == limit, "All SICKLE Development questions")
        return rows
    rng = random.Random(seed)
    selected = []
    for answer in ("no", "yes"):
        by_group = defaultdict(list)
        for row in rows:
            if row["answer"] == answer:
                by_group[row["group_id"]].append(row)
        d.require(
            sum(map(len, by_group.values())) >= limit // 2 and limit % 2 == 0,
            "Enough unique Agriculture-Vision Development questions",
        )
        pools = {group: rng.sample(values, len(values)) for group, values in by_group.items()}
        groups = rng.sample(sorted(pools), len(pools))
        chosen = []
        while len(chosen) < limit // 2:
            for group in groups:
                if pools[group]:
                    chosen.append(pools[group].pop())
                if len(chosen) == limit // 2:
                    break
        selected.extend(chosen)
    return sorted(selected, key=lambda row: row["sample_id"])


def image_array(workspace, path, mode, resampling):
    with Image.open(workspace / path) as image:
        value = np.array(image.convert(mode).resize((224, 224), resampling))
    if value.ndim == 2:
        value = value[:, :, None]
    return torch.from_numpy(value).permute(2, 0, 1).float().div_(255)


def av_view(row, workspace, donor=None):
    paths = row["visual_inputs"]
    extra = paths if donor is None else donor["visual_inputs"]
    modes = getattr(Image, "Resampling", Image)
    rgb = image_array(workspace, paths["rgb_path"], "RGB", modes.BILINEAR)
    nir = image_array(workspace, extra["nir_path"], "L", modes.BILINEAR)
    valid = (image_array(workspace, paths["valid_mask_path"], "L", modes.NEAREST) > 0) & (
        image_array(workspace, paths["field_boundary_path"], "L", modes.NEAREST) > 0
    )
    if not bool(valid.any()):
        # Preserve very small official field supports that nearest downsampling misses.
        with Image.open(workspace / paths["valid_mask_path"]) as mask:
            source_valid = np.asarray(mask.convert("L")) > 0
        with Image.open(workspace / paths["field_boundary_path"]) as boundary:
            source_valid &= np.asarray(boundary.convert("L")) > 0
        valid = functional.adaptive_max_pool2d(
            torch.from_numpy(source_valid).float()[None], (224, 224)
        ).bool()
    d.require(bool(valid.any()), "Nonempty valid field on the encoder grid")
    return [torch.cat((rgb, nir), dim=0).masked_fill(~valid, 0)], [None]


def av_donors(rows):
    ordered = sorted(rows, key=lambda r: (r["group_id"], r["sample_id"]))
    shift = max(Counter(r["group_id"] for r in ordered).values())
    d.require(shift * 2 <= len(ordered), "Cross-source NIR donors")
    donors = dict(zip((r["sample_id"] for r in ordered), ordered[shift:] + ordered[:shift]))
    d.require(
        all(r["group_id"] != donors[r["sample_id"]]["group_id"] for r in rows),
        "Different source image",
    )
    return donors


def sickle_view(row, workspace, dataset, csv_row):
    vision = row["visual_inputs"]
    plot = vision["plot_mask_value"]
    with rasterio.open(workspace / vision["plot_mask_path"]) as raster:
        plot_map = torch.from_numpy(raster.read(vision["plot_mask_layer"]).copy()).float()
    if plot_map.shape != (33, 33):
        plot_map = functional.interpolate(plot_map[None, None], size=(33, 33), mode="nearest")[0, 0]
    footprint = plot_map.round().long() == plot
    points = footprint.nonzero()
    d.require(len(points) > 0, "Nonempty SICKLE plot footprint")
    y0, x0 = points.min(0).values.tolist()
    y1, x1 = points.max(0).values.tolist()
    support = functional.interpolate(
        footprint[y0 : y1 + 1, x0 : x1 + 1][None, None].float(), size=(33, 33), mode="nearest"
    )[0, 0].bool()
    images, observations = [], []
    for aq in vision["acquisitions"]:
        image, when, quality = dataset._load_acquisition(workspace / aq["path"], "S2")
        fraction = float(quality[footprint].float().mean())
        d.require(
            when.isoformat() == aq["date"] and abs(fraction - aq["valid_plot_fraction"]) < 1e-7,
            "Registered SICKLE acquisition and plot QA",
        )
        images.append(isolate_plot_acquisition(image, quality, plot_map, plot))
        observations.append(
            Observation(
                row["source_id"],
                plot,
                csv_row["RIVER_PART"],
                csv_row["STANDARD_SEASON"],
                when,
                fraction,
            )
        )
    return images, [x.date for x in observations], observations, support


def sickle_mismatch(row, target, pool):
    images, dates, observations, support = target
    mode = (
        "different_plot_same_date"
        if row["task"] == "crop_identification"
        else "same_plot_different_date"
    )
    eligible = [
        obs
        for obs, (_, mask) in pool.items()
        if int((mask & support).sum()) * 2 >= int(support.sum())
    ]
    visible = [1, 2, 3]
    extra = [i for i in range(12) if i not in visible]
    changed, count = [], 0
    for image, observation in zip(images, observations):
        donor = match_donor(observation, eligible, mode)
        if donor is None:
            changed.append(image)
            continue
        donor_image, donor_mask = pool[donor]
        common = support & donor_mask
        replaced = image.clone()
        replaced[extra] = torch.where(common[None], donor_image[extra], image[extra])
        d.require(
            torch.equal(replaced[visible], image[visible]), "Mismatch preserves visible bands"
        )
        changed.append(replaced)
        count += int(not torch.equal(replaced, image))
    return changed, dates, count


def make_encoder(config):
    audit = d.read(d.checked(ROOT, config["encoder_audit"]))["provenance"]["runtime"]

    def bind(name):
        return d.checked(ROOT, {key: audit[name][key] for key in ("path", "sha256")})

    return build_visual_tokenizer(
        SimpleNamespace(
            stage1_checkpoint=bind("stage1_checkpoint"),
            dofa_checkpoint=bind("dofa_checkpoint"),
            dofa_source_root=Path(config["dofa_source_root"]),
        ),
        torch.device("cuda:0"),
    )


def semantics_and_answer(row):
    if row["task"] == "crop_identification":
        options = tuple(row["options"])
        letters = ("A", "B", "C")
        return 1, letters[options.index(row["answer"])], "choice", options, letters
    if row["task"] == "paddy_transplant_day":
        return 5, str(row["answer"]), "numeric", (), ()
    return 2, row["answer"], "short", (), ()


@torch.inference_mode()
def encode(encoder, visual_collator, row, images, dates, dataset, arm):
    if dataset == "agriculture_vision":
        wavelengths = [0.665, 0.560, 0.490, 0.800]
        visible = [0, 1, 2]
    else:
        wavelengths = [value / 1000 for value in row["visual_inputs"]["msi_wavelengths_nm"]]
        visible = [1, 2, 3]
    channels = visible if arm == "rgb" else list(range(len(wavelengths)))
    sources = [
        UnifiedAgriSample(
            sample_id=f"{row['sample_id']}:{i}",
            msi=image[channels],
            wavelengths={"msi": torch.tensor([wavelengths[k] for k in channels])},
            pair_id=row["sample_id"],
        )
        for i, image in enumerate(images)
    ]
    visual = encoder(visual_collator(sources).to("cuda:0"))
    task, answer, mode, options, letters = semantics_and_answer(row)
    semantics = AgriculturalSemantics(task_id=task)
    spatial = []
    for i in range(len(images)):
        mask = visual.mask[i] & (visual.token_type_ids[i] == 0)
        features = visual.tokens[i][mask].float().cpu()
        d.require(
            len(features) > 0 and bool(torch.isfinite(features).all()), "Finite spatial tokens"
        )
        spatial.append(
            Stage2Sample(
                sources[i].sample_id,
                features,
                torch.zeros(len(features), dtype=torch.long),
                semantics,
                pair_id=row["sample_id"],
                token_type_ids=torch.zeros(len(features), dtype=torch.long),
                token_wavelengths=torch.full((len(features),), float("nan")),
            )
        )
    if dates[0] is None:
        merged = spatial[0]
        merged = Stage2Sample(
            row["sample_id"],
            merged.visual_tokens,
            merged.modality_ids,
            semantics,
            pair_id=row["sample_id"],
            token_type_ids=merged.token_type_ids,
            token_wavelengths=merged.token_wavelengths,
        )
    else:
        offsets = torch.tensor([(when - dates[0]).days for when in dates], dtype=torch.float32)
        merged = merge_temporal_stage2_samples(
            spatial, offsets, sample_id=row["sample_id"], pair_id=row["sample_id"]
        )
    return VisionLanguageSample(merged, row["question"], answer, mode, options, letters)


@torch.inference_mode()
def encode_av_training_batch(encoder, collator, rows, images, arm):
    channels = 3 if arm == "rgb" else 4
    wavelengths = torch.tensor((0.665, 0.560, 0.490, 0.800)[:channels])
    inputs = [
        UnifiedAgriSample(
            sample_id=row["sample_id"],
            msi=image[:channels],
            wavelengths={"msi": wavelengths},
            pair_id=row["sample_id"],
        )
        for row, image in zip(rows, images)
    ]
    visual = encoder(collator(inputs).to("cuda:0"))
    mask = visual.mask & (visual.token_type_ids == 0)
    d.require(bool((mask.sum(1) == mask.sum(1)[0]).all()), "Matched spatial grids")
    tokens = visual.tokens[mask].float().cpu().reshape(len(rows), -1, visual.tokens.shape[-1])
    d.require(
        tokens.shape[1] > 0 and bool(torch.isfinite(tokens).all()), "Finite new spatial cache"
    )
    count = tokens.shape[1]
    zeros = torch.zeros(count, dtype=torch.long)
    wavelengths = torch.full((count,), float("nan"))
    return [
        VisionLanguageSample(
            Stage2Sample(
                row["sample_id"],
                values.clone(),
                zeros,
                AgriculturalSemantics(task_id=2),
                pair_id=row["sample_id"],
                token_type_ids=zeros,
                token_wavelengths=wavelengths,
            ),
            row["question"],
            row["answer"],
            "short",
        )
        for row, values in zip(rows, tokens)
    ]


def cache_full_epoch(config, out, dataset, rows, encoder, collate, workspace, loaders, lookup):
    count = config["cache_rows_per_shard"]
    d.require(count > 0 and count % config["batch"] == 0, "Shard boundaries align with updates")
    index = []
    for start in range(0, len(rows), count):
        chunk = rows[start : start + count]
        key = f"private_train_{start // count:04d}"
        path, receipt = out / f"{key}.pt", out / f"{key}.json"
        identities = d.prompt_hash(json.dumps([r["sample_id"] for r in chunk]))
        if receipt.is_file():
            saved = d.read(receipt)
            d.require(
                saved["start"] == start
                and saved["count"] == len(chunk)
                and saved["identities_sha256"] == identities,
                "Resumed cache shard identity",
            )
            d.checked(out, {"path": path.name, "sha256": saved["sha256"]})
            index.append(saved)
            continue
        pack = {arm: [] for arm in ARMS}
        if dataset == "agriculture_vision":
            tile_batch = config["encoder_batch"]
            for pos in range(0, len(chunk), tile_batch):
                members = chunk[pos : pos + tile_batch]
                images = [av_view(row, workspace)[0][0] for row in members]
                for arm in ARMS:
                    pack[arm].extend(
                        encode_av_training_batch(encoder, collate, members, images, arm)
                    )
        else:
            for row in chunk:
                images, dates, _, _ = sickle_view(
                    row, workspace, loaders["train"], lookup[row["source_id"]]
                )
                for arm in ARMS:
                    pack[arm].append(encode(encoder, collate, row, images, dates, dataset, arm))
        d.require(
            len(pack["rgb"]) == len(pack["spectral"]) == len(chunk)
            and all(
                a.stage2.sample_id == b.stage2.sample_id
                and a.stage2.visual_tokens.shape == b.stage2.visual_tokens.shape
                for a, b in zip(pack["rgb"], pack["spectral"])
            ),
            "Matched training shard",
        )
        tmp = path.with_suffix(".tmp")
        torch.save(pack, tmp)
        tmp.replace(path)
        saved = dict(
            path=path.name,
            sha256=d.digest(path),
            start=start,
            count=len(chunk),
            identities_sha256=identities,
        )
        d.write(receipt, saved)
        index.append(saved)
        atomic_write_json(
            out / "prepare_progress.json",
            dict(phase="encoding", split="train", completed=start + len(chunk), total=len(rows)),
        )
    return index


def prepare(config, out, dataset):
    workspace = Path(config["workspace"])
    train = load_rows(config, dataset, "train")
    val = load_rows(config, dataset, "development")
    d.require(
        {r["group_id"] for r in train}.isdisjoint(r["group_id"] for r in val),
        "Separated source groups",
    )
    if config.get("full_epoch"):
        selected, schedule = full_epoch_schedule(train, config["batch"], config["seed"])
        d.require(
            len(schedule) == config["full_epoch_steps"][dataset], "Registered full epoch length"
        )
    else:
        selected, schedule = paired_schedule(
            train, dataset, config["steps"], config["batch"], config["seed"]
        )
    val = development_rows(val, dataset, config["development_counts"][dataset], config["seed"])
    encoder = make_encoder(config)
    collate = MultimodalCollator(variable_bands="pad")
    if dataset == "sickle":
        source = workspace / "datasets/SICKLE/selected"
        loaders = {
            split: SickleTemporalDataset(source, original, sensors=("S2",), output_size=33)
            for split, original in (("train", "train"), ("development", "val"))
        }
        lookup = {r["UNIQUE_ID"]: r for ds in loaders.values() for r in ds.records}
        dev_views = {}
        pool = {}
        for row in val:
            key = row["source_id"]
            if key not in dev_views:
                dev_views[key] = sickle_view(row, workspace, loaders["development"], lookup[key])
                images, _, observations, support = dev_views[key]
                pool.update({obs: (image, support) for obs, image in zip(observations, images)})
    else:
        donors = av_donors(val)
    packet = {
        "train": {arm: [] for arm in ARMS},
        "development": {arm: [] for arm in (*ARMS, MISMATCH)},
        "metadata": [],
        "schedule": schedule,
    }
    splits = [("train", selected), ("development", val)]
    if config.get("full_epoch"):
        packet["train_shards"] = cache_full_epoch(
            config,
            out,
            dataset,
            selected,
            encoder,
            collate,
            workspace,
            loaders if dataset == "sickle" else None,
            lookup if dataset == "sickle" else None,
        )
        splits = [("development", val)]
    for split, rows in splits:
        for i, row in enumerate(rows, 1):
            if dataset == "agriculture_vision":
                images, dates = av_view(row, workspace)
                if split == "development":
                    wrong, wrong_dates = av_view(row, workspace, donors[row["sample_id"]])
                    d.require(torch.equal(images[0][:3], wrong[0][:3]), "Identical target RGB")
                    replaced = int(not torch.equal(images[0][3], wrong[0][3]))
            else:
                target = (
                    dev_views[row["source_id"]]
                    if split == "development"
                    else sickle_view(row, workspace, loaders["train"], lookup[row["source_id"]])
                )
                images, dates, _, _ = target
                if split == "development":
                    wrong, wrong_dates, replaced = sickle_mismatch(row, target, pool)
            pair = {arm: encode(encoder, collate, row, images, dates, dataset, arm) for arm in ARMS}
            if split == "development":
                pair[MISMATCH] = (
                    encode(encoder, collate, row, wrong, wrong_dates, dataset, MISMATCH)
                    if replaced
                    else pair["spectral"]
                )
                packet["metadata"].append(
                    {key: row[key] for key in ("sample_id", "group_id", "task", "answer")}
                    | {"slots": len(images), "replaced_slots": replaced}
                )
            d.require(
                len({p.stage2.visual_tokens.shape for p in pair.values()}) == 1,
                "Equal spatial-token budget across paired arms",
            )
            for arm, sample in pair.items():
                packet[split][arm].append(sample)
            if i % 16 == 0 or i == len(rows):
                atomic_write_json(
                    out / "prepare_progress.json",
                    dict(phase="encoding", split=split, completed=i, total=len(rows)),
                )
    cache = out / "private_cache.pt"
    torch.save(packet, out / "private_cache.tmp")
    (out / "private_cache.tmp").replace(cache)
    d.write(
        out / "prepared.json",
        dict(
            cache_sha256=d.digest(cache),
            train_questions=len(selected),
            development_questions=len(val),
            updates=len(schedule),
            exposures=sum(map(len, schedule)),
            schedule_sha256=d.prompt_hash(json.dumps(schedule)),
        ),
    )
    atomic_write_json(out / "prepare_progress.json", {"phase": "complete"})
