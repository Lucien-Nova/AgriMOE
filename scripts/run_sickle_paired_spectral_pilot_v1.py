"""Matched v9 LoRA pilot on historically used SICKLE Train/Val plots."""
from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from agrimoe.data.stage4_cache import atomic_write_json
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts.audit_sickle_spectral_holdout_v1 import (
    Observation,
    match_donor,
    parse_day,
    plot_id,
    replace_additional_s2_bands,
    score_transplant_days,
    sha256,
)

ROOT = Path(__file__).resolve().parents[1]
SEED, STEPS, BATCH = 20261203, 128, 8
ARMS = ("rgb", "msi")
MODES = ("different_plot_same_date", "same_plot_different_date")
NAMES = ("Paddy", "Banana", "Coconut")
LETTERS = ("A", "B", "C")
TASKS = ("crop", "transplant")
VISIBLE = [1, 2, 3]


def balanced_schedule(tasks, steps=STEPS):
    rng = random.Random(SEED)
    pools = {
        task: [i for i, name in enumerate(tasks) if name == task] for task in TASKS
    }
    if set(tasks) != set(TASKS):
        raise ValueError("Expected both registered tasks")
    order = {}
    half = BATCH // 2
    for task, pool in pools.items():
        data_order = []
        while len(data_order) < steps * half:
            data_order.extend(rng.sample(pool, len(pool)))
        order[task] = data_order
    return [
        [order[task][step * half + i] for i in range(half) for task in TASKS]
        for step in range(steps)
    ]


def load_pair(dataset, index, rec, meta):
    from scripts.prepare_sickle_temporal_vlm_cache import (
        TaskSelection,
        paired_temporal_sources,
    )

    raw = dataset[index]
    selection = TaskSelection(index, rec["sample_id"], rec["task"], rec["answer"])
    _, sources, dates = paired_temporal_sources(raw, selection)
    d.require(
        [dt.isoformat() for dt in dates] == rec["dates"], "Frozen acquisition dates"
    )
    plot = plot_id(meta["PLOT_ID"])
    footprint = raw.target["mask_layers"][0].round().long() == plot
    coords = footprint.nonzero()
    d.require(bool(len(coords)), "Nonempty plot footprint")
    y0, x0 = coords.min(0).values.tolist()
    y1, x1 = coords.max(0).values.tolist()
    support = torch.nn.functional.interpolate(
        footprint[y0 : y1 + 1, x0 : x1 + 1][None, None].float(),
        size=(33, 33),
        mode="nearest",
    )[0, 0].bool()
    slots = raw.time_masks["S2"].nonzero().flatten().tolist()
    observations = [
        Observation(
            raw.sample_id,
            plot,
            meta["RIVER_PART"],
            meta["STANDARD_SEASON"],
            when,
            float(raw.pixel_valid_masks["S2"][slot][footprint].float().mean()),
        )
        for slot, when in zip(slots, dates)
    ]
    return (
        [replace(view, target=None, metadata={}) for view in sources],
        dates,
        observations,
        support,
    )


def prepare(c, root):
    from agrimoe.data import (
        AgriculturalSemantics,
        MultimodalCollator,
        SickleTemporalDataset,
        Stage2Sample,
        VisionLanguageSample,
        merge_temporal_stage2_samples,
    )
    from scripts.build_agrimoe_track_b_cache import _load_question_embeddings
    from scripts.prepare_sickle_temporal_vlm_cache import (
        build_visual_tokenizer,
        task_question,
    )

    device = torch.device("cuda:0")
    entry = d.read(d.checked(ROOT, c["paired_cache_audit"]))
    d.require(
        entry["validation"]["passed"]
        and entry["counts"]
        == {
            "train": {"crop": 120, "transplant": 120},
            "val": {"crop": 12, "transplant": 12},
        },
        "Frozen pilot cohort",
    )
    records = entry["records"]
    datasets = {
        s: SickleTemporalDataset(
            c["sickle_root"],
            s,
            sensors=("S2",),
            output_size=33,
            max_acquisitions=entry["max_acquisitions"],
            mask_resolution="10m",
        )
        for s in records
    }
    indexes = {
        s: {r["UNIQUE_ID"]: i for i, r in enumerate(ds.records)}
        for s, ds in datasets.items()
    }
    metadata = {
        s: [datasets[s].records[indexes[s][r["sample_id"]]] for r in rows]
        for s, rows in records.items()
    }
    plots = {s: {plot_id(r["PLOT_ID"]) for r in rows} for s, rows in metadata.items()}
    d.require(
        None not in plots["train"] | plots["val"] and not plots["train"] & plots["val"],
        "Plot isolation",
    )
    plot_counts = {s: len(ids) for s, ids in plots.items()}
    atomic_write_json(
        root / "prep_progress.json", dict(phase="encoder_setup", plots=plot_counts)
    )
    runtime = d.read(d.checked(ROOT, c["encoder_audit"]))["provenance"]["runtime"]

    def bind(label):
        return d.checked(ROOT, {k: runtime[label][k] for k in ("path", "sha256")})

    questions = {task: task_question(task) for task in TASKS}
    embeddings = dict(
        zip(
            TASKS,
            _load_question_embeddings(
                list(questions.values()), Path(runtime["qwen_model"]), device, 2
            ),
        )
    )
    encoder = build_visual_tokenizer(
        SimpleNamespace(
            stage1_checkpoint=bind("stage1_checkpoint"),
            dofa_checkpoint=bind("dofa_checkpoint"),
            dofa_source_root=Path(c["dofa_source_root"]),
        ),
        device,
    )
    semantics = {
        "crop": AgriculturalSemantics(
            task_id=1, task_description="Identify the crop in the plot."
        ),
        "transplant": AgriculturalSemantics(
            task_id=5, task_description="Estimate the paddy transplanting day."
        ),
    }
    collator = MultimodalCollator(variable_bands="pad")

    def encode(views, dates, rec):
        with torch.no_grad():
            visual = encoder(collator(views).to(device))
        task = rec["task"]
        per_date = []
        for i, view in enumerate(views):
            spatial = visual.mask[i] & (visual.token_type_ids[i] == 0)
            tokens = visual.tokens[i][spatial].float().cpu()
            d.require(
                len(tokens) > 0 and bool(torch.isfinite(tokens).all()),
                "Finite spatial input",
            )
            per_date.append(
                Stage2Sample(
                    view.sample_id,
                    tokens,
                    torch.zeros(len(tokens), dtype=torch.long),
                    semantics[task],
                    text_embedding=embeddings[task],
                    token_type_ids=torch.zeros(len(tokens), dtype=torch.long),
                    token_wavelengths=torch.full((len(tokens),), float("nan")),
                )
            )
        fused = merge_temporal_stage2_samples(
            per_date,
            torch.tensor([(dt - dates[0]).days for dt in dates], dtype=torch.float32),
            sample_id=rec["sample_id"],
            pair_id=rec["pair_id"],
        )
        if task == "crop":
            return VisionLanguageSample(
                fused,
                questions[task],
                LETTERS[NAMES.index(rec["answer"])],
                "choice",
                NAMES,
                LETTERS,
            )
        answer = parse_day(rec["answer"])
        d.require(answer is not None, "Valid transplant day")
        return VisionLanguageSample(fused, questions[task], str(answer), "numeric")

    def load(split, rec, meta):
        return load_pair(datasets[split], indexes[split][rec["sample_id"]], rec, meta)

    val = [load("val", rec, meta) for rec, meta in zip(records["val"], metadata["val"])]
    pool = {
        obs: (view, support)
        for views, _, observations, support in val
        for view, obs in zip(views, observations)
    }
    samples = {
        "train": {arm: [] for arm in ARMS},
        "val": {arm: [] for arm in (*ARMS, *MODES)},
    }
    coverage = []
    for split, rows in records.items():
        for i, (rec, meta) in enumerate(zip(rows, metadata[split])):
            full, dates, observations, support = (
                val[i] if split == "val" else load(split, rec, meta)
            )
            rgb = [
                replace(
                    view,
                    msi=view.msi[VISIBLE],
                    wavelengths={"msi": view.wavelengths["msi"][VISIBLE]},
                )
                for view in full
            ]
            pair = {"rgb": encode(rgb, dates, rec), "msi": encode(full, dates, rec)}
            budget = pair["msi"].stage2.visual_tokens.shape
            if split == "val":
                counts = dict(task=rec["task"], dates=len(dates))
                candidates = [
                    obs
                    for obs, (_, mask) in pool.items()
                    if int((support & mask).sum()) * 2 >= int(support.sum())
                ]
                for mode in MODES:
                    changed = []
                    n = 0
                    for target, view in zip(observations, full):
                        donor = match_donor(target, candidates, mode)
                        if donor is None:
                            changed.append(view)
                            continue
                        donor_image, mask = pool[donor]
                        bands = replace_additional_s2_bands(view.msi, donor_image.msi)
                        bands[:, ~(support & mask)] = view.msi[:, ~(support & mask)]
                        d.require(
                            torch.equal(bands[VISIBLE], view.msi[VISIBLE]),
                            "RGB preserved",
                        )
                        n += not torch.equal(bands, view.msi)
                        changed.append(replace(view, msi=bands))
                    counts[mode] = n
                    pair[mode] = encode(changed, dates, rec) if n else pair["msi"]
                coverage.append(counts)
            for arm, sample in pair.items():
                d.require(
                    sample.stage2.visual_tokens.shape == budget,
                    "Equal optical spatial budget",
                )
                samples[split][arm].append(sample)
            if (i + 1) % 8 == 0 or i + 1 == len(rows):
                atomic_write_json(
                    root / "prep_progress.json",
                    dict(
                        phase="encoding", split=split, completed=i + 1, total=len(rows)
                    ),
                )
    cache = root / "private_paired_cache.pt"
    temporary = cache.with_suffix(".tmp")
    torch.save(
        dict(
            samples=samples,
            tasks={s: [r["task"] for r in rows] for s, rows in records.items()},
            val_plots=[plot_id(r["PLOT_ID"]) for r in metadata["val"]],
            coverage=coverage,
        ),
        temporary,
    )
    temporary.replace(cache)
    atomic_write_json(
        root / "prepared.json",
        dict(
            cache_sha256=sha256(cache), plots=plot_counts, train_pairs=240, val_pairs=24
        ),
    )
    atomic_write_json(
        root / "prep_progress.json", dict(phase="complete", plots=plot_counts)
    )


def train(c, root, arm):
    from scripts import agrimoe_lora_scale_data_v1 as data
    from scripts.agrimoe_arm_integrity_v1 import (
        assert_arm_integrity,
        capture_arm_integrity,
    )
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_training_targets_v1 import training_batch
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint
    from scripts.train_agrimoe_direct_residual_formal_v1 import _ce_loss
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory

    out = root / arm
    out.mkdir(exist_ok=False)

    def progress(phase, **extra):
        atomic_write_json(out / "progress.json", dict(phase=phase, **extra))

    progress("loading")
    ready = d.read(root / "prepared.json")
    cache = d.checked(
        ROOT,
        {
            "path": str(root / "private_paired_cache.pt"),
            "sha256": ready["cache_sha256"],
        },
    )
    packet = torch.load(cache, map_location="cpu", weights_only=False, mmap=True)
    frozen = d.read(d.checked(ROOT, c["model_freeze"]))
    balance = d.read(d.checked(ROOT, frozen["source_registration"]))
    source, record, original, _, _, _ = data.base_inputs(balance)
    assets = Path(balance["asset_root"])
    model, collator, crop, blind = d.load_model(source, record, assets)
    bank = torch.load(
        d.checked(ROOT, frozen["checkpoint"]), map_location="cpu", weights_only=False
    )["trainable_model"]
    d.restore_bank(model, bank)
    before = fingerprint(model.state_dict())
    expected = d.read(Path(frozen["completed_run"]) / "candidate/final_runtime.json")
    d.require(before == expected["after_model"], "Exact shared v9 parent")
    parent = d.read(d.checked(assets, original["parent_registration"]))
    names = d.read(d.checked(assets, parent["bindings"]["optimizer_audit"]))[
        "trainable_names"
    ]["lora"]
    parameters = dict(model.named_parameters())
    active = [parameters[n] for n in names]
    d.require(
        set(names) <= set(bank) and sum(p.numel() for p in active) == 3686400,
        "Shared LoRA whitelist",
    )
    for parameter in active:
        parameter.requires_grad_(True)
    integrity = capture_arm_integrity(model, names)
    optimizer = torch.optim.AdamW(active, lr=1e-5, weight_decay=0.01)
    rows = packet["samples"]["train"][arm]
    schedule = balanced_schedule(packet["tasks"]["train"])
    with (out / "loss.jsonl").open("x", buffering=1) as log:
        for step, indices in enumerate(schedule, start=1):
            optimizer.zero_grad(set_to_none=True)
            value = 0.0
            for i in indices:
                sample = rows[i]
                batch = training_batch([sample], collator).to("cuda:0")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = _ce_loss(model, batch, (sample.answer,))
                d.require(bool(torch.isfinite(loss)), "Finite training loss")
                (loss / BATCH).backward()
                value += loss.item() / BATCH
            torch.nn.utils.clip_grad_norm_(active, 1.0, error_if_nonfinite=True)
            optimizer.step()
            log.write(json.dumps(dict(step=step, loss=value)) + "\n")
            progress("training", completed=step, total=STEPS, loss=value)
    assert_arm_integrity(model, integrity)
    model.requires_grad_(False).eval()
    optimizer.zero_grad(set_to_none=True)
    predictions = {}
    for condition in (arm,) if arm == "rgb" else (arm, *MODES):
        predicted = []
        for sample in packet["samples"]["val"][condition]:
            clean = replace(
                sanitize_sample(sample, format_question=True),
                answer="__INFERENCE_ONLY__",
            )
            batch = collator([clean]).to("cuda:0")
            blind.assert_label_blind(batch)
            crop.mode_guard(model)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                predicted.append(
                    model.generate(batch, max_new_tokens=8, min_new_tokens=1)[0]
                )
        predictions[condition] = predicted
        progress("evaluated", condition=condition, samples=len(predicted))
    atomic_write_json(out / "private_predictions.json", predictions)
    torch.save(
        {"trainable_model": {n: model.state_dict()[n].cpu() for n in bank}},
        out / "final.pt",
    )
    atomic_write_json(
        out / "run_summary.json",
        dict(
            updates=STEPS,
            exposures=STEPS * BATCH,
            prepared_cache_sha256=ready["cache_sha256"],
            model_before_sha256=before,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        ),
    )
    seal_directory(
        out,
        "measurement_seal.json",
        ["private_predictions.json", "loss.jsonl", "final.pt", "run_summary.json"],
    )
    progress("complete", completed=STEPS, total=STEPS)


def evaluate(root):
    from agrimoe.evaluation.formal_vlm import parse_prediction
    from scripts.aggregate_agrimoe_paper_campaign_v1 import cluster_interval
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory, verify_seal

    ready = d.read(root / "prepared.json")
    cache = root / "private_paired_cache.pt"
    d.require(sha256(cache) == ready["cache_sha256"], "Frozen matched input cache")
    packet = torch.load(cache, map_location="cpu", weights_only=False, mmap=True)
    raw, runtimes = {}, []
    for arm in ARMS:
        out = root / arm
        verify_seal(out, "measurement_seal.json")
        runtimes.append(d.read(out / "run_summary.json"))
        raw.update(d.read(out / "private_predictions.json"))
    d.require(
        all(
            r["updates"] == STEPS
            and r["exposures"] == STEPS * BATCH
            and r["prepared_cache_sha256"] == ready["cache_sha256"]
            for r in runtimes
        )
        and len({r["model_before_sha256"] for r in runtimes}) == 1,
        "Matched training evidence",
    )
    tasks = packet["tasks"]["val"]
    plots = packet["val_plots"]
    references = [item.answer for item in packet["samples"]["val"]["rgb"]]
    coverage = packet["coverage"]
    d.require(
        set(raw) == {*ARMS, *MODES}
        and all(len(p) == len(tasks) == 24 for p in raw.values()),
        "Complete evaluation",
    )

    def items(task, condition, indices):
        pred = [raw[condition][i] for i in indices]
        ref = [references[i] for i in indices]
        if task == "crop":
            parsed = [
                parse_prediction(
                    p, answer_mode="choice", valid_letters=LETTERS, options=NAMES
                )
                for p in pred
            ]
            outcomes = [a == b for a, b in zip(parsed, ref)]
            metrics = dict(
                samples=len(indices),
                correct=sum(outcomes),
                accuracy=sum(outcomes) / len(indices),
                parse_failures=sum(not p for p in parsed),
            )
        else:
            day = list(map(int, ref))
            metrics = score_transplant_days(pred, day)
            parsed_days = [parse_day(answer) for answer in pred]
            outcomes = [
                p is not None and abs(p - r) <= 7 for p, r in zip(parsed_days, day)
            ]
        return metrics, outcomes

    result = {}
    for task in TASKS:
        indices = [i for i, t in enumerate(tasks) if t == task]
        arm_a, base = items(task, "rgb", indices)
        arm_b, full = items(task, "msi", indices)

        def difference(a, b, subset):
            values = cluster_interval(
                a, b, [(task, str(plots[i])) for i in subset], macro=False
            )
            return {
                "difference": values["difference"],
                "ci95": [values["ci95_lower"], values["ci95_upper"]],
                "plots": len({plots[i] for i in subset}),
            }

        record = {
            "rgb": arm_a,
            "msi": arm_b,
            "msi_minus_rgb": difference(full, base, indices),
            "mismatch": {},
        }
        for mode in MODES:
            subset = [i for i in indices if coverage[i][mode] > 0]
            detail = dict(
                matched_samples=len(subset),
                all_slots=sum(coverage[i]["dates"] for i in indices),
                replaced_slots=sum(coverage[i][mode] for i in indices),
                eligible_slots=sum(coverage[i]["dates"] for i in subset),
            )
            if subset:
                actual, values = items(task, mode, subset)
                matched_ref, matched = items(task, "msi", subset)
                detail.update(
                    wrong=actual,
                    correct_on_same_items=matched_ref,
                    correct_minus_wrong=difference(matched, values, subset),
                )
            record["mismatch"][mode] = detail
        result[task] = record
    summary = dict(
        status="COMPLETE_INTERNAL_PILOT",
        independent_confirmation=False,
        training_updates_per_arm=STEPS,
        training_exposures_per_arm=STEPS * BATCH,
        plot_counts=ready["plots"],
        metrics=result,
    )
    atomic_write_json(root / "pilot_summary.json", summary)
    seal_directory(
        root,
        "measurement_seal.json",
        [
            "registration.json",
            "prepared.json",
            "rgb/measurement_seal.json",
            "msi/measurement_seal.json",
            "pilot_summary.json",
        ],
    )
    print(json.dumps(summary, indent=2), flush=True)


def main():
    from scripts.agrimoe_deterministic_update_v1 import strict_determinism
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument(
        "--phase", choices=("prepare", *ARMS, "evaluate"), required=True
    )
    args = parser.parse_args()
    d.require(d.digest(args.config) == args.config_sha256, "Bound registration")
    c = d.read(args.config)
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    d.require(
        tree_digest() == c["source_tree_sha256"]
        and c["steps"] == STEPS
        and c["batch"] == BATCH,
        "Frozen source and budget",
    )
    root = ROOT / c["output_dir"]
    if args.phase == "prepare":
        root.mkdir(exist_ok=False)
        (root / "registration.json").write_bytes(args.config.read_bytes())
    else:
        d.require(
            d.digest(root / "registration.json") == args.config_sha256,
            "Same controller registration",
        )
    if args.phase == "evaluate":
        d.require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU scoring only")
        evaluate(root)
        return
    uuid = c["gpu"][args.phase]
    d.require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == uuid, "Registered GPU visibility"
    )
    check_gpu_resource(
        dict(
            gpu_uuid=uuid, min_free_bytes=24 * 1024 ** 3, require_no_compute_apps=False
        )
    )
    props = torch.cuda.get_device_properties(0)
    d.require(
        torch.cuda.device_count() == 1 and normalized_uuid(props.uuid) == uuid,
        "Registered GPU",
    )
    torch.cuda.set_per_process_memory_fraction(20 * 1024 ** 3 / props.total_memory)
    torch.set_num_threads(1)
    seed_everything(SEED)
    with strict_determinism():
        if args.phase == "prepare":
            prepare(c, root)
        else:
            train(c, root, args.phase)


if __name__ == "__main__":
    main()
