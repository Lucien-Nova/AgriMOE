"""Trace spectral inputs and task-specific mismatch on the frozen SICKLE pilot."""
from __future__ import annotations

import argparse
import os
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from agrimoe.data.stage4_cache import atomic_write_json
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts.audit_sickle_spectral_holdout_v1 import (
    parse_day,
    plot_id,
    replace_additional_s2_bands,
    score_transplant_days,
    sha256,
)
from scripts.run_sickle_paired_spectral_pilot_v1 import (
    LETTERS,
    NAMES,
    ROOT,
    TASKS,
    VISIBLE,
    load_pair,
)

SEED = 20261203
MIN_GAP = 28
MAX_QUALITY_GAP = 0.10
CONDITIONS = {"crop": "same_date_other_crop", "transplant": "same_plot_shifted"}


def temporal_matching(dates, quality):
    """Maximize one-to-one off-date replacements subject to preregistered constraints."""
    allowed = [
        sorted(
            (
                j
                for j in range(len(dates))
                if abs((day - dates[j]).days) >= MIN_GAP
                and abs(quality[i] - quality[j]) <= MAX_QUALITY_GAP + 1e-12
            ),
            key=lambda j: (
                abs(quality[i] - quality[j]),
                -abs((day - dates[j]).days),
                j,
            ),
        )
        for i, day in enumerate(dates)
    ]
    owners = {}

    def assign(i, visited):
        for j in allowed[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in owners or assign(owners[j], visited):
                owners[j] = i
                return True
        return False

    for i in sorted(range(len(dates)), key=lambda i: (len(allowed[i]), i)):
        assign(i, set())
    return {i: j for j, i in owners.items()}


def swap_bands(target, donor, support):
    changed = replace_additional_s2_bands(target, donor)
    changed[:, ~support] = target[:, ~support]
    d.require(torch.equal(changed[VISIBLE], target[VISIBLE]), "Original RGB retained")
    return changed


def make_pairs(dataset, records):
    import rasterio
    from scripts.prepare_sickle_temporal_vlm_cache import isolate_plot_acquisition

    positions = {r["UNIQUE_ID"]: i for i, r in enumerate(dataset.records)}
    targets = [
        (
            rec,
            load_pair(
                dataset,
                positions[rec["sample_id"]],
                rec,
                dataset.records[positions[rec["sample_id"]]],
            ),
        )
        for rec in records
    ]
    needed = {
        dt for rec, (_, days, _, _) in targets if rec["task"] == "crop" for dt in days
    }
    donors = []
    for row in dataset.records:
        if row["CROP"] not in NAMES:
            continue
        dated = {}
        for p in dataset._paths[row["UNIQUE_ID"]]["S2"]:
            when = dataset._date_from_name(p.name)
            if when in needed:
                dated.setdefault(when, p)
        if dated:
            donors.append((row, dated))

    @lru_cache(maxsize=256)
    def geometry(sample_id, plot):
        with rasterio.open(dataset.root / "masks/10m" / f"{sample_id}.tif") as src:
            raw = torch.from_numpy(src.read(1).copy()).float()
        plot_raster = dataset._resize(raw, "nearest")
        mask = plot_raster.round().long() == plot
        coords = mask.nonzero()
        if not len(coords):
            return None
        y0, x0 = coords.min(0).values.tolist()
        y1, x1 = coords.max(0).values.tolist()
        support = torch.nn.functional.interpolate(
            mask[y0 : y1 + 1, x0 : x1 + 1][None, None].float(),
            size=(33, 33),
            mode="nearest",
        )[0, 0].bool()
        return plot_raster, mask, support

    @lru_cache(maxsize=512)
    def acquire(path, sample_id, plot):
        geo = geometry(sample_id, plot)
        if geo is None:
            return None
        image, _, valid = dataset._load_acquisition(path, "S2")
        labels, mask, _ = geo
        quality = float(valid[mask].float().mean())
        return isolate_plot_acquisition(image, valid, labels, plot), quality

    output = []
    for rec, (views, days, obs, support) in targets:
        meta = dataset.records[positions[rec["sample_id"]]]
        plot = obs[0].plot
        selected = {}
        offsets = []
        chosen_donor = None
        if rec["task"] == "crop":
            ranked = []
            for donor, dated in donors:
                other = plot_id(donor["PLOT_ID"])
                if (
                    other is None
                    or other == plot
                    or donor["CROP"] == meta["CROP"]
                    or donor["STANDARD_SEASON"] != meta["STANDARD_SEASON"]
                ):
                    continue
                shared = [i for i, day in enumerate(days) if day in dated]
                if not shared:
                    continue
                key = (donor["UNIQUE_ID"], other)
                geo = geometry(*key)
                if geo is None:
                    continue
                common = support & geo[2]
                if 2 * int(common.sum()) < int(support.sum()):
                    continue
                good, gaps = {}, []
                for i in shared:
                    pair = acquire(dated[days[i]], *key)
                    if pair is None:
                        continue
                    image, quality = pair
                    gap = abs(obs[i].valid_fraction - quality)
                    if gap <= MAX_QUALITY_GAP + 1e-12:
                        changed = swap_bands(views[i].msi, image, common)
                        if not torch.equal(views[i].msi, changed):
                            good[i] = changed
                            gaps.append(gap)
                if good:
                    same_region = (
                        bool(meta["RIVER_PART"])
                        and meta["RIVER_PART"] == donor["RIVER_PART"]
                    )
                    ranked.append(
                        (-len(good), not same_region, sum(gaps) / len(gaps), key, good)
                    )
            if ranked:
                _, _, _, chosen_donor, selected = min(ranked, key=lambda v: v[:-1])
        else:
            plan = temporal_matching(days, [o.valid_fraction for o in obs])
            for i, j in plan.items():
                changed = swap_bands(views[i].msi, views[j].msi, support)
                if not torch.equal(changed, views[i].msi):
                    selected[i] = changed
                    offsets.append((days[j] - days[i]).days)
        wrong = [
            replace(view, msi=selected[i]) if i in selected else view
            for i, view in enumerate(views)
        ]
        average = torch.stack([view.msi for view in views]).mean(0)
        muted = [
            replace(view, msi=swap_bands(view.msi, average, support)) for view in views
        ]
        audit = dict(
            task=rec["task"],
            plot=plot,
            dates=len(days),
            replaced=len(selected),
            full=len(selected) == len(days),
            offset_days=offsets,
        )
        private = dict(
            target=rec["sample_id"],
            donor=chosen_donor,
            slots=[days[i].isoformat() for i in sorted(selected)],
            **audit,
        )
        output.append((views, wrong, muted, days, audit, private))
    return output


def encode_views(encoder, collator, views, days):
    from agrimoe.data import (
        Stage2Sample,
        AgriculturalSemantics,
        merge_temporal_stage2_samples,
    )

    with torch.no_grad():
        output = encoder(collator(views).to("cuda:0"))
    daily = []
    for i, view in enumerate(views):
        selection = output.mask[i] & (output.token_type_ids[i] == 0)
        tokens = output.tokens[i][selection].float().cpu()
        daily.append(
            Stage2Sample(
                view.sample_id,
                tokens,
                torch.zeros(len(tokens), dtype=torch.long),
                AgriculturalSemantics(),
            )
        )
    return merge_temporal_stage2_samples(
        daily,
        torch.tensor([(date - days[0]).days for date in days], dtype=torch.float32),
        sample_id=views[0].sample_id,
        pair_id=None,
    ).visual_tokens


def run(c, root):
    from agrimoe.data import MultimodalCollator, SickleTemporalDataset
    from scripts import agrimoe_lora_scale_data_v1 as data
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_paper_campaign_v1 import plain_controls
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint
    from scripts.prepare_sickle_temporal_vlm_cache import build_visual_tokenizer
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory, verify_seal

    original = Path(c["pilot_dir"])
    outer = verify_seal(original, "measurement_seal.json")
    d.require(
        outer["pilot_summary.json"] == c["pilot_summary_sha256"], "Frozen pilot result"
    )
    arm = verify_seal(original / "msi", "measurement_seal.json")
    d.require(
        arm["final.pt"] == c["checkpoint_sha256"], "Frozen adapted RGB+MSI checkpoint"
    )
    pilot = d.read(original / "registration.json")
    ready = d.read(original / "prepared.json")
    private_cache = d.checked(
        ROOT,
        {
            "path": str(original / "private_paired_cache.pt"),
            "sha256": ready["cache_sha256"],
        },
    )
    saved = torch.load(
        private_cache, map_location="cpu", weights_only=False, mmap=True
    )["samples"]["val"]["msi"]
    entry = d.read(d.checked(ROOT, pilot["paired_cache_audit"]))
    records = entry["records"]["val"]
    d.require(len(records) == len(saved) == 24, "Original 24 recipients")
    dataset = SickleTemporalDataset(
        pilot["sickle_root"],
        "val",
        sensors=("S2",),
        output_size=33,
        max_acquisitions=entry["max_acquisitions"],
        mask_resolution="10m",
    )
    atomic_write_json(
        root / "progress.json", dict(phase="selecting_donors", completed=0, total=24)
    )
    pairs = make_pairs(dataset, records)
    atomic_write_json(root / "private_pair_schedule.json", [p[-1] for p in pairs])
    for task in TASKS:
        rows = [p[4] for p in pairs if p[4]["task"] == task]
        print(
            task,
            "full",
            sum(p["full"] for p in rows),
            "slots",
            sum(p["replaced"] for p in rows),
            "/",
            sum(p["dates"] for p in rows),
            flush=True,
        )
    atomic_write_json(
        root / "progress.json", dict(phase="encoding", completed=0, total=24)
    )
    runtime = d.read(d.checked(ROOT, pilot["encoder_audit"]))["provenance"]["runtime"]

    def bind(label):
        return d.checked(ROOT, {k: runtime[label][k] for k in ("path", "sha256")})

    encoder = build_visual_tokenizer(
        SimpleNamespace(
            stage1_checkpoint=bind("stage1_checkpoint"),
            dofa_checkpoint=bind("dofa_checkpoint"),
            dofa_source_root=Path(pilot["dofa_source_root"]),
        ),
        torch.device("cuda:0"),
    )
    visual_collator = MultimodalCollator(variable_bands="pad")
    feature_rows = []
    for i, (regular, wrong, mean, days, meta, _) in enumerate(pairs):
        base = saved[i].stage2.visual_tokens
        recoded = encode_views(encoder, visual_collator, regular, days)
        d.require(
            torch.allclose(recoded, base, rtol=1e-4, atol=1e-5),
            "Clean recode matches sealed input cache",
        )
        alternatives = {
            "correct": base,
            "mean": encode_views(encoder, visual_collator, mean, days),
        }
        if meta["replaced"]:
            alternatives["wrong"] = encode_views(encoder, visual_collator, wrong, days)
        d.require(
            all(v.shape == base.shape for v in alternatives.values()),
            "Identical visual token counts",
        )
        feature_rows.append(alternatives)
        atomic_write_json(
            root / "progress.json", dict(phase="encoding", completed=i + 1, total=24)
        )
    del encoder
    torch.cuda.empty_cache()
    atomic_write_json(
        root / "progress.json", dict(phase="loading_model", completed=0, total=24)
    )
    frozen = d.read(d.checked(ROOT, pilot["model_freeze"]))
    balance = d.read(d.checked(ROOT, frozen["source_registration"]))
    source, record, _, _, _, _ = data.base_inputs(balance)
    model, collator, crop, blind = d.load_model(
        source, record, Path(balance["asset_root"])
    )
    bank = torch.load(
        original / "msi/final.pt", map_location="cpu", weights_only=False
    )["trainable_model"]
    d.restore_bank(model, bank)
    del bank
    before = fingerprint(model.state_dict())
    controls = plain_controls(model)
    language_model = model.language_model
    base_lm = (
        language_model.get_base_model()
        if hasattr(language_model, "get_base_model")
        else language_model
    )
    captured = {}

    def look_in(module, args, kwargs):
        if "input" not in captured:
            value = kwargs.get("inputs_embeds")
            mask = kwargs.get("attention_mask")
            d.require(
                value is not None and mask is not None and value.shape[0] == 1,
                "Actual LM embedding and attention mask",
            )
            captured["input"] = value.detach().float().cpu()
            captured["mask"] = mask.detach().cpu()

    def look_out(module, args, output):
        if "first_probs" not in captured:
            captured["first_probs"] = (
                output.logits[0, -1].detach().float().softmax(-1).cpu()
            )

    origin_predictions = d.read(original / "msi/private_predictions.json")["msi"]
    raw = []
    with base_lm.register_forward_pre_hook(
        look_in, with_kwargs=True
    ), base_lm.register_forward_hook(look_out):
        for i, features in enumerate(feature_rows):
            sample = saved[i]
            values = {}
            baseline = None
            for condition, tokens in features.items():
                clean = replace(
                    sample,
                    stage2=replace(sample.stage2, visual_tokens=tokens),
                    answer="__INFERENCE_ONLY__",
                )
                batch = collator([sanitize_sample(clean, format_question=True)]).to(
                    "cuda:0"
                )
                blind.assert_label_blind(batch)
                crop.mode_guard(model)
                d.require(
                    torch.equal(batch.stage2.visual_tokens[0].cpu(), tokens),
                    "Actual collated cache input",
                )
                captured.clear()
                with torch.inference_mode(), torch.autocast(
                    "cuda", dtype=torch.bfloat16
                ):
                    answer = model.generate(batch, max_new_tokens=8, min_new_tokens=1)[
                        0
                    ]
                evidence = dict(
                    answer=answer,
                    visual_tokens=len(tokens),
                    lm_tokens=int(captured["mask"].sum()),
                )
                if condition == "correct":
                    baseline = dict(captured)
                    evidence["prediction_replayed"] = answer == origin_predictions[i]
                else:
                    d.require(
                        baseline is not None
                        and torch.equal(captured["mask"], baseline["mask"]),
                        "Fixed LM attention mask",
                    )
                    delta = (captured["input"] - baseline["input"]).abs()
                    valid = baseline["mask"].bool()
                    evidence.update(
                        feature_changed=not torch.equal(tokens, features["correct"]),
                        lm_changed_rows=int((delta.amax(-1) > 0)[valid].sum()),
                        lm_max_abs_delta=float(delta[valid].max()),
                        first_token_tv=float(
                            (captured["first_probs"] - baseline["first_probs"])
                            .abs()
                            .sum()
                            / 2
                        ),
                    )
                values[condition] = evidence
            raw.append(
                dict(meta=pairs[i][4], reference=sample.answer, conditions=values)
            )
            atomic_write_json(
                root / "progress.json", dict(phase="tracing", completed=i + 1, total=24)
            )
    d.require(
        fingerprint(model.state_dict()) == before and plain_controls(model) == controls,
        "Frozen model and runtime",
    )
    atomic_write_json(root / "private_trace.json", raw)
    results = summarize(raw)
    atomic_write_json(root / "summary.json", results)
    seal_directory(
        root,
        "measurement_seal.json",
        [
            "registration.json",
            "private_pair_schedule.json",
            "private_trace.json",
            "summary.json",
        ],
    )
    atomic_write_json(
        root / "progress.json", dict(phase="complete", completed=24, total=24)
    )


def summarize(rows):
    from agrimoe.evaluation.formal_vlm import parse_prediction
    from scripts.aggregate_agrimoe_paper_campaign_v1 import cluster_interval

    def parsed(task, answer):
        return (
            parse_day(answer)
            if task == "transplant"
            else parse_prediction(
                answer, answer_mode="choice", valid_letters=LETTERS, options=NAMES
            )
        )

    def compare(group, condition, task):
        if not group:
            return dict(samples=0)
        first = [r["conditions"]["correct"] for r in group]
        second = [r["conditions"][condition] for r in group]
        a = [parsed(task, r["answer"]) for r in first]
        b = [parsed(task, r["answer"]) for r in second]
        items = dict(
            samples=len(group),
            plots=len({r["meta"]["plot"] for r in group}),
            features_different=sum(r["feature_changed"] for r in second),
            actual_lm_inputs_different=sum(r["lm_changed_rows"] > 0 for r in second),
            median_lm_changed_rows=float(
                np.median([r["lm_changed_rows"] for r in second])
            ),
            max_lm_embedding_delta=max(r["lm_max_abs_delta"] for r in second),
            median_first_token_tv=float(
                np.median([r["first_token_tv"] for r in second])
            ),
            maximum_first_token_tv=max(r["first_token_tv"] for r in second),
            parsed_outputs_changed=sum(x != y for x, y in zip(a, b)),
        )
        refs = [r["reference"] for r in group]
        if task == "crop":
            items.update(
                correct_input_correct=sum(x == r for x, r in zip(a, refs)),
                changed_input_correct=sum(x == r for x, r in zip(b, refs)),
            )
        else:
            days = list(map(int, refs))
            items.update(
                correct_input=score_transplant_days([r["answer"] for r in first], days),
                changed_input=score_transplant_days(
                    [r["answer"] for r in second], days
                ),
            )
            paired = [
                (abs(x - r), abs(y - r), (task, str(row["meta"]["plot"])))
                for x, y, r, row in zip(a, b, days, group)
                if x is not None and y is not None
            ]
            if paired:
                clean, changed, plots = zip(*paired)
                stats = cluster_interval(changed, clean, plots, macro=False)
                items.update(
                    paired_mae_samples=len(paired),
                    changed_minus_correct_mae_days=stats["difference"],
                    paired_mae_ci95_days=[stats["ci95_lower"], stats["ci95_upper"]],
                )
        return items

    results = {}
    for task in TASKS:
        cohort = [r for r in rows if r["meta"]["task"] == task]
        matched = [r for r in cohort if r["meta"]["replaced"]]
        full = [r for r in matched if r["meta"]["full"]]
        offsets = [x for r in matched for x in r["meta"]["offset_days"]]
        results[task] = dict(
            targeted_condition=CONDITIONS[task],
            samples=len(cohort),
            dates=sum(r["meta"]["dates"] for r in cohort),
            dates_replaced=sum(r["meta"]["replaced"] for r in cohort),
            dates_in_matched_examples=sum(r["meta"]["dates"] for r in matched),
            absolute_gap_days_range=[min(map(abs, offsets)), max(map(abs, offsets))]
            if offsets
            else None,
            full_match=compare(full, "wrong", task),
            partial_only=compare(
                [r for r in matched if not r["meta"]["full"]], "wrong", task
            ),
            any_match=compare(matched, "wrong", task),
            temporal_mean=compare(cohort, "mean", task),
        )
    return dict(
        status="COMPLETE_INTERNAL_TARGETED_PROBE",
        independent_confirmation=False,
        optimizer_updates=0,
        source_prediction_exact_replay=sum(
            r["conditions"]["correct"]["prediction_replayed"] for r in rows
        ),
        samples=len(rows),
        results=results,
    )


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
    args = parser.parse_args()
    d.require(sha256(args.config) == args.config_sha256, "Bound registration")
    c = d.read(args.config)
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    d.require(c["source_tree_sha256"] == tree_digest(), "Frozen source")
    uuid = c["gpu_uuid"]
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
    root = ROOT / c["output_dir"]
    root.mkdir(exist_ok=False)
    (root / "registration.json").write_bytes(args.config.read_bytes())
    with strict_determinism():
        run(c, root)


if __name__ == "__main__":
    main()
