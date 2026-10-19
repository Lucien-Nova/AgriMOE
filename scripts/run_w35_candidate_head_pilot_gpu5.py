#!/usr/bin/env python3
"""Frozen W35 features, isolated answer-head pilot, and one sealed Train validation gate."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from scripts.prepare_w35_candidate_head_pilot import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
GPU5 = "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82"


def checked(spec):
    p = Path(spec["path"])
    if not p.is_absolute():
        p = ROOT / p
    if digest(p) != spec["sha256"]:
        raise ValueError(f"Registered pilot artifact changed: {p}")
    return p


def load_public(config, name):
    root = ROOT / config["split_dir"]
    manifest = json.loads(checked(config["split_manifest"]).read_text())
    path = root / f"{name}_public.json"
    if digest(path) != manifest["file_sha256"][path.name]:
        raise ValueError(f"Public identity changed: {name}")
    return json.loads(path.read_text())["records"]


def load_refs(config, name):
    root = ROOT / config["split_dir"]
    manifest = json.loads(checked(config["split_manifest"]).read_text())
    path = root / f"{name}_references.json"
    if digest(path) != manifest["file_sha256"][path.name]:
        raise ValueError(f"Reference identity changed: {name}")
    return {r["sample_id"]: r["answer"] for r in json.loads(path.read_text())["records"]}


def require_gpu(config):
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU5:
        raise PermissionError("Candidate-head pilot is GPU5 only")
    free = torch.cuda.mem_get_info()[0] / 2**20
    if free < config["minimum_free_mib"]:
        raise RuntimeError(f"GPU5 only {free:.0f} MiB free; no model loaded")
    torch.cuda.set_per_process_memory_fraction(config["memory_fraction"])


def status(out: Path, phase: str, **kwargs):
    write_json(
        out / "state.json",
        {"phase": phase, "test_forwards": 0, "development_forwards": 0, **kwargs},
    )
    print(phase, kwargs, flush=True)


def candidate_inventory(config):
    manifest = json.loads(checked(config["split_manifest"]).read_text())
    p = ROOT / config["split_dir"] / "candidates.json"
    if digest(p) != manifest["file_sha256"][p.name]:
        raise ValueError("Train candidate dictionary changed")
    return json.loads(p.read_text())["candidates"]


def features(config, out):
    import torch

    from scripts.evaluate_w35_label_blind_development import checked as frozen_checked
    from scripts.w35_frozen_runtime import install_registered_bridge

    require_gpu(config)
    if (out / "cache_completion.json").exists():
        raise FileExistsError("Feature extraction already completed")
    base = json.loads(checked(config["frozen_config"]).read_text())
    install_registered_bridge(frozen_checked(base["runtime_snapshot"]))
    from torch.utils.data import DataLoader

    from agrimoe.data import (
        AgriculturalSemantics,
        ConceptVocabulary,
        Stage2Collator,
        Stage2Sample,
        VisionLanguageBatch,
    )
    from agrimoe.evaluation.formal_vlm import build_formal_prompt
    from scripts import evaluate_uft_r2s_w29_development_raw as raw
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts.build_uft_r2s_factor_cache import (
        RGBRecordDataset,
        collate_rgb,
        load_final_visual_tokenizer,
    )

    parts = {
        name: load_public(config, name)
        for name in ("smoke", "fit", "validation", "generation_replay")
    }
    image_ids = [r["image_sha256"] for rows in parts.values() for r in rows]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Frozen fit/validation/smoke image identities overlap")
    runtime = config["visual_runtime"]
    visual_args = SimpleNamespace(
        stage1_checkpoint=checked(runtime["stage1_checkpoint"]),
        dofa_checkpoint=checked(runtime["dofa_checkpoint"]),
        dofa_source_root=Path(runtime["dofa_source_root"]),
        u2_checkpoint=checked(runtime["u2_checkpoint"]),
        r6_run_dir=checked(runtime["r6_run_config"]).parent,
    )
    device = torch.device("cuda:0")
    status(out, "FROZEN_W35_VISUAL_TOKENIZATION", total=len(image_ids))
    visual, adapter, visual_audit = load_final_visual_tokenizer(visual_args, device)
    stages = {}
    tasks = (
        "visual description",
        "plant identification",
        "health assessment",
        "disease identification",
        "visual symptom analysis",
        "diagnostic reasoning",
    )
    with torch.inference_mode():
        for part, rows in parts.items():
            items = []
            loader = DataLoader(
                RGBRecordDataset(rows),
                batch_size=4,
                shuffle=False,
                num_workers=2,
                collate_fn=collate_rgb,
            )
            for indices, batch in loader:
                v = visual(batch.to(device))
                tokens = adapter(v.tokens, v.mask & (v.modality_ids == 0))
                for j, i in enumerate(indices):
                    valid = v.mask[j]
                    row = rows[i]
                    items.append(
                        Stage2Sample(
                            sample_id=row["sample_id"],
                            visual_tokens=tokens[j][valid].float().cpu(),
                            modality_ids=v.modality_ids[j][valid].cpu(),
                            semantics=AgriculturalSemantics(
                                task_id=row["task_id"], task_description=tasks[row["task_id"]]
                            ),
                            pair_id=row["pair_id"],
                            token_type_ids=v.token_type_ids[j][valid].cpu(),
                            token_wavelengths=v.wavelengths[j][valid].cpu(),
                        )
                    )
                if len(items) % 100 == 0 or len(items) == len(rows):
                    status(
                        out,
                        "FROZEN_W35_VISUAL_TOKENIZATION",
                        partition=part,
                        completed=len(items),
                        total=len(rows),
                    )
            stages[part] = items
    del visual, adapter, v, tokens
    gc.collect()
    torch.cuda.empty_cache()
    original = json.loads(frozen_checked(base["original_protocol"]).read_text())
    protocol = raw.w29.read_protocol(
        frozen_checked(original["artifacts"]["parent_training_protocol"])
    )
    lineage = raw.verify_training_lineage(protocol)
    vocab = ConceptVocabulary.load(Path(lineage["training_inputs"]["concept_vocabulary"]["path"]))
    status(out, "LOADING_FROZEN_W35")
    model, audit = w35.build_frozen_w35(
        protocol,
        lineage,
        original["artifacts"]["w35_checkpoint"],
        original["artifacts"]["w35_training_protocol"]["sha256"],
        device,
    )
    model.requires_grad_(False).eval()
    versions = {name: p._version for name, p in model.named_parameters()}
    inventory = candidate_inventory(config)
    candidate_embeds = {
        cat: model.encode_questions(tuple(values)) for cat, values in inventory.items()
    }
    collator = Stage2Collator(vocab)
    baseline = []
    replay = []
    for part, rows in parts.items():
        status(out, "FROZEN_QUERY_FEATURES", partition=part, total=len(rows))
        qs = model.encode_questions(tuple(r["question"] for r in rows))
        stages[part] = [replace(s, text_embedding=qs[i]) for i, s in enumerate(stages[part])]
        visual_features = []
        with torch.inference_mode():
            for start in range(0, len(rows), 16):
                b = collator(stages[part][start : start + 16]).to(device)
                if b.concept_mask.any():
                    raise ValueError("Concept target leaked into feature extraction")
                pred = model.stage2_model(b)["predictions"]
                for i in range(len(b.task_ids)):
                    # Retain raw detail tokens as well as task-conditioned Query tokens.
                    visual_features.append(
                        torch.cat(
                            (
                                b.visual_tokens[i][b.visual_mask[i]],
                                pred["projected_queries"][i][pred["query_mask"][i]],
                            ),
                            dim=0,
                        )
                        .half()
                        .cpu()
                    )
                if len(visual_features) % 256 == 0 or len(visual_features) == len(rows):
                    status(
                        out,
                        "FROZEN_QUERY_FEATURES",
                        partition=part,
                        completed=len(visual_features),
                        total=len(rows),
                    )
        torch.save(
            {
                "records": rows,
                "visual": visual_features,
                "question": qs,
                "candidate_embeddings": candidate_embeds,
            },
            out / f"{part}_features.pt",
        )
        if part in ("validation", "generation_replay"):
            with torch.inference_mode():
                for i, row in enumerate(rows):
                    prompt = build_formal_prompt(row["question"], answer_mode=row["answer_mode"])
                    batch = VisionLanguageBatch(
                        collator([stages[part][i]]),
                        (prompt.user,),
                        ("",),
                        (row["answer_mode"],),
                        ((),),
                        ((),),
                    ).to(device)
                    text = model.generate(batch, max_new_tokens=prompt.max_new_tokens)[0]
                    result = {"sample_id": row["sample_id"], "prediction": text}
                    (baseline if part == "validation" else replay).append(result)
                    if (i + 1) % 25 == 0 or i + 1 == len(rows):
                        status(
                            out,
                            "FROZEN_PARENT_PREDICTIONS",
                            partition=part,
                            completed=i + 1,
                            total=len(rows),
                        )
    # A true two-step head update on smoke Train records, never validation targets.
    from agrimoe.models.heads.question_visual_candidate import QuestionVisualCandidateScorer

    smoke_pack = torch.load(out / "smoke_features.pt", map_location="cpu", weights_only=False)
    refs = load_refs(config, "smoke")

    head = QuestionVisualCandidateScorer(256, 2048).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["learning_rate"])
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer

    covered_smoke = [
        i
        for i, row in enumerate(smoke_pack["records"])
        if normalize_vqa_answer(refs[row["sample_id"]])
        in {normalize_vqa_answer(v) for v in inventory[row["source_category"]]}
    ]
    if not covered_smoke:
        raise RuntimeError("No covered Train smoke targets; cannot test real head gradients")
    norms = []
    for step in range(2):
        args = head_batch(smoke_pack, covered_smoke, inventory, device)
        targets = target_indices([smoke_pack["records"][i] for i in covered_smoke], refs, inventory)
        logits = head(*args)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor(targets, device=device))
        if not torch.isfinite(loss):
            raise RuntimeError("Smoke loss not finite")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        if not torch.isfinite(grad) or float(grad) <= 0:
            raise RuntimeError("Smoke no finite gradient")
        norms.append(float(grad))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    # Generation route is untouched; check one public replay per category after real updates.
    checked_replay = []
    with torch.inference_mode():
        for i in range(0, len(parts["generation_replay"]), 8):
            row = parts["generation_replay"][i]
            prompt = build_formal_prompt(row["question"], answer_mode="generation")
            batch = VisionLanguageBatch(
                collator([stages["generation_replay"][i]]),
                (prompt.user,),
                ("",),
                ("generation",),
                ((),),
                ((),),
            ).to(device)
            text = model.generate(batch, max_new_tokens=prompt.max_new_tokens)[0]
            if text != replay[i]["prediction"]:
                raise RuntimeError("Generation changed after isolated head update")
            checked_replay.append(row["sample_id"])
    if versions != {name: p._version for name, p in model.named_parameters()}:
        raise RuntimeError("Frozen W35 parameters updated during head smoke")
    write_json(
        out / "parent_validation_predictions.json",
        {"status": "SEALED_REFERENCE_FREE", "records": baseline},
    )
    write_json(
        out / "generation_replay.json",
        {
            "status": "FROZEN_GENERATION_UNCHANGED",
            "records": replay,
            "after_two_head_updates_exact_replay_ids": checked_replay,
        },
    )
    write_json(
        out / "smoke_report.json",
        {
            "status": "CANDIDATE_HEAD_SMOKE_PASS",
            "optimizer_steps": 2,
            "gradient_norms": norms,
            "train_smoke_candidate_covered_count": len(covered_smoke),
            "train_smoke_total_count": len(smoke_pack["records"]),
            "frozen_w35_updated_parameters": 0,
            "validation_references_read": False,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        },
    )
    write_json(out / "model_audit.json", {"w35": audit, "visual": visual_audit})
    files = {
        p.name: digest(p)
        for p in out.iterdir()
        if p.name.endswith((".pt", ".json")) and p.name != "state.json"
    }
    write_json(
        out / "cache_completion.json",
        {
            "status": "FROZEN_FEATURES_AND_BASELINE_SEALED",
            "files": files,
            "split_manifest_sha256": config["split_manifest"]["sha256"],
        },
    )
    status(out, "FROZEN_FEATURES_AND_BASELINE_SEALED")


def target_indices(rows, refs, inventory):
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer

    maps = {
        k: {normalize_vqa_answer(v): i for i, v in enumerate(values)}
        for k, values in inventory.items()
    }
    result = []
    for r in rows:
        answer = normalize_vqa_answer(refs[r["sample_id"]])
        if answer not in maps[r["source_category"]]:
            raise ValueError("Train target not in fit-derived candidate inventory")
        result.append(maps[r["source_category"]][answer])
    return result


def head_batch(pack, indices, inventory, device, *, wrong=False):
    import torch

    ids = list(indices)
    if not ids:
        raise ValueError("Empty head batch")
    categories = [pack["records"][i]["source_category"] for i in ids]
    max_n = max(len(pack["visual"][i]) for i in ids)
    max_c = max(len(inventory[c]) for c in categories)
    v = torch.zeros(len(ids), max_n, 256, device=device)
    vm = torch.zeros(len(ids), max_n, dtype=torch.bool, device=device)
    cand = torch.zeros(len(ids), max_c, 2048, device=device)
    cm = torch.zeros(len(ids), max_c, dtype=torch.bool, device=device)
    for j, (i, cat) in enumerate(zip(ids, categories)):
        tokens = pack["visual"][i]
        if wrong:
            group = [n for n, r in enumerate(pack["records"]) if r["source_category"] == cat]
            if len(group) < 2:
                raise ValueError("Wrong-image control has no donor")
            donor = group[(group.index(i) + 1) % len(group)]
            tokens = pack["visual"][donor]
        v[j, : len(tokens)] = tokens.to(device).float()
        vm[j, : len(tokens)] = True
        embeds = pack["candidate_embeddings"][cat]
        cand[j, : len(embeds)] = embeds.to(device)
        cm[j, : len(embeds)] = True
    return v, vm, pack["question"][ids].to(device).float(), cand, cm


def train_heads(config, out):
    import numpy as np
    import torch

    from agrimoe.models.heads.question_visual_candidate import QuestionVisualCandidateScorer

    require_gpu(config)
    completed = json.loads((out / "cache_completion.json").read_text())
    for name, sha in completed["files"].items():
        if digest(out / name) != sha:
            raise ValueError(f"Frozen feature/baseline changed: {name}")
    inventory = candidate_inventory(config)
    pack = torch.load(out / "fit_features.pt", map_location="cpu", weights_only=False)
    val = torch.load(out / "validation_features.pt", map_location="cpu", weights_only=False)
    refs = load_refs(config, "fit")
    targets = torch.tensor(target_indices(pack["records"], refs, inventory), dtype=torch.long)
    rng = random.Random(config["seed"])
    orders = []
    for _ in range(config["epochs"]):
        order = list(range(len(targets)))
        rng.shuffle(order)
        orders.append(order)
    histories = {}
    heads = {}
    for arm, use_visual in (("question_only", False), ("question_visual", True)):
        torch.manual_seed(config["seed"])
        head = QuestionVisualCandidateScorer(256, 2048, use_visual=use_visual).cuda()
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=config["learning_rate"], weight_decay=0.01
        )
        head.train()
        losses = []
        updates = 0
        for epoch, order in enumerate(orders):
            for start in range(0, len(order), config["head_batch_size"]):
                ids = order[start : start + config["head_batch_size"]]
                logits = head(*head_batch(pack, ids, inventory, "cuda:0"))
                loss = torch.nn.functional.cross_entropy(logits, targets[ids].cuda())
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite head loss")
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                if not torch.isfinite(grad):
                    raise RuntimeError("Nonfinite head gradient")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                losses.append(float(loss.detach()))
                updates += 1
                if updates % 25 == 0:
                    status(
                        out,
                        "TRAINING_CANDIDATE_HEAD",
                        arm=arm,
                        epoch=epoch + 1,
                        updates=updates,
                        loss=losses[-1],
                    )
        histories[arm] = {
            "optimizer_steps": updates,
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "loss_mean": sum(losses) / len(losses),
            "trainable_parameters": sum(p.numel() for p in head.parameters()),
        }
        torch.save(
            {
                "state": head.state_dict(),
                "config_sha256": config["config_sha256"],
                "parent_checkpoint_sha256": config["parent_checkpoint_sha256"],
            },
            out / f"{arm}_head.pt",
        )
        head.eval()
        heads[arm] = head
    pred = {}
    with torch.inference_mode():
        for arm in ("question_only", "question_visual", "question_visual_wrong_image"):
            head = heads["question_visual" if arm.endswith("wrong_image") else arm]
            records = []
            for start in range(0, len(val["records"]), config["head_batch_size"]):
                ids = list(
                    range(start, min(start + config["head_batch_size"], len(val["records"])))
                )
                logits = head(
                    *head_batch(val, ids, inventory, "cuda:0", wrong=arm.endswith("wrong_image"))
                )
                for i, index in zip(ids, logits.argmax(dim=1).tolist()):
                    row = val["records"][i]
                    records.append(
                        {
                            "sample_id": row["sample_id"],
                            "prediction": inventory[row["source_category"]][index],
                        }
                    )
            pred[arm] = records
            write_json(
                out / f"{arm}_validation_predictions.json",
                {"status": "SEALED_REFERENCE_FREE", "records": records},
            )
    sealed = [
        "parent_validation_predictions.json",
        *[f"{arm}_validation_predictions.json" for arm in pred],
    ]
    write_json(
        out / "validation_prediction_completion.json",
        {
            "status": "ALL_ARMS_SEALED_BEFORE_REFERENCE_READ",
            "sha256": {name: digest(out / name) for name in sealed},
        },
    )
    # Only now may validation reference answers be used to compute metrics.
    refs = load_refs(config, "validation")
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer, score_prediction_rows

    pred["parent"] = json.loads((out / "parent_validation_predictions.json").read_text())["records"]
    metrics = {}
    correct = {}
    for arm, rows in pred.items():
        if [r["sample_id"] for r in rows] != [r["sample_id"] for r in val["records"]]:
            raise ValueError("Predicted identity drift")
        scored = [
            {
                **r,
                "dataset": "PlantExpertVQA",
                "task_category": v["source_category"],
                "answer_mode": "short",
                "reference": refs[r["sample_id"]],
                "options": [],
                "valid_letters": [],
            }
            for r, v in zip(rows, val["records"])
        ]
        m = score_prediction_rows(scored)
        correct[arm] = np.array([r["task_correct"] for r in m.pop("per_sample")])
        metrics[arm] = m
    delta = correct["question_visual"] - correct["parent"]
    visual = correct["question_visual"] - correct["question_only"]
    rr = np.random.default_rng(config["seed"])
    bootstrap = []
    for _ in range(2000):
        ids = rr.integers(0, len(visual), len(visual))
        bootstrap.append(float(visual[ids].mean()))
    ci = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    wrong_delta = float(
        (correct["question_visual"] - correct["question_visual_wrong_image"]).mean()
    )
    gates = {
        "short_delta_at_least_0_05": float(delta.mean()) >= 0.05,
        "visual_over_question_only_ci_low_positive": ci[0] > 0,
        "wrong_image_accuracy_drop_at_least_0_02": wrong_delta >= 0.02,
        "generation_route_unchanged": json.loads((out / "generation_replay.json").read_text())[
            "status"
        ]
        == "FROZEN_GENERATION_UNCHANGED",
    }
    coverage = sum(
        normalize_vqa_answer(refs[r["sample_id"]])
        in {normalize_vqa_answer(v) for v in inventory[r["source_category"]]}
        for r in val["records"]
    )
    report = {
        "status": "W35_CANDIDATE_HEAD_PILOT_COMPLETE",
        "promote": all(gates.values()),
        "fit_count": len(pack["records"]),
        "validation_count": len(val["records"]),
        "metrics": metrics,
        "training": histories,
        "gates": gates,
        "short_correct_delta_vs_parent": float(delta.mean()),
        "visual_vs_question_only_delta": float(visual.mean()),
        "visual_vs_question_only_bootstrap95": ci,
        "wrong_image_accuracy_drop": wrong_delta,
        "validation_candidate_coverage": coverage / len(val["records"]),
        "validation_uncovered_records_not_filtered": True,
        "test_forwards": 0,
        "development_forwards": 0,
        "scope": (
            "Plant Train internal short pilot; exact content exclusions only; "
            "not independent paper Test"
        ),
        "next_action": "INDEPENDENT_CONFIRMATION_REQUIRED"
        if all(gates.values())
        else "NATIVE_DENSE_FALLBACK_REQUIRED",
        "config_sha256": config["config_sha256"],
    }
    write_json(out / "pilot_report.json", report)
    status(out, report["next_action"], gates=gates)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("features", "train"), required=True)
    args = parser.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("Pilot protocol changed")
    config = json.loads(args.config.read_text())
    config["config_sha256"] = args.sha256
    if (
        config.get("status") != "W35_CANDIDATE_HEAD_PILOT_REGISTERED"
        or config.get("test_allowed") is not False
    ):
        raise PermissionError("Wrong Train-only pilot registration")
    for spec in config["implementation"]:
        checked(spec)
    from scripts.w35_runtime_integrity import verify_runtime_manifest

    verify_runtime_manifest(config["runtime_dependencies"])
    out = ROOT / config["output"]
    if args.mode == "features":
        out.mkdir(parents=True, exist_ok=False)
        features(config, out)
    else:
        train_heads(config, out)


if __name__ == "__main__":
    main()
