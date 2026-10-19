#!/usr/bin/env python3
"""One-step label-free task/question query fork smoke on Train-only images, GPU5."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

from agrimoe.data.stage4_cache import sha256_file
from scripts.audit_track_b_train_only_factors import (
    GPU5_UUID,
    ROOT,
    build_visual_samples,
    checked,
    public_job,
    write_json,
)

STATUS = "TRACK_B_LABEL_FREE_TASK_TEXT_SMOKE_REGISTERED"


def select_smoke(records: list[dict], forbidden: set[str]) -> list[dict]:
    """Deterministic public-only choice: two images per registered answer mode."""
    by_mode: dict[str, list[dict]] = {"generation": [], "short": []}
    for row in records:
        if row["image_sha256"] in forbidden or row.get("split") != "train":
            continue
        if row["answer_mode"] in by_mode:
            by_mode[row["answer_mode"]].append(row)
    chosen = []
    for mode, items in sorted(by_mode.items()):
        items.sort(
            key=lambda row: (
                hashlib.sha256(
                    (
                        "track-b-label-free-query-smoke-v1|" + mode + "|" + row["image_sha256"]
                    ).encode()
                ).hexdigest(),
                row["sample_id"],
            )
        )
        if len(items) < 2:
            raise ValueError("Not enough unseen Train-only images in each answer mode")
        chosen.extend(items[:2])
    if len({x["image_sha256"] for x in chosen}) != 4:
        raise ValueError("Smoke image content is not unique")
    return chosen


def prepare(protocol: dict, output: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import torch

    if output.exists():
        raise FileExistsError(output)
    parent = json.loads(checked(protocol["parent_protocol"]).read_text())
    identity = json.loads(checked(protocol["parent_identity"]).read_text())
    parent_out = ROOT / parent["output"]
    if identity.get("selected_old_train_image_overlap") != 0 or identity.get(
        "public_sha256"
    ) != sha256_file(parent_out / "cohort_public.json"):
        raise PermissionError("Old Train-only exclusion identity changed")
    prior = {r["image_sha256"] for r in public_job(parent_out, 72)}
    original = json.loads(checked(parent["old_train_manifest"]).read_text())
    paths = sorted({Path(r["image_reference"]) for r in original["records"]})
    with ThreadPoolExecutor(max_workers=12) as pool:
        forbidden = prior | set(pool.map(sha256_file, paths))
    payload = torch.load(checked(parent["source_manifest"]), map_location="cpu", weights_only=False)
    if payload.get("status") != "QWEN25_VL7B_RGB_PLANTEXPERT80K_TRAIN_MANIFEST_FROZEN":
        raise PermissionError("Smoke source is not frozen Train-only")
    selected = select_smoke(payload["records"], forbidden)
    output.mkdir(parents=True, exist_ok=False)
    public = []
    private = []
    for r in selected:
        sem = r["semantics"]
        public.append(
            {
                "sample_id": r["sample_id"],
                "image_sha256": r["image_sha256"],
                "image_path": r["image_path"],
                "pair_id": r["pair_id"],
                "question": r["question"],
                "answer_mode": r["answer_mode"],
                "task_id": int(r["task_id"]),
                "source_category": r["source_category"],
                "oracle_crop": list(sem.crop or ()),
                "oracle_disease": list(sem.disease or ()),
            }
        )
        private.append({"sample_id": r["sample_id"], "answer": r["answer"]})
    write_json(output / "public.json", {"status": "TRAIN_PUBLIC", "records": public})
    write_json(
        output / "private_train_answers.json", {"status": "TRAIN_PRIVATE", "records": private}
    )
    write_json(
        output / "identity.json",
        {
            "status": "FROZEN_TRAIN_SMOKE_4",
            "count": 4,
            "old_train_image_exclusions": len(forbidden) - len(prior),
            "diagnostic_image_exclusions": len(prior),
            "selected_overlap": sum(x["image_sha256"] in forbidden for x in selected),
            "mode_counts": dict(Counter(r["answer_mode"] for r in selected)),
            "public_sha256": sha256_file(output / "public.json"),
            "private_sha256": sha256_file(output / "private_train_answers.json"),
            "test_forwards": 0,
            "parameter_updates": 0,
        },
    )
    print("SMOKE_PREPARED 4 unseen-to-TrackB Train images", flush=True)


def fork_query(model):
    """Zero gated fused-text base queries, preserving the parent's 24+8 slot layout."""
    import torch

    from agrimoe.models.query_former.dynamic import DynamicQueryConfig, DynamicQueryGenerator

    query = model.stage2_model.query_model
    old = query.dynamic_generator
    if (
        old.config.base_queries != 24
        or old.config.concept_queries != 8
        or old.config.use_text
        or old.config.use_task
        or not old.config.use_concept
    ):
        raise ValueError("Parent Track B query layout changed")
    config = DynamicQueryConfig(
        base_queries=24,
        concept_queries=8,
        text_queries=0,
        use_task=False,
        use_concept=True,
        use_text=True,
        fuse_text_into_base=True,
    )
    new = DynamicQueryGenerator(query.query_former.hidden_dim, config)
    unexpected = new.load_state_dict(old.state_dict(), strict=False)
    if unexpected.missing_keys or unexpected.unexpected_keys != ["condition_offsets.text"]:
        raise ValueError("Query fork inherited an unexpected tensor set")
    with torch.no_grad():
        new.condition_scales["text"].zero_()
    new.to(next(old.parameters()).device)
    query.dynamic_generator = new
    query.query_config = config
    return new


def smoke(protocol: dict, output: Path) -> None:
    import os

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU5_UUID:
        raise PermissionError("Task/question fork smoke is GPU5 only")
    from argparse import Namespace

    import torch

    from agrimoe.data import ConceptVocabulary, VisionLanguageBatch, VisionLanguageCollator
    from agrimoe.evaluation.formal_vlm import build_formal_prompt
    from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss
    from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
    from scripts.evaluate_agrimoe_track_b_calibration import _load_frozen_model

    identity = json.loads((output / "identity.json").read_text())
    pub = output / "public.json"
    priv = output / "private_train_answers.json"
    if (
        identity["status"] != "FROZEN_TRAIN_SMOKE_4"
        or identity["selected_overlap"] != 0
        or identity["public_sha256"] != sha256_file(pub)
        or identity["private_sha256"] != sha256_file(priv)
    ):
        raise ValueError("Frozen smoke provenance differs")
    if (output / "smoke_report.json").exists():
        raise FileExistsError("Smoke already completed")
    free_mib = torch.cuda.mem_get_info(device="cuda:0")[0] / (2**20)
    if free_mib < 38000:
        raise RuntimeError(f"GPU5 has only {free_mib:.0f} MiB free; smoke needs >=38000 MiB")
    public = json.loads(pub.read_text())["records"]
    # Train answers are accessed only after the public, zero-leak image identity barrier.
    private = {r["sample_id"]: r["answer"] for r in json.loads(priv.read_text())["records"]}
    source = json.loads(checked(protocol["parent_protocol"]).read_text())
    sample = build_visual_samples(source, public)
    candidates = []
    for row, s in zip(public, sample):
        text = build_formal_prompt(s.question, answer_mode=s.answer_mode).user
        blind = sanitize_sample(replace(s, answer=private[row["sample_id"]]), format_question=False)
        candidates.append(replace(blind, question=text))
    seed = int(protocol["seed"])
    torch.manual_seed(seed)
    random.seed(seed)
    vocab = ConceptVocabulary.load(checked(source["concept_vocabulary"]))
    frozen_args = Namespace(
        qwen_model=Path(source["qwen_model"]),
        concept_vocabulary=checked(source["concept_vocabulary"]),
        query_config=checked(source["query_config"]),
        moe_config=checked(source["moe_config"]),
        checkpoint=checked(source["checkpoints"][str(seed)]),
    )
    model = _load_frozen_model(frozen_args, vocab).eval()
    install_generation_repair(model)
    # Task and question text are public, answer-independent inputs. Embed with frozen Qwen.
    embeddings = model.encode_questions(
        tuple(
            "Task: " + s.stage2.semantics.task_description + "\nQuestion: " + s.question
            for s in candidates
        )
    )
    candidates = [
        replace(s, stage2=replace(s.stage2, text_embedding=embeddings[i]))
        for i, s in enumerate(candidates)
    ]
    collator = VisionLanguageCollator(vocab)
    batch = collator(candidates).to("cuda:0")
    if batch.stage2.concept_mask.any() or not batch.stage2.text_mask.all():
        raise ValueError("Labels entered the query path or text embeddings are absent")
    model.moe_controller.set_training_progress(1.0)
    model.requires_grad_(False)
    with torch.no_grad():
        old_stage = model.stage2_model.query_model(
            batch.stage2.visual_tokens,
            batch.stage2.visual_mask,
            batch.stage2.task_ids,
            batch.stage2.task_mask,
            batch.stage2.concept_targets,
            batch.stage2.concept_mask,
            modality_ids=batch.stage2.modality_ids,
            token_type_ids=batch.stage2.token_type_ids,
            text_embeddings=batch.stage2.text_embeddings,
            text_mask=batch.stage2.text_mask,
        )
    new = fork_query(model)
    with torch.no_grad():
        new_stage = model.stage2_model.query_model(
            batch.stage2.visual_tokens,
            batch.stage2.visual_mask,
            batch.stage2.task_ids,
            batch.stage2.task_mask,
            batch.stage2.concept_targets,
            batch.stage2.concept_mask,
            modality_ids=batch.stage2.modality_ids,
            token_type_ids=batch.stage2.token_type_ids,
            text_embeddings=batch.stage2.text_embeddings,
            text_mask=batch.stage2.text_mask,
        )
    valid = old_stage["query_mask"]
    if (
        valid.shape != (len(candidates), 32)
        or not valid[:, :24].all()
        or valid[:, 24:].any()
        or not torch.equal(old_stage["query_mask"], new_stage["query_mask"])
    ):
        raise RuntimeError("No-concept Query masks differ from the frozen parent")
    delta = (old_stage["projected_queries"] - new_stage["projected_queries"]).abs().max().item()
    if delta != 0.0:
        raise RuntimeError(f"Zero-gated query fork does not replay parent: {delta}")
    trainable = new.condition_scales["text"]
    model.train()
    model.moe_controller.set_training_progress(1.0)
    model.requires_grad_(False)
    trainable.requires_grad_(True)
    originals = {name: p._version for name, p in model.named_parameters()}
    optimizer = torch.optim.AdamW([trainable], lr=float(protocol["gate_lr"]), weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(batch)
        loss, _ = objective_aligned_loss(
            result, objective="sample-balanced", auxiliary_weight=float(model.auxiliary_weight)
        )
    if not torch.isfinite(loss):
        raise RuntimeError("Train-only smoke loss nonfinite")
    loss.backward()
    grad = trainable.grad
    grad_norm = float(grad.detach().abs().sum()) if grad is not None else 0.0
    if not (grad_norm > 0.0 and torch.isfinite(grad).all()):
        raise RuntimeError("Task/question fused-text gate has no finite gradient")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if float(trainable.detach()) == 0.0:
        raise RuntimeError("Zero-initialized text gate was not updated")
    new_versions = {name: p._version for name, p in model.named_parameters()}
    changed = [name for name in originals if originals[name] != new_versions[name]]
    if changed != [
        name for name in originals if name.endswith("dynamic_generator.condition_scales.text")
    ]:
        raise RuntimeError(f"Smoke changed non-gate parameters: {changed[:5]}")
    model.eval()
    with torch.inference_mode():
        input_batch = VisionLanguageBatch(
            batch.stage2,
            batch.questions,
            tuple("" for _ in batch.answers),
            batch.answer_modes,
            batch.options,
            batch.valid_letters,
        )
        predictions = model.generate(input_batch, max_new_tokens=32)
    if len(predictions) != 4 or any(not str(x).strip() for x in predictions):
        raise RuntimeError("Task-conditioned query smoke produced empty answers")
    report = {
        "status": "LABEL_FREE_TASK_TEXT_GPU5_SMOKE_PASS",
        "sample_count": 4,
        "seed": seed,
        "matched_query_mask": True,
        "parent_query_max_abs_diff": delta,
        "train_only_gradient_gate_l1": grad_norm,
        "new_gate": float(trainable.detach()),
        "updated_parameter_names": changed,
        "loss": float(loss.detach()),
        "generation_nonempty": 4,
        "optimizer_steps": 1,
        "development_forwards": 0,
        "test_forwards": 0,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "source_protocol_sha256": protocol["parent_protocol"]["sha256"],
    }
    write_json(output / "smoke_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "gpu"), required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if sha256_file(args.protocol) != args.sha256:
        raise ValueError("Task-query smoke registration changed")
    protocol = json.loads(args.protocol.read_text())
    if (
        protocol.get("status") != STATUS
        or protocol.get("test_allowed") is not False
        or protocol.get("holdout_allowed") is not False
        or protocol.get("seed") != 20260911
        or protocol.get("sample_count") != 4
        or protocol.get("gpu_uuid") != GPU5_UUID
        or protocol.get("gate_lr") != 1e-4
    ):
        raise PermissionError("Task-query smoke must remain Train-only and GPU5-registered")
    for entry in protocol["implementation"]:
        checked(entry)
    output = ROOT / protocol["output"]
    if ROOT not in output.resolve().parents:
        raise ValueError("Task-query smoke output outside project")
    if args.mode == "prepare":
        prepare(protocol, output)
    else:
        smoke(protocol, output)


if __name__ == "__main__":
    main()
