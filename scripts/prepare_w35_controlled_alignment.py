"""Expanded Train-only coverage pack for controlled alignment experiments."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from scripts.audit_w35_training_alignment import load_train
from scripts.evaluate_w35_label_blind_development import checked, sha256, write_json
from scripts.w35_controlled_alignment import select_coverage
from scripts.w35_frozen_runtime import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if sha256(args.config) != args.sha256:
        raise ValueError("Registration hash differs")
    config = json.loads(args.config.read_text())
    if (config["test_allowed"] is not False or config["source_partition"] != "train"
            or config["status"] != "TRAIN_ALIGNMENT_CONTROLLED_REGISTERED"):
        raise PermissionError("Train-only audit required")
    for entry in config["implementation"] + config["tokenizer_artifacts"]:
        checked(entry)
    out = ROOT / config["audit_output"]
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "state.json", {"phase": "TRAIN_ONLY_SOURCE_AUDIT", "config_sha256": args.sha256}
    )
    print("Loading registered Train shards only", flush=True)
    samples, metadata, contracts, fit, monitor, groups, context = load_train(config)
    import torch
    from transformers import AutoTokenizer

    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer
    from scripts.train_uft_r2s_w24_progressive_unfreeze import (
        TASK_OUTPUT_INSTRUCTIONS,
        PromptedDataset,
    )
    from scripts.train_uft_r2s_w29_unified_batch1 import candidate_key, group_identity
    from scripts.w35_training_alignment import (
        MODE_WEIGHTS,
        align_target,
        contracted_sample,
        majority_train_surfaces,
        preserve_prompted_sample,
        supervised_content_length,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(ROOT / config["tokenizer_root"]), local_files_only=True
    )
    answers = defaultdict(list)
    for i in fit:
        answers[candidate_key(metadata[i])].append(samples[i].answer)
    surfaces, surface_audit = {}, {}
    for key, group in groups.items():
        canonical = tuple(v for v, _ in group["candidates"])
        surfaces[key] = majority_train_surfaces(canonical, answers[key])
        surface_audit[key] = [
            {
                "canonical": a,
                "train_fit_surface": b,
                "exact_surface_fit_count": answers[key].count(b),
                "canonical_token_ids": tokenizer.encode(a, add_special_tokens=False),
                "surface_token_ids": tokenizer.encode(b, add_special_tokens=False),
            }
            for a, b in zip(canonical, surfaces[key])
        ]
    counts, modes, tasks = Counter(), Counter(), defaultdict(Counter)
    constructed = []
    for i, (sample, item, contract) in enumerate(zip(samples, metadata, contracts)):
        fixed = contracted_sample(sample, contract)
        historical = PromptedDataset([fixed], [0])[0]
        repaired = preserve_prompted_sample(fixed, TASK_OUTPUT_INSTRUCTIONS[int(item["task_id"])])
        assert repaired.answer_mode == contract.answer_mode and repaired.options == contract.options
        assert repaired.valid_letters == contract.valid_letters
        counts["historical_mode_lost"] += historical.answer_mode != fixed.answer_mode
        counts["historical_prompt_extra_instruction"] += historical.question != fixed.question
        modes[fixed.answer_mode] += 1
        tasks[f"{item['dataset']}::{item['task_category']}::{fixed.answer_mode}"]["samples"] += 1
        key = candidate_key(item)
        values = fixed.valid_letters if fixed.answer_mode == "choice" else surfaces.get(key, ())
        target = align_target(fixed.answer, values) if values else fixed.answer
        counts["aligned_target_changed"] += target != fixed.answer
        ids = tokenizer.encode(target, add_special_tokens=False)
        counts["answer_exceeds_historical_128_tokens"] += len(ids) > 128
        counts["embedded_eos"] += tokenizer.eos_token_id in ids
        constructed.append((fixed, repaired, values, target))

    selection_audits = {}

    def select(indices, per_group, name):
        items = [
            {
                "sample_id": samples[i].stage2.sample_id,
                "group_id": group_identity(samples[i]),
                "bucket": (
                    f"{metadata[i]['dataset']}::{metadata[i]['task_category']}::"
                    f"{metadata[i]['answer_mode']}"
                ),
            }
            for i in indices
        ]
        chosen, details = select_coverage(items, per_group, config["selection_salt"])
        selection_audits[name] = details
        return [indices[i] for i in chosen]

    fit_selected = select(fit, config["fit_samples_per_group"], "fit")
    monitor_selected = select(monitor, config["monitor_samples_per_group"], "monitor")
    probe_selected = select(fit_selected, config["fit_probe_samples_per_group"], "fit_probe")
    length_audit = []
    partitions = [
        ("fit", fit_selected), ("monitor", monitor_selected), ("fit_probe", probe_selected)
    ]
    for partition, indices in partitions:
        for i in indices:
            fixed, repaired, values, target = constructed[i]
            for arm, answer in [("metadata_only", repaired.answer), ("format_aligned", target)]:
                ids = tokenizer.encode(answer, add_special_tokens=False)
                length_audit.append(
                    {
                        "partition": partition,
                        "arm": arm,
                        "sample_id": fixed.stage2.sample_id,
                        "answer_mode": fixed.answer_mode,
                        "original_content_tokens": len(ids),
                        "supervised_content_tokens": min(len(ids), 128),
                        "native_prefix_truncated": len(ids) > 128,
                        "embedded_eos": tokenizer.eos_token_id in ids,
                    }
                )
    write_json(
        out / "target_length_audit.json",
        {
            "full_train_counts": dict(counts),
            "selected_rows": length_audit,
            "policy": config["target_length_policy"],
        },
    )
    vocab = ConceptVocabulary.load(
        Path(context["training_audit"]["training_inputs"]["concept_vocabulary"]["path"])
    )
    collator = VisionLanguageCollator(vocab)
    pack = {"context": context, "config_sha256": args.sha256, "arms": {}}
    for arm in config["arms"]:
        pack["arms"][arm] = {}
        for partition, indices in partitions:
            records = []
            for i in indices:
                fixed, repaired, values, target = constructed[i]
                if arm == "metadata_only":
                    current = repaired
                    key = candidate_key(metadata[i])
                    candidates = (
                        fixed.valid_letters
                        if fixed.answer_mode == "choice"
                        else tuple(v for v, _ in groups[key]["candidates"])
                        if key in groups
                        else ()
                    )
                else:
                    current = replace(fixed, answer=target)
                    candidates = values
                if normalize_vqa_answer(current.answer) not in {
                    normalize_vqa_answer(v) for v in candidates
                }:
                    candidates = ()
                ids = tokenizer.encode(current.answer, add_special_tokens=False)
                supervised_content_length(ids, current.answer_mode, tokenizer.eos_token_id)
                batch = collator([current])
                if (
                    batch.answer_modes != (contracts[i].answer_mode,)
                    or batch.stage2.concept_mask.any()
                ):
                    raise ValueError("Collation lost source mode or retained concept labels")
                records.append(
                    {"sample": current, "metadata": metadata[i], "candidates": candidates}
                )
            pack["arms"][arm][partition] = records
    fit_ids = {group_identity(samples[i]) for i in fit_selected}
    monitor_ids = {group_identity(samples[i]) for i in monitor_selected}
    assert not fit_ids & monitor_ids
    torch.save(pack, out / "small_train_pack.pt")
    report = {
        "status": "TRAIN_ALIGNMENT_CPU_AUDIT_PASS",
        "config_sha256": args.sha256,
        "counts": dict(counts),
        "source_answer_modes": dict(modes),
        "tasks": dict(tasks),
        "train_fit_surface_dictionary": surface_audit,
        "train_split": context["train_split"],
        "expected_full_train_mean_mode_weight": sum(MODE_WEIGHTS[k] * v for k, v in modes.items())
        / len(samples),
        "fit_samples": len(fit_selected),
        "fit_probe_samples": len(probe_selected),
        "selection_audits": selection_audits,
        "fit_answer_support": {
            key: dict(Counter(
                constructed[i][0].answer for i in fit_selected
                if f"{metadata[i]['dataset']}::{metadata[i]['task_category']}::"
                f"{metadata[i]['answer_mode']}" == key
            )) for key in selection_audits["fit"]
        },
        "monitor_samples": len(monitor_selected),
        "fit_sample_ids": [samples[i].stage2.sample_id for i in fit_selected],
        "monitor_sample_ids": [samples[i].stage2.sample_id for i in monitor_selected],
        "selected_native_prefix_truncations": [
            r for r in length_audit if r["native_prefix_truncated"]
        ],
        "target_length_policy": config["target_length_policy"],
        "small_pack_sha256": sha256(out / "small_train_pack.pt"),
        "parameter_updates": 0,
        "model_forwards": 0,
        "test_forwards": 0,
        "development_shards_loaded": 0,
        "limitation": (
            "Monitor is a grouped subset of historical Train, not certified unseen "
            "by all parent checkpoints. No independent generalization claim."
        ),
    }
    write_json(out / "audit.json", report)
    write_json(
        out / "state.json",
        {
            "phase": "CPU_PREFLIGHT_PASS",
            "config_sha256": args.sha256,
            "audit_sha256": sha256(out / "audit.json"),
        },
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                not in {
                    "tasks",
                    "train_fit_surface_dictionary",
                    "fit_sample_ids",
                    "monitor_sample_ids",
                }
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
