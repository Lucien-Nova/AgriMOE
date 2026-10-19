"""Train-only alignment audit and deterministic small fit/monitor pack."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from scripts.evaluate_w35_label_blind_development import checked, sha256, write_json
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge


def load_train(config):
    frozen = json.loads(checked(config["frozen_config"]).read_text())
    snapshot = checked(frozen["runtime_snapshot"])
    install_registered_bridge(snapshot)
    import torch

    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import evaluate_uft_r2s_w29_development_raw as raw
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts import train_uft_r2s_w24_structured_calibration_v5 as structured

    for entry in frozen["implementation"]:
        checked(entry)
    original = json.loads(checked(frozen["original_protocol"]).read_text())
    raw.validate_boundary(original)
    artifacts = {k: checked(v) for k, v in original["artifacts"].items()}
    for path, digest in original["implementation_sha256"].items():
        checked({"path": path, "sha256": digest})
    training = json.loads(artifacts["w35_training_result"].read_text())
    w35._validate_w35_training_result(
        training,
        original["artifacts"]["w35_checkpoint"],
        original["artifacts"]["w35_training_protocol"]["sha256"],
    )
    for entry in training["artifact_audit"]["implementation"].values():
        if Path(entry["path"]).name == "qwen_bridge.py":
            if entry["sha256"] != sha256(snapshot):
                raise ValueError("Wrong historical bridge")
        else:
            checked(entry)
    protocol = raw.w29.read_protocol(artifacts["parent_training_protocol"])
    raw.w29.validate_protocol_shape(protocol)
    audit = raw.verify_training_lineage(protocol)
    parent = json.loads(Path(audit["parents"]["w24_protocol"]["path"]).read_text())
    inputs = parent["training_inputs"]

    def parent_input(name):
        entry = inputs[name]
        path = raw.w29.w24.resolve_workspace_path(entry["path"])
        return checked({**entry, "path": str(path)})

    cache = json.loads(parent_input("stage4_cache_audit").read_text())
    spectral_path = parent_input("spectral_index")
    spectral_audit = common.verify_spectral_sources(spectral_path)
    spectral = json.loads(spectral_path.read_text())
    if not cache["passed"] or set(cache["visual"]["partition_counts"]) != {"train", "development"}:
        raise ValueError("Unexpected cache boundary")
    visual_root = raw.w29.w24._resolve_code_relative(cache["build_state"]).parent / "visual"
    samples, metadata = [], []
    loaded = []
    for name, digest in sorted(cache["visual"]["shard_hashes"].items()):
        partition = name.rsplit("-", 1)[0]
        if partition not in {"train", "development"}:
            raise PermissionError("Forbidden shard")
        if partition != "train":
            continue
        path = checked({"path": str(visual_root / f"{name}.pt"), "sha256": digest})
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["partition"] != "train" or not (
            len(payload["samples"]) == len(payload["datasets"]) == len(payload["task_ids"])
        ):
            raise ValueError("Train shard alignment differs")
        for sample, dataset, task in zip(
            payload["samples"], payload["datasets"], payload["task_ids"]
        ):
            samples.append(sample)
            metadata.append(raw.w29.w24.sample_metadata(sample, dataset, int(task)))
        loaded.append({"path": str(path), "sha256": digest})
    if len(samples) != cache["visual"]["partition_counts"]["train"]:
        raise ValueError("Train visual count differs")
    markers = {
        "BigEarthNet-S2": "bigearthnet_vlm_cache.pt",
        "SICKLE": "train_calibration_test_cache.pt",
        "WHU-Hi-HongHu": "honghu_development_cache.pt",
    }
    for dataset, refs in spectral["partitions"]["train"].items():
        paths = [Path(p) for p in spectral_audit["sources"] if Path(p).name == markers[dataset]]
        if len(paths) != 1:
            raise ValueError("Ambiguous spectral source")
        source = torch.load(paths[0], map_location="cpu", weights_only=False)
        for ref in refs:
            sample = source[ref["source_key"]][ref["source_index"]]
            if sample.stage2.sample_id != ref["sample_id"]:
                raise ValueError("Train spectral alignment differs")
            samples.append(sample)
            metadata.append(raw.w29.w24.sample_metadata(sample, dataset, int(ref["task_id"])))
    if len(samples) != 48528:
        raise ValueError("Registered full Train cohort changed")
    contracts = structured.resolve_partition_contracts(
        samples,
        metadata,
        Path(audit["training_inputs"]["resolved_records_index"]["path"]),
        "train",
        require_complete=True,
    )
    metadata = [
        {**m, "answer_mode": c.answer_mode, "task_category": c.task_category}
        for m, c in zip(metadata, contracts)
    ]
    fit, monitor, split = raw.w29.split_train_indices(
        samples,
        protocol["train_monitor_split"]["monitor_fraction"],
        protocol["train_monitor_split"]["salt"],
    )
    dictionary = json.loads(
        Path(audit["parents"]["train_only_candidate_audit"]["path"]).read_text()
    )
    groups = raw.w29.load_candidate_groups(dictionary)
    return (
        samples,
        metadata,
        contracts,
        fit,
        monitor,
        groups,
        {
            "original": original,
            "training_protocol": protocol,
            "training_audit": audit,
            "runtime_snapshot": frozen["runtime_snapshot"],
            "train_split": split,
            "loaded_train_shards": loaded,
            "development_shards_loaded": 0,
            "spectral_sources": spectral_audit,
            "test_forwards": 0,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if sha256(args.config) != args.sha256:
        raise ValueError("Registration hash differs")
    config = json.loads(args.config.read_text())
    if config["test_allowed"] is not False or config["source_partition"] != "train":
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

    def select(indices, per_group):
        buckets = defaultdict(list)
        for i in indices:
            m = metadata[i]
            buckets[f"{m['dataset']}::{m['task_category']}::{m['answer_mode']}"].append(i)
        selected = []
        for key, values in sorted(buckets.items()):
            ranked = sorted(
                values,
                key=lambda i: hashlib.sha256(
                    (config["selection_salt"] + samples[i].stage2.sample_id).encode()
                ).hexdigest(),
            )
            chosen, seen = [], set()
            for i in ranked:
                group = group_identity(samples[i])
                if group in seen:
                    continue
                chosen.append(i)
                seen.add(group)
                if len(chosen) == per_group:
                    break
            if len(chosen) != per_group:
                raise ValueError(f"Insufficient distinct groups: {key}")
            selected.extend(chosen)
        return selected

    fit_selected = select(fit, config["fit_samples_per_group"])
    monitor_selected = select(monitor, config["monitor_samples_per_group"])
    length_audit = []
    for partition, indices in [("fit", fit_selected), ("monitor", monitor_selected)]:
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
        for partition, indices in [("fit", fit_selected), ("monitor", monitor_selected)]:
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
