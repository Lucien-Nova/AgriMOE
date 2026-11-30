"""Versioned Train-only adaptation and locality-preserving matched LoRA schedules."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import torch

from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.evaluation.formal_vlm import build_formal_prompt
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts import prepare_agrimoe_lora_data_scale_v1 as proposal
from scripts import train_agrimoe_uniform_sft_replicates_v1 as replication
from scripts.agrimoe_plant_answer_pack_v1 import entity_record, visual_sha
from scripts.agrimoe_replay_evidence_v2 import durable_json
from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("control", "candidate")
SEED = 20261052
EXPOSURES = 91999
UPDATES = 2875


def base_inputs(c):
    assets = Path(c["asset_root"])
    reference = d.read(d.checked(ROOT, c["reference_registration"]))
    values = replication.inputs(reference, assets, SEED)
    source, record, original, train, dev, refs, _, _ = values
    d.require(
        record["checkpoint"] == c["checkpoint"]
        and record["semantic_targets"] == c["semantic_targets"]
        and source["scorer"] == c["scorer"],
        "Original audited checkpoint/semantic/scorer required",
    )
    return source, record, original, train, dev, refs


def target(sample, tokenizer, semantic):
    record = entity_record(sample)
    index, table_sha = None, None
    if record and record["entity"] in semantic["spec"]["classes"][record["source"]]:
        source = record["source"]
        index = semantic["spec"]["classes"][source].index(record["entity"])
        table_sha = fingerprint({"table": semantic["tables"][source]})
    return {
        "sample_id": sample.stage2.sample_id,
        "answer_token_ids": tokenizer.encode(
            sample.answer, add_special_tokens=False, truncation=True, max_length=256
        )
        + [tokenizer.eos_token_id],
        "visual_sha256": visual_sha(sample),
        "semantic_target": index,
        "table_sha256": table_sha,
    }


def adapt(sample, row, description):
    """Use original unformatted Train question, not the cached formal prompt twice."""
    d.require(
        sample.stage2.sample_id == row["question_id"]
        and sample.question
        == build_formal_prompt(row["question"], answer_mode=row["answer_mode"]).user
        and sample.answer == row["answer"]
        and sample.answer_mode == row["answer_mode"]
        and sample.stage2.semantics.task_id == row["task_id"],
        "Cached original question/answer/task contract differs",
    )
    stage = replace(
        sample.stage2,
        sample_id="plantexpertvqa::" + row["question_id"],
        semantics=replace(sample.stage2.semantics, task_description=description),
    )
    return replace(sample, stage2=stage, question=row["question"], answer=row["answer"])


def matched_plans(records, old_count, seed=SEED):
    rng = random.Random(seed)
    cddm, pools, chunks = [], defaultdict(list), defaultdict(list)
    for i, row in enumerate(records):
        if i < old_count:
            if row["source"] == "cddm":
                cddm.append(i)
            else:
                pools[row["task"]].append(i)
        else:
            chunks[row["chunk"]].append(i)
    d.require(len(cddm) == 11999 and sum(map(len, chunks.values())) == 80000, "Fixed source counts")
    for pool in pools.values():
        rng.shuffle(pool)
    rng.shuffle(cddm)
    chunk_names = sorted(chunks)
    rng.shuffle(chunk_names)
    plant = []
    for name in chunk_names:
        rng.shuffle(chunks[name])
        plant.extend(chunks[name])
    # Keep expanded chunk reads local; spread CDDM through the same task/source positions.
    candidate, cursor = [], 0
    for position, index in enumerate(plant, 1):
        candidate.append(index)
        wanted = position * len(cddm) // len(plant)
        while cursor < wanted:
            candidate.append(cddm[cursor])
            cursor += 1
    control, used = [], Counter()
    for index in candidate:
        row = records[index]
        if row["source"] == "cddm":
            control.append(index)
        else:
            pool = pools[row["task"]]
            d.require(bool(pool), "Missing original Plant task pool")
            control.append(pool[used[row["task"]] % len(pool)])
            used[row["task"]] += 1
    plans = {
        a: [order[i : i + 32] for i in range(0, len(order), 32)]
        for a, order in (("control", control), ("candidate", candidate))
    }
    d.require(len(candidate) == len(set(candidate)) == EXPOSURES, "Unique candidate exposures")
    for arm, batches in plans.items():
        d.require(len(batches) == UPDATES and len(batches[-1]) == 31, "Update/remainder budget")
        for batch, reference in zip(batches, plans["candidate"]):
            d.require(
                [(records[i]["source"], records[i]["task"]) for i in batch]
                == [(records[i]["source"], records[i]["task"]) for i in reference]
                and [i for i in batch if records[i]["source"] == "cddm"]
                == [i for i in reference if records[i]["source"] == "cddm"],
                "Source/task positions or CDDM membership changed",
            )
    return plans


class Samples:
    def __init__(self, records, original, chunk_hashes):
        self.records, self.original = records, original
        self.chunk_hashes = chunk_hashes

    @lru_cache(maxsize=2)
    def chunk(self, path):
        d.require(d.digest(path) == self.chunk_hashes[path], "Actual chunk hash changed")
        return load_private_mmap_cache(path)["samples"]

    def __getitem__(self, index):
        record = self.records[index]
        if "old_index" in record:
            return self.original[record["old_index"]]
        raw = self.chunk(record["chunk_path"])[record["offset"]]
        return adapt(raw, record["row"], record["description"])


def prepare(c, out):
    from transformers import AutoTokenizer

    from scripts.agrimoe_development_repair import sanitize_sample

    d.require(not out.exists(), "No prepared-data overwrite")
    draft = d.read(d.checked(ROOT, c["proposal"]))
    proposal.preflight(draft)
    source, record, original, train, dev, refs = base_inputs(c)
    assets = Path(c["asset_root"])
    pc = d.read(d.checked(assets, original["parent_registration"]))
    config = d.read(d.checked(assets, pc["bindings"]["source_config"]))
    query = d.read(d.checked(assets, config["inputs"]["query_config"]))
    d.require(
        query["use_text"] is False and query["use_task"] is False,
        "Cached text embeddings/task conditions must remain unused",
    )
    tokenizer = AutoTokenizer.from_pretrained(config["qwen"]["path"], local_files_only=True)
    semantic = torch.load(
        d.checked(assets, record["semantic_targets"]), map_location="cpu", weights_only=False
    )
    dev_hashes = {visual_sha(s) for s in dev}
    expected_inputs = [
        {
            "visual_sha256": visual_sha(s),
            "prompt_sha256": d.prompt_hash(sanitize_sample(s).question),
        }
        for s in dev
    ]
    descriptions, records = {}, []
    old_shape = {
        (tuple(s.stage2.visual_tokens.shape), str(s.stage2.visual_tokens.dtype))
        for s in train
        if s.stage2.sample_id.startswith("plantexpertvqa::")
    }
    for i, s in enumerate(train):
        source_name = s.stage2.sample_id.split("::", 1)[0]
        key = source_name, s.stage2.semantics.task_id
        description = s.stage2.semantics.task_description
        d.require(
            descriptions.setdefault(key, description) == description, "Task description drift"
        )
        records.append(
            {
                "old_index": i,
                "source": source_name,
                "task": key[1],
                "expected": target(s, tokenizer, semantic),
            }
        )
    state = d.read(proposal.checked(draft["assets"]["cache_state"]))
    index = d.read(proposal.checked(draft["assets"]["index"]))
    chunk_counts, chunk_hashes = 0, {}
    for shard in index["shards"]:
        rows = [json.loads(line) for line in Path(shard["path"]).read_text().splitlines()]
        for start in range(0, len(rows), state["chunk_size"]):
            name = f"shard_{shard['index']:02d}-{start // state['chunk_size']:05d}"
            spec = state["visual_chunks"][name]
            path = proposal.checked(spec)
            chunk_hashes[str(path)] = spec["sha256"]
            chunk = load_private_mmap_cache(path)
            subset = rows[start : start + state["chunk_size"]]
            d.require(
                chunk["question_ids"] == [r["question_id"] for r in subset],
                "Chunk row identity differs",
            )
            d.require(chunk["manifest_sha256"] == shard["sha256"], "Chunk manifest differs")
            for offset, row in enumerate(subset):
                if row["dataset"] != "PlantExpertVQA":
                    continue
                s = adapt(
                    chunk["samples"][offset], row, descriptions[("plantexpertvqa", row["task_id"])]
                )
                st = s.stage2
                d.require(
                    (tuple(st.visual_tokens.shape), str(st.visual_tokens.dtype)) in old_shape
                    and bool(torch.isfinite(st.visual_tokens).all())
                    and st.text_embedding.shape == (2048,)
                    and bool(torch.isfinite(st.text_embedding).all())
                    and bool((st.modality_ids == 0).all()),
                    "Expanded tensor contract",
                )
                wanted = target(s, tokenizer, semantic)
                d.require(wanted["visual_sha256"] not in dev_hashes, "Actual Dev tensor overlap")
                records.append(
                    {
                        "chunk": name,
                        "chunk_path": str(path),
                        "offset": offset,
                        "source": "plantexpertvqa",
                        "task": row["task_id"],
                        "description": st.semantics.task_description,
                        "row": {
                            k: row[k]
                            for k in ("question_id", "question", "answer", "answer_mode", "task_id")
                        },
                        "expected": wanted,
                    }
                )
            chunk_counts += 1
            if chunk_counts % 50 == 0:
                print(
                    json.dumps(
                        {
                            "cpu_cache_chunks_checked": chunk_counts,
                            "prepared_train_records": len(records),
                        }
                    ),
                    flush=True,
                )
    plans = matched_plans(records, len(train))
    out.mkdir(parents=True)
    for name, value in (
        ("records.json", records),
        ("plans.json", plans),
        ("references.json", refs),
        ("generation_inputs.json", expected_inputs),
        ("chunk_hashes.json", chunk_hashes),
    ):
        durable_json(out / name, value)
    ready = {
        "status": "CPU_DATA_CONTRACT_PASS",
        "model_calls": 0,
        "cuda_initialized": False,
        "records": len(records),
        "old_records": len(train),
        "expanded_plant": 80000,
        "candidate_exposures": EXPOSURES,
        "updates_per_arm": UPDATES,
        "chunks_checked": chunk_counts,
        "actual_visual_dev_overlap": 0,
        "text_conditioning_disabled": True,
        "original_question_restored": True,
        "evidence": {
            n: d.digest(out / n)
            for n in (
                "records.json",
                "plans.json",
                "references.json",
                "generation_inputs.json",
                "chunk_hashes.json",
            )
        },
        "semantic_targets": record["semantic_targets"],
        "limitation": "Exact content/visual checks; near-duplicate boundary not newly verified.",
    }
    durable_json(out / "ready.json", ready)
    print(json.dumps({k: ready[k] for k in ("status", "records", "chunks_checked")}), flush=True)
    return ready


def prepared(c):
    if c["schema"] == "agrimoe.cddm_sampling.v1":
        from scripts import agrimoe_cddm_sampling_v1 as sampling

        return sampling.prepared(c)
    if c["schema"] == "agrimoe.plant_species_loss.v1":
        from scripts import agrimoe_plant_species_loss_v1 as species

        return species.prepared(c)
    if c["schema"] == "agrimoe.plant_name_sampling.v1":
        from scripts import agrimoe_plant_name_sampling_v1 as names

        return names.prepared(c)
    if c["schema"] == "agrimoe.lora_balance_run.v2":
        from scripts import agrimoe_lora_balance_v2 as balance

        return balance.prepared(c)
    if c["schema"] == "agrimoe.lora_balance_run.v1":
        from scripts import agrimoe_lora_balance_v1 as balance

        return balance.prepared(c)
    path = d.checked(ROOT, c["prepared_data"])
    ready, directory = d.read(path), path.parent
    d.require(ready["status"] == "CPU_DATA_CONTRACT_PASS", "Prepared Train contract required")
    for name, digest in ready["evidence"].items():
        d.require(
            Path(name).name == name and d.digest(directory / name) == digest,
            "Prepared evidence changed",
        )
    records, plans = d.read(directory / "records.json"), d.read(directory / "plans.json")
    d.require(plans == matched_plans(records, ready["old_records"]), "Frozen matched schedules")
    return ready, directory, records, plans
