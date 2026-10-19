"""Deterministic, Train-only literal-entity selection; no label aliases."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
from numbers import Integral
import re
import unicodedata

import torch

SEED = 20261013
SOURCES = ("cddm", "plantexpertvqa")
ENTITIES = ("apple", "cherry", "corn", "grape", "litchi", "mango", "orange", "peach",
            "pepper", "potato", "pumpkin", "rice", "soybean", "strawberry", "sunflower", "tea", "tomato")
SELECTION = {"entities_per_source": 8, "train_per_entity": 4, "probe_per_entity": 1,
             "train_count": 64, "probe_count": 16, "seed": SEED,
             "sources": list(SOURCES), "literal_entity_allowlist": list(ENTITIES),
             "question_rule": "open_what_or_which_task1",
             "source_answer_forms": {"cddm": "leaf_sentence", "plantexpertvqa": "short"},
             "negative_rule": "next_selected_entity_same_source_form_raw_Train_answer",
             "positive_labels_modified": False,
             "probe_scope": "excluded_from_new_updates_not_independent_or_unseen_to_parent"}
TRAINING = {"updates_per_arm": 64, "micro_batch_size": 2, "gradient_accumulation": 4,
            "effective_batch_size": 8, "unique_train_count": 64, "exposures_per_arm": 512,
            "epochs": 8, "learning_rate": 1e-4, "weight_decay": .01,
            "betas": [.9, .999], "eps": 1e-8, "max_grad_norm": 1., "seed": SEED,
            "stage2_auxiliary_weight": 0., "router_noise": 0., "warmup_updates": 0,
            "training_capacity_factor": 1.25, "eval_capacity_factor": 2.,
            "checkpoint_rule": "final_64_only", "objective": "sample-balanced"}
OBJECTIVE = {"margin": .1, "coefficient": .1, "negative_regularizer_weight": 0.,
             "positive_regularizer_weight": 1., "control_negative_forward_no_grad": True,
             "mean_denominator": "all_microbatch_samples"}
DIAGNOSTIC_GATE = {"train_em_lt": .90, "require_finite_losses": True,
                   "otherwise": "STOP_DIAGNOSTIC_NO_TRAIN"}
BUDGET = {"max_optimizer_updates": 128, "unique_train_per_arm": 64, "probe_count": 16,
          "positive_exposures_per_arm": 512, "negative_answer_forwards_per_arm": 512,
          "max_training_teacher_forced_sample_forwards": 2048,
          "max_train_diagnostic_teacher_forced_sample_forwards": 544,
          "max_train_diagnostic_generations": 240, "dev_context_samples_per_condition": 44,
          "max_dev_fresh_generations": 396, "max_total_fresh_generations": 636,
          "cached_nonplant_predictions_per_composite": 213,
          "automatic_retraining": False}
GATE = {"plant_gain_vs_parent_ge": .05, "plant_gain_vs_ce_ge": .02,
        "both_paired_ci_lower_gt": 0., "source_drop_vs_parent_ge": -.02,
        "plant_em_gain_vs_parent_ge": 0., "correct_minus_zero_f1_ge": .02,
        "correct_minus_wrong_f1_ge": .02, "plantexpert_top1_fraction_drop_ge": .10,
        "plantexpert_em_gain_gt": 0., "bootstrap_repeats": 2000, "bootstrap_seed": SEED}


def sample_id(sample):
    return str(sample.stage2.sample_id)


def digest(*parts):
    return hashlib.sha256("\0".join(map(str, parts)).encode()).hexdigest()


def identity(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def entity_record(sample):
    stage = sample.stage2
    task = getattr(getattr(stage, "semantics", None), "task_id", None)
    if isinstance(task, bool) or not isinstance(task, Integral) or task != 1:
        return None
    source = sample_id(sample).split("::", 1)[0]
    if source not in SOURCES or not isinstance(sample.answer, str) or not isinstance(sample.question, str):
        return None
    question = unicodedata.normalize("NFKC", sample.question).strip().casefold()
    if re.match(r"^(what|which)\b", question) is None:
        return None
    if getattr(sample, "answer_mode", "generation") not in ("generation", "short"):
        return None
    text = unicodedata.normalize("NFKC", sample.answer).strip().casefold()
    if text in ENTITIES:
        entity, form = text, "short"
    else:
        matched = re.fullmatch(r"this is (?:a|an) ([a-z]+) leaf\.", text)
        if matched is None or matched.group(1) not in ENTITIES:
            return None
        entity, form = matched.group(1), "leaf_sentence"
    if form != SELECTION["source_answer_forms"][source] or not stage.pair_id:
        return None
    return {"sample_id": sample_id(sample), "source": source, "entity": entity, "form": form,
            "pair_id": str(stage.pair_id), "question": sample.question, "answer": sample.answer}


def visual_sha(sample):
    tensor = sample.stage2.visual_tokens.detach().cpu().contiguous()
    raw = tensor.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(str((tuple(tensor.shape), str(tensor.dtype))).encode() + raw).hexdigest()


def build_pack(train_samples):
    buckets = defaultdict(list)
    ids = set()
    for sample in train_samples:
        sid = sample_id(sample)
        if sid in ids:
            raise ValueError("duplicate Train sample identity")
        ids.add(sid)
        record = entity_record(sample)
        if record is not None:
            buckets[(record["source"], record["entity"])].append((record, sample))
    chosen = {}
    available = {}
    for source in SOURCES:
        eligible = {}
        for (dataset, entity), candidates in sorted(buckets.items()):
            if dataset != source:
                continue
            groups = set()
            unique = []
            for record, sample in sorted(candidates, key=lambda pair: digest(SEED, pair[0]["sample_id"])):
                if record["pair_id"] not in groups:
                    unique.append((record, sample))
                    groups.add(record["pair_id"])
            if len(unique) >= 5:
                eligible[entity] = unique
        available[source] = {entity: len(values) for entity, values in eligible.items()}
        entities = sorted(eligible, key=lambda entity: digest(SEED, source, entity))[:8]
        if len(entities) != 8:
            raise ValueError(f"{source}: fewer than8 literal entities with5 unique Train visual groups; STOP")
        chosen[source] = {entity: eligible[entity][:5] for entity in entities}
    splits = {"train": [], "probe": []}
    records = {"train": [], "probe": []}
    visual_hashes, visual_groups = set(), set()
    for split, slots in (("train", range(4)), ("probe", range(4, 5))):
        for slot in slots:
            for entity_index in range(8):
                for source in SOURCES:
                    entity = list(chosen[source])[entity_index]
                    record, sample = chosen[source][entity][slot]
                    record = dict(record)
                    record["visual_sha256"] = visual_sha(sample)
                    group = (source, record["pair_id"])
                    if group in visual_groups or record["visual_sha256"] in visual_hashes:
                        raise ValueError("selected Train/probe visual overlap; STOP without fallback")
                    visual_groups.add(group)
                    visual_hashes.add(record["visual_sha256"])
                    splits[split].append(sample)
                    records[split].append(record)
    negative_samples = {}
    for split in ("train", "probe"):
        negatives = []
        for record, sample in zip(records[split], splits[split]):
            entities = list(chosen[record["source"]])
            negative_entity = entities[(entities.index(record["entity"]) + 1) % 8]
            candidates = [(row, donor) for row, donor in zip(records["train"], splits["train"])
                          if row["source"] == record["source"] and row["entity"] == negative_entity]
            donor_record, donor = min(candidates, key=lambda pair: digest(SEED, record["sample_id"], pair[0]["sample_id"]))
            record.update({"negative_donor_id": donor_record["sample_id"], "negative_entity": negative_entity,
                           "negative_answer": donor.answer, "negative_donor_visual_sha256": donor_record["visual_sha256"]})
            negatives.append(replace(sample, answer=donor.answer))
        negative_samples["negative_" + split] = negatives
    stream = [index for epoch in range(8)
              for index in sorted(range(64), key=lambda index: digest(SEED, epoch, records["train"][index]["sample_id"]))]
    metadata = {"schema": "agrimoe.plant_answer_pack.v1", "selection": SELECTION,
                "available_unique_groups": available,
                "selected_entities": {source: list(chosen[source]) for source in SOURCES},
                "train": records["train"], "probe": records["probe"], "stream_indices": stream,
                "train_id_sha256": identity([row["sample_id"] for row in records["train"]]),
                "probe_id_sha256": identity([row["sample_id"] for row in records["probe"]]),
                "exposure_counts": dict(Counter(records["train"][index]["sample_id"] for index in stream)),
                "negative_risk": "Literal crop-name filter, not a taxonomic annotation audit; positives remain original raw Train labels."}
    return {**splits, **negative_samples, "metadata": metadata}
