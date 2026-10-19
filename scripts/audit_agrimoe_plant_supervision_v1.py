"""Read-only CPU supervision evidence on Train and already consumed Development.

No label repair, scorer aliases, model construction, forwarding, or parameter selection.
The registration is supplied by the operator; this module never creates one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from numbers import Integral

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "agrimoe.plant_supervision.v1"
SCOPE = {"train_read": True, "consumed_development_read": True,
         "formal_test_used": False, "native_references_read": False,
         "model_forwards": 0, "training": False, "gpu_used": False, "promote": False}
ARMS = ("parent", "joint", "plant_weight2")
SPECIES = ("grape", "tomato", "potato", "apple", "corn", "maize", "pepper",
           "peach", "cherry", "strawberry", "orange", "soybean", "rice", "wheat")
PREFIXES = ("this is a ", "this is an ", "this is ", "it is a ", "it is an ", "it is ")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def checked(spec):
    require(isinstance(spec, dict) and set(spec) == {"path", "sha256"}, "path/hash spec required")
    require(isinstance(spec["sha256"], str) and re.fullmatch(r"[a-f0-9]{64}", spec["sha256"]),
            "invalid SHA256")
    path = Path(spec["path"])
    path = path if path.is_absolute() else ROOT / path
    require(digest(path) == spec["sha256"], "hash mismatch: " + str(path))
    return path.resolve()


def read(path):
    return json.loads(Path(path).read_text())


def normalized(text):
    # Identical token canonicalization to the existing scorer, not a species alias map.
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def stripped(text):
    value = normalized(text)
    for prefix in PREFIXES:
        if value.startswith(prefix):
            return value[len(prefix):]
    return value


def scores(prediction, reference):
    p, r = Counter(normalized(prediction).split()), Counter(normalized(reference).split())
    if not p or not r:
        f1 = float(p == r)
    else:
        f1 = 2 * sum((p & r).values()) / (sum(p.values()) + sum(r.values()))
    return {"normalized_f1": f1, "normalized_em": float(normalized(prediction) == normalized(reference))}


def identity(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def sid(sample):
    return str(sample.stage2.sample_id)


def task(sample):
    value = sample.stage2.semantics.task_id
    if hasattr(value, "item"):
        require(getattr(value, "ndim", None) == 0, "scalar task_id required")
        value = value.item()
    require(isinstance(value, Integral) and not isinstance(value, bool) and 0 <= value <= 5,
            "task_id must be an integer in [0, 5]")
    return int(value)


def dataset(sample):
    return sid(sample).split("::", 1)[0]


def validate_cache(cache):
    require(set(cache) == {"format_version", "provenance", "train", "calibration"},
            "unknown/forbidden cache split")
    require(len(cache["train"]) == 23999 and len(cache["calibration"]) == 2283,
            "23999 Train / 2283 calibration required")
    require(cache["provenance"].get("selection", {}).get("sealed_test_used") is False,
            "no-Test provenance required")
    ids = [[sid(s) for s in cache[k]] for k in ("train", "calibration")]
    require(all(len(v) == len(set(v)) for v in ids), "duplicate cache identity")
    require(not set(ids[0]) & set(ids[1]), "Train/Dev identity overlap")


def validate_ids(train, dev, prepared, seal, result):
    ti, di = [sid(s) for s in train], [sid(s) for s in dev]
    require(len(ti) == len(set(ti)) == 512 and len(di) == len(set(di)) == 256,
            "fixed512/consumed256 identity required")
    require(prepared["train_ids"] == ti and prepared["calibration_ids"] == di,
            "latest prepare ordered IDs differ")
    require(prepared["train_id_sha256"] == result["train_id_sha256"] == identity(ti),
            "Train identity hash differs")
    require(prepared["calibration_id_sha256"] == result["calibration_id_sha256"] ==
            seal["cohort_id_sha256"] == identity(di), "Dev identity hash differs")


def frequency(values):
    counts = Counter(values)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return {"count": sum(counts.values()), "unique": len(counts),
            "frequencies": [{"answer": value, "count": count} for value, count in ordered],
            "top1_answer": ordered[0][0] if ordered else None,
            "top1_concentration": ordered[0][1] / sum(counts.values()) if ordered else 0.0}


def distributions(samples):
    groups = defaultdict(list)
    for sample in samples:
        if task(sample) == 1:
            groups[dataset(sample)].append(sample.answer)
    return {name: {"raw_answer": frequency(values),
                   "normalized_answer": frequency(normalized(v) for v in values),
                   "prefix_stripped_descriptive_only": frequency(stripped(v) for v in values)}
            for name, values in sorted(groups.items())}


def seen_counts(samples):
    counts = Counter()
    for sample in samples:
        if task(sample) == 1:
            counts[(dataset(sample), normalized(sample.answer))] += 1
    return counts


def coverage_index(samples):
    qa, question, visual = Counter(), Counter(), defaultdict(set)
    for sample in samples:
        if task(sample) != 1:
            continue
        contract = (dataset(sample), sample.question, sample.answer_mode, tuple(sample.options))
        question[contract] += 1
        qa[(contract, sample.answer)] += 1
        visual[(dataset(sample), str(sample.stage2.pair_id or sid(sample)), contract)].add(normalized(sample.answer))
    return qa, question, visual


def coverage(sample, index):
    qa, question, visual = index
    contract = (dataset(sample), sample.question, sample.answer_mode, tuple(sample.options))
    answers = visual[(dataset(sample), str(sample.stage2.pair_id or sid(sample)), contract)]
    return {"exact_raw_qa_train_frequency": qa[(contract, sample.answer)],
            "same_question_contract_train_frequency": question[contract],
            "same_visual_same_contract_distinct_normalized_answers": len(answers),
            "same_visual_same_contract_has_different_normalized_answer": bool(answers - {normalized(sample.answer)})}


def string_features(text):
    tokens = normalized(text).split()
    species = {s: tokens.count(s) for s in SPECIES if s in tokens}
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    return {"characters": len(text), "word_tokens": len(tokens), "sentence_count": len(sentences),
            "species_token_counts": species, "multiple_species_tokens": len(species) > 1,
            "description_cue": bool(set(tokens) & {"leaf", "leaves", "image", "shows", "plant", "spots"}),
            "nonempty": bool(tokens)}


def collisions(samples):
    """Different QA contracts on one image are not contradictory annotations."""
    groups = defaultdict(list)
    for sample in samples:
        contract = (dataset(sample), task(sample), sample.question, sample.answer_mode, tuple(sample.options))
        groups[("question", contract)].append(sample)
        groups[("visual", (dataset(sample), task(sample), str(sample.stage2.pair_id or sid(sample))))].append(sample)
    result = defaultdict(Counter)
    for (kind, key), rows in groups.items():
        name = f"{key[0]}::task{key[1]}"
        counts = result[name]
        if len(rows) < 2:
            continue
        counts[kind + "_repeated_groups"] += 1
        counts[kind + "_same_qa_duplicate_groups"] += int(len({(s.question, s.answer) for s in rows}) < len(rows))
        different = len({normalized(s.answer) for s in rows}) > 1
        counts[kind + "_multiple_normalized_answers"] += int(different)
        contracts = defaultdict(set)
        for s in rows:
            contracts[(s.question, s.answer_mode, tuple(s.options))].add(normalized(s.answer))
        counts[kind + "_same_contract_answer_disagreement_groups"] += int(any(len(v) > 1 for v in contracts.values()))
        counts[kind + "_different_contract_multi_answer_groups"] += int(different and len(contracts) > 1)
    return {k: dict(v) for k, v in sorted(result.items())}


def max_run(values):
    best = current = 0
    for value in values:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def chronology(train, updates):
    ids = [sid(s) for s in train]
    require(len(updates) == 64, "64 sealed updates required")
    stream = []
    batches = []
    for i, update in enumerate(updates):
        expected = train[i * 8:(i + 1) * 8]
        require(update["update"] == i + 1 and update["sample_ids"] == [sid(s) for s in expected],
                "sealed update chronology differs")
        require(update["task_ids"] == [task(s) for s in expected], "update task IDs differ")
        require(len(update["micro_trace"]) == 4, "four micro batches required")
        for j, micro in enumerate(update["micro_trace"]):
            selected = expected[j * 2:(j + 1) * 2]
            require(micro["micro"] == j and micro["sample_ids"] == [sid(s) for s in selected]
                    and micro["task_ids"] == [task(s) for s in selected], "micro chronology differs")
            batches.append({"update": i + 1, "micro": j,
                            "task1_sample_ids": [sid(s) for s in selected if task(s) == 1],
                            "task1_grape_token_exposures": sum(task(s) == 1 and "grape" in normalized(s.answer).split() for s in selected)})
        stream.extend(expected)
    require([sid(s) for s in stream] == ids, "exposure order differs")
    t1 = [s for s in stream if task(s) == 1]
    windows = {"all512": stream, "last64_exposures": stream[-64:], "last128_exposures": stream[-128:],
               "last64_task1_exposures": t1[-64:], "last128_task1_exposures": t1[-128:]}
    by_dataset = {}
    for name in sorted({dataset(s) for s in t1}):
        def grape(s):
            return task(s) == 1 and dataset(s) == name and "grape" in normalized(s.answer).split()
        subset = [s for s in t1 if dataset(s) == name]
        by_dataset[name] = {
            "grape_token_exposures": sum(grape(s) for s in stream),
            "max_consecutive_grape_full_stream": max_run([grape(s) for s in stream]),
            "max_consecutive_grape_global_task1_stream": max_run([grape(s) for s in t1]),
            "max_consecutive_grape_dataset_task1_stream": max_run([grape(s) for s in subset]),
            "strict_grape_only_answer_count": sum(normalized(s.answer) == "grape" for s in subset),
            "prefix_stripped_grape_only_descriptive_count": sum(stripped(s.answer) == "grape" for s in subset)}
    return {"windows": {k: {"exposures": len(v), "public_task_counts_by_dataset": {name: dict(Counter(str(task(s)) for s in v if dataset(s) == name)) for name in sorted({dataset(s) for s in v})}, "task1_distributions": distributions(v)} for k, v in windows.items()},
            "grape_runs_by_dataset": by_dataset, "micro_batches": batches,
            "interpretation": "Grape is a literal token cue, not a corrected class. Filtered runs skip other exposures. Association is not causal evidence."}


def raw_record(sample):
    return {"sample_id": sid(sample), "dataset": dataset(sample), "stage2_task_id": task(sample),
            "visual_group": str(sample.stage2.pair_id or sid(sample)), "question": sample.question,
            "answer": sample.answer, "answer_mode": sample.answer_mode, "options": list(sample.options),
            "valid_letters": list(sample.valid_letters), "max_answer_tokens": 256, "answer_string_features": string_features(sample.answer)}


def validate_scored(rows, dev):
    require(isinstance(rows, list) and len(rows) == len(dev), "scored cohort count differs")
    for row, sample in zip(rows, dev):
        require(row["sample_id"] == sid(sample) and row["task"] == f"{dataset(sample)}::task{task(sample)}"
                and row["reference"] == sample.answer, "scored identity/task/reference differs")
        require(isinstance(row["prediction"], str), "prediction must be a string")
        require(abs(row["token_f1"] - scores(row["prediction"], sample.answer)["normalized_f1"]) < 1e-12,
                "sealed scorer F1 differs")


def audit(config_path):
    from agrimoe.data.mmap_cache import load_private_mmap_cache
    from scripts import tune_agrimoe_connector_alignment_v1 as connector
    from scripts.tune_agrimoe_adaptation_warmup_dev import select_data

    config = read(config_path)
    require(config.get("schema") == SCHEMA and config.get("scope") == SCOPE, "explicit CPU Train/consumedDev scope required")
    output = Path(config["output_dir"])
    require(output.is_absolute() and output.parent.resolve() == ROOT / "outputs" and not output.exists(),
            "new direct output child required")
    for name in ("scripts/audit_agrimoe_plant_supervision_v1.py", "tests/test_audit_agrimoe_plant_supervision_v1.py"):
        require(name in config["code"] and checked(config["code"][name]) == ROOT / name, "diagnostic code spec required")
    for spec in config["code"].values():
        checked(spec)
    registration = read(checked(config["source_registration"]))
    result = read(checked(config["source_result"]))
    completion = read(checked(config["source_audit"]))
    require(registration["schema"] == "agrimoe.task_retention.v1"
            and result["schema"] == "agrimoe.task_retention.result.v1"
            and completion["schema"] == "agrimoe.task_retention.completion_audit.v1" and result["status"] == "COMPLETE"
            and completion["status"] == "AUDIT_PASS", "latest completed task_retention required")
    for source in (registration, result, completion):
        require(source["scope"].get("formal_test_used") is False
                and source["scope"].get("native_references_read") is False
                and source["scope"].get("previously_consumed") is True, "source consumedDev scope differs")
    out = Path(registration["output_dir"])
    require(checked(config["source_result"]) == out / "result.json" and checked(config["source_audit"]) == out / "completion_audit.json", "source paths differ")
    require(completion["config_sha256"] == config["source_registration"]["sha256"]
            and completion["result_sha256"] == config["source_result"]["sha256"], "completion source hashes differ")
    seal = read(checked({"path": str(out / "prediction_seal.json"), "sha256": completion["joint_seal_sha256"]}))
    require(seal["schema"] == "agrimoe.task_retention.seal.v1" and result["prediction_seal_sha256"] == completion["joint_seal_sha256"]
            and seal["sealed_before_scoring"] is True and result["artifacts"] == seal["artifacts"], "joint seal differs")
    require(seal["registration_sha256"] == completion["registration_sha256"] ==
            config["source_registration"]["sha256"], "registration seal differs")
    prepared = read(checked({"path": str(out / "prepare.json"), "sha256": seal["artifacts"]["prepare.json"]}))
    require(completion["prepare_sha256"] == seal["artifacts"]["prepare.json"], "prepare seal differs")
    lineage = []
    old = registration
    for key in ("source_registration", "parent_registration", "visual_path_registration", "contract_registration"):
        lineage.append(old[key])
        old = read(checked(old[key]))
    lineage.append(old["artifacts"]["source_registration"])
    old = read(checked(old["artifacts"]["source_registration"]))
    inputs = {name: checked(old["inputs"][name]) for name in ("cache", "vocabulary", "query_config", "moe_config")}
    cache = load_private_mmap_cache(inputs["cache"])
    validate_cache(cache)
    pool, dev = select_data(cache)
    train = connector.select_train(pool)
    validate_ids(train, dev, prepared, seal, result)
    task1_dev = [s for s in dev if task(s) == 1]
    require(len(task1_dev) == 43 and Counter(dataset(s) for s in task1_dev)["plantexpertvqa"] == 21,
            "fixed consumed Dev task1 43 / plantexpert21 required")
    # Scored JSON is post-seal: completion_audit binds its hashes to the joint seal.
    scored = {}
    for arm in ARMS:
        name = "parent_scored.json" if arm == "parent" else arm + "/scored.json"
        h = completion["parent_scored_sha256"] if arm == "parent" else completion["scored_sha256"][arm]
        scored[arm] = read(checked({"path": str(out / name), "sha256": h}))
        validate_scored(scored[arm], dev)
    timelines = {}
    for arm in ARMS[1:]:
        name = arm + "/updates.json"
        timelines[arm] = chronology(train, read(checked({"path": str(out / name), "sha256": seal["artifacts"][name]})))
    require(timelines["joint"] == timelines["plant_weight2"], "arm exposure chronologies differ")
    all_seen, fixed_seen = seen_counts(cache["train"]), seen_counts(train)
    all_coverage, fixed_coverage = coverage_index(cache["train"]), coverage_index(train)
    rows = []
    for i, sample in enumerate(dev):
        if task(sample) != 1:
            continue
        row = raw_record(sample)
        key = (dataset(sample), normalized(sample.answer))
        row["train_seen"] = {"all_train_frequency": all_seen[key], "fixed512_frequency": fixed_seen[key],
                             "all_train_seen": all_seen[key] > 0, "fixed512_seen": fixed_seen[key] > 0}
        row["coverage"] = {"all_train": coverage(sample, all_coverage), "fixed512": coverage(sample, fixed_coverage)}
        row["predictions"] = {}
        for arm in ARMS:
            prediction = scored[arm][i]["prediction"]
            metrics = scores(prediction, sample.answer)
            row["predictions"][arm] = {"raw": prediction, "normalized": normalized(prediction),
                "prefix_stripped_descriptive_only": stripped(prediction), **metrics,
                "nonempty_normalized_mismatch": bool(normalized(prediction)) and not bool(metrics["normalized_em"]),
                "string_features": string_features(prediction)}
        rows.append(row)
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"]].append(row)
    prediction_summary = {}
    for name, subset in sorted(groups.items()):
        prediction_summary[name] = {}
        for arm in ARMS:
            values = [r["predictions"][arm] for r in subset]
            prediction_summary[name][arm] = {
                "normalized_predicted_answer": frequency(v["normalized"] for v in values),
                "prefix_stripped_descriptive_only": frequency(v["prefix_stripped_descriptive_only"] for v in values),
                "mean_normalized_f1": sum(v["normalized_f1"] for v in values) / len(values),
                "mean_normalized_em": sum(v["normalized_em"] for v in values) / len(values),
                "nonempty_normalized_mismatch_count": sum(v["nonempty_normalized_mismatch"] for v in values),
                "description_cue_count": sum(v["string_features"]["description_cue"] for v in values),
                "multiple_sentence_count": sum(v["string_features"]["sentence_count"] > 1 for v in values),
                "multiple_species_token_count": sum(v["string_features"]["multiple_species_tokens"] for v in values),
                "word_length_frequency": dict(Counter(str(v["string_features"]["word_tokens"]) for v in values))}
    train_summary = {"schema": SCHEMA + ".train_summary", "all_train_task1": distributions(cache["train"]),
                     "fixed512_task1": distributions(train),
                     "fixed512_public_task_counts_by_dataset": {name: dict(Counter(str(task(s)) for s in train if dataset(s) == name)) for name in sorted({dataset(s) for s in train})},
                     "dev_task1_collisions": collisions(task1_dev), "all_train_collisions_by_dataset_task": collisions([s for s in cache["train"] if task(s) == 1]),
                     "fixed512_collisions_by_dataset_task": collisions(train), "chronology": timelines,
                     "fixed512_task1_raw_records": [raw_record(s) for s in train if task(s) == 1]}
    report = {"schema": SCHEMA + ".report", "status": "AUDIT_PASS", "scope": SCOPE,
              "source_registration": config["source_registration"], "source_result": config["source_result"],
              "source_audit": config["source_audit"], "lineage": lineage, "config_sha256": digest(config_path),
              "counts": {"train": 23999, "calibration_cache": 2283, "fixed_train": 512, "consumed_dev": 256, "dev_task1": 43},
              "inputs": {k: old["inputs"][k] for k in inputs}, "query_config": read(inputs["query_config"]),
              "prediction_summary_by_dataset": prediction_summary,
              "seen_summary_by_dataset": {k: {"count": len(v), "all_train_seen": sum(r["train_seen"]["all_train_seen"] for r in v),
                                              "fixed512_seen": sum(r["train_seen"]["fixed512_seen"] for r in v)} for k, v in groups.items()},
              "definitions": {"seen": "same dataset, task1, exact normalized full answer; no prefix stripping or aliases",
                  "raw_class": "unchanged original answer, including This is prefixes",
                  "conflict": "same dataset/task/question/mode/options with different normalized answers; not verified semantic contradiction",
                  "scored_binding": "completion_audit hashes post-scoring JSON and its originating joint prediction seal",
                  "token_lengths": "omitted in minimal audit; no tokenizer or model loaded"},
              "limitations": ["Consumed Development, not independent confirmation; no Test/Native reads.",
                  "String mismatch and description/species cues do not establish semantic wrongness.",
                  "Exposure chronology and prediction modes are descriptive associations, not causal explanations.",
                  "No label correction, scorer aliases, GPU parameter choice, or recipe selection."]}
    output = Path(config["output_dir"])
    require(output.is_absolute() and output.parent.resolve() == ROOT / "outputs" and not output.exists(),
            "new direct output child required")
    require(read(config_path) == config, "config changed during diagnostic")
    output.mkdir()
    for name, payload in (("rows.json", {"schema": SCHEMA + ".rows", "scope": SCOPE, "rows": rows}),
                          ("train_summary.json", train_summary)):
        with (output / name).open("x") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    report["outputs"] = {name: {"path": str(output / name), "sha256": digest(output / name)}
                         for name in ("rows.json", "train_summary.json")}
    with (output / "report.json").open("x") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.config)
    print(json.dumps({"status": report["status"], "counts": report["counts"]}, allow_nan=False))


if __name__ == "__main__":
    main()
