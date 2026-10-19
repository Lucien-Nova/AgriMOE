"""CPU-only, runner-independent checks for the registered plant-answer experiment."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import math
from numbers import Integral, Real

import torch

from scripts import agrimoe_plant_answer_pack_v1 as science

ARMS = ("plant_ce", "answer_margin")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value, name, nonnegative=False):
    _require(isinstance(value, Real) and not isinstance(value, bool)
             and math.isfinite(value), f"{name}: expected finite number")
    _require(not nonnegative or value >= 0, f"{name}: must be nonnegative")
    return float(value)


def _stream(metadata):
    _require(isinstance(metadata, Mapping), "metadata must be a mapping")
    rows = metadata.get("train", [])
    _require(isinstance(rows, list) and len(rows) == 64, "train metadata count must be 64")
    _require(all(isinstance(row, Mapping) and isinstance(row.get("sample_id"), str)
                 for row in rows), "invalid train metadata IDs")
    ids = [row["sample_id"] for row in rows]
    _require(len(set(ids)) == 64, "train IDs must be unique")
    stream = metadata.get("stream_indices")
    _require(isinstance(stream, list) and len(stream) == 512, "stream budget must be 512")
    _require(all(isinstance(i, Integral) and not isinstance(i, bool) and 0 <= i < 64
                 for i in stream), "invalid stream index")
    for epoch in range(8):
        actual = stream[epoch * 64:(epoch + 1) * 64]
        _require(sorted(actual) == list(range(64)), "each stream epoch must cover all 64 IDs")
        expected = sorted(range(64), key=lambda i: science.digest(science.SEED, epoch, ids[i]))
        _require(actual == expected, "stream differs from fixed seed ordering")
    ordered = [ids[i] for i in stream]
    _require(metadata.get("train_id_sha256") == science.identity(ids), "train ID hash mismatch")
    _require(metadata.get("exposure_counts") == dict(Counter(ordered)), "exposure counts mismatch")
    return ordered


def validate_trace(steps, metadata, arm):
    """Validate a final64 trace against the pack's exact ordered exposure stream.

    ``margin_penalty`` is the unweighted sample mean of the per-sample hinge;
    it need not equal the hinge of the reported mean LM losses, or be positive.
    """
    _require(arm in ARMS, "unknown arm")
    ordered = _stream(metadata)
    _require(isinstance(steps, list) and len(steps) == 64, "trace budget must be 64 updates")
    active = 0
    for update, step in enumerate(steps, 1):
        _require(isinstance(step, Mapping), "trace step must be a mapping")
        _require(isinstance(step.get("update"), Integral) and not isinstance(step["update"], bool)
                 and step["update"] == update, "trace update order mismatch")
        _require(step.get("sample_ids") == ordered[(update - 1) * 8:update * 8],
                 "trace ordered sample IDs differ from stream")
        values = {name: _finite(step.get(name), name, name in (
            "positive_lm", "negative_lm", "margin_penalty", "preclip_global_norm"))
                  for name in ("positive_lm", "negative_lm", "margin_penalty", "moe_loss",
                               "mean_loss", "preclip_global_norm")}
        penalty = values["margin_penalty"]
        lower_bound = max(0., science.OBJECTIVE["margin"] + values["positive_lm"] - values["negative_lm"])
        _require(penalty + 1e-6 >= lower_bound, "margin penalty violates mean hinge lower bound")
        expected = values["positive_lm"] + values["moe_loss"]
        if arm == "answer_margin":
            expected += science.OBJECTIVE["coefficient"] * penalty
        _require(math.isclose(values["mean_loss"], expected, rel_tol=1e-5, abs_tol=1e-6),
                 "mean_loss differs from arm objective")
        active += penalty > 0
    return {"arm": arm, "updates": 64, "exposures": 512, "unique_train_count": 64,
            "finite_loss_steps": 64, "finite_gradient_steps": 64,
            "positive_margin_steps": active, "ordered_id_sha256": science.identity(ordered)}


def _equal(left, right):
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and left.device.type == right.device.type == "cpu"
                and left.dtype == right.dtype and left.shape == right.shape
                # Compare exact storage bytes: missing wavelengths legitimately contain NaN.
                and torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                                right.contiguous().reshape(-1).view(torch.uint8)))
    if type(left) is not type(right):
        return False
    if is_dataclass(left):
        return all(_equal(getattr(left, f.name), getattr(right, f.name)) for f in fields(left))
    if isinstance(left, Mapping):
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    if hasattr(left, "__dict__"):
        return _equal(vars(left), vars(right))
    return left == right


def validate_pack(pack):
    """Check an already loaded CPU pack; never load a runner, bank, or cache.

    Raw-Train provenance is checked against the positive samples retained in
    this pack; establishing membership in the full original Train requires the
    separately sealed input hashes, not access to that large cache here.
    """
    _require(isinstance(pack, Mapping), "pack must be a mapping")
    metadata = pack.get("metadata")
    _stream(metadata)
    _require(metadata.get("schema") == "agrimoe.plant_answer_pack.v1", "pack schema mismatch")
    _require(metadata.get("selection") == science.SELECTION, "selection constants mismatch")
    selected = metadata.get("selected_entities")
    _require(isinstance(selected, Mapping) and set(selected) == set(science.SOURCES), "selected sources mismatch")
    for source, entities in selected.items():
        _require(isinstance(entities, list) and len(entities) == len(set(entities)) == 8
                 and set(entities) <= set(science.ENTITIES), "selected entities mismatch")
        _require(entities == sorted(entities, key=lambda e: science.digest(science.SEED, source, e)),
                 "selected entity order mismatch")
    ids, groups, hashes = set(), set(), set()
    for split, count, per_entity in (("train", 64, 4), ("probe", 16, 1)):
        samples, rows = pack.get(split), metadata.get(split)
        _require(isinstance(samples, list) and isinstance(rows, list)
                 and len(samples) == len(rows) == count, f"{split} count mismatch")
        balance = Counter()
        for sample, row in zip(samples, rows):
            record = science.entity_record(sample)
            _require(record is not None and isinstance(row, Mapping), "ineligible positive sample")
            _require(all(row.get(k) == v for k, v in record.items()), "positive metadata mismatch")
            sid, source, entity = record["sample_id"], record["source"], record["entity"]
            _require(entity in selected[source], "unselected entity")
            _require(sample.stage2.visual_tokens.device.type == "cpu", "pack tensors must be CPU")
            visual_hash = science.visual_sha(sample)
            _require(row.get("visual_sha256") == visual_hash, "visual hash mismatch")
            group = (source, record["pair_id"])
            _require(sid not in ids and group not in groups and visual_hash not in hashes,
                     "Train/probe ID or visual overlap")
            ids.add(sid)
            groups.add(group)
            hashes.add(visual_hash)
            balance[source, entity] += 1
        _require(balance == Counter({(s, e): per_entity for s in science.SOURCES for e in selected[s]}),
                 f"{split} source/entity balance mismatch")
        _require(metadata.get(split + "_id_sha256") == science.identity([r["sample_id"] for r in rows]),
                 f"{split} ID hash mismatch")
    donors = {row["sample_id"]: (row, sample) for row, sample in zip(metadata["train"], pack["train"])}
    for split in ("train", "probe"):
        negatives = pack.get("negative_" + split)
        _require(isinstance(negatives, list) and len(negatives) == len(pack[split]), "negative count mismatch")
        for sample, negative, row in zip(pack[split], negatives, metadata[split]):
            entities = selected[row["source"]]
            entity = entities[(entities.index(row["entity"]) + 1) % 8]
            candidates = [r for r in metadata["train"] if r["source"] == row["source"] and r["entity"] == entity]
            expected = min(candidates, key=lambda r: science.digest(science.SEED, row["sample_id"], r["sample_id"]))
            _require(row.get("negative_donor_id") == expected["sample_id"], "negative donor differs from fixed Train rule")
            donor_row, donor = donors[expected["sample_id"]]
            _require(row.get("negative_entity") == entity
                     and row.get("negative_donor_visual_sha256") == donor_row["visual_sha256"]
                     and row.get("negative_answer") == negative.answer == donor.answer,
                     "negative raw Train answer/provenance mismatch")
            _require(type(sample) is type(negative) and is_dataclass(sample), "samples must be matching dataclasses")
            _require(all(_equal(getattr(sample, f.name), getattr(negative, f.name))
                         for f in fields(sample) if f.name != "answer"), "negative changed target fields")
    return {"train_count": 64, "probe_count": 16, "exposures": 512,
            "negative_train_count": 64, "negative_probe_count": 16,
            "train_id_sha256": metadata["train_id_sha256"],
            "probe_id_sha256": metadata["probe_id_sha256"]}


def compute_evaluation(scored_by_key, parent_reproduced):
    """Score the nine paired plant cohorts and three fresh/cached composites.

    Bootstrap resamples paired deltas within each source, retaining 22/21
    observations, then takes their micro mean (not an equal-source macro mean).
    """
    import random
    import re
    from scripts.audit_agrimoe_connector_alignment_v1 import answer_token_f1, metrics

    arms = ("parent",) + ARMS
    conditions = ("correct", "zero_visual", "wrong_visual")
    keys = {f"{arm}_{condition}" for arm in arms for condition in conditions}
    keys |= {f"{arm}_composite" for arm in arms}
    _require(isinstance(scored_by_key, Mapping) and set(scored_by_key) == keys,
             "expected nine plant cohorts and three composites")
    _require(isinstance(parent_reproduced, bool), "parent_reproduced must be boolean")
    summary, sources, concentration = {}, {}, {}
    anchor = None
    composite_anchor = None
    for key in sorted(keys):
        rows = scored_by_key[key]
        composite = key.endswith("_composite")
        _require(isinstance(rows, list) and len(rows) == (256 if composite else 43),
                 f"{key}: cohort count mismatch")
        _require(all(isinstance(r, Mapping) and all(isinstance(r.get(k), str)
                     for k in ("sample_id", "task", "prediction", "reference")) for r in rows),
                 f"{key}: invalid scored row")
        _require(len({r["sample_id"] for r in rows}) == len(rows), f"{key}: duplicate ID")
        identity = [(r["sample_id"], r["task"], r["reference"]) for r in rows]
        if composite:
            if composite_anchor is None:
                composite_anchor = identity
            _require(identity == composite_anchor, "composite paired identity/reference mismatch")
        else:
            if anchor is None:
                anchor = identity
            _require(identity == anchor, "plant paired identity/reference mismatch")
            _require(Counter(r["sample_id"].split("::", 1)[0] for r in rows)
                     == Counter({"cddm": 22, "plantexpertvqa": 21}), "plant source counts must be 22/21")
        summary[key] = metrics(rows)
        by_source = {}
        for row in rows:
            by_source.setdefault(row["sample_id"].split("::", 1)[0], []).append(row)
        sources[key] = {source: metrics(values) for source, values in sorted(by_source.items())}
        expert = by_source.get("plantexpertvqa", [])
        answers = Counter(" ".join(re.findall(r"[a-z0-9]+", r["prediction"].lower())) for r in expert)
        concentration[key] = {"count": len(expert),
                              "top1_fraction": max(answers.values(), default=0) / len(expert) if expert else 0.,
                              "normalized_full_answer_counts": dict(sorted(answers.items()))}
    for arm in arms:
        plant = scored_by_key[f"{arm}_correct"]
        composite = {r["sample_id"]: r for r in scored_by_key[f"{arm}_composite"]}
        _require(all(r["sample_id"] in composite and all(composite[r["sample_id"]][k] == r[k]
                     for k in ("task", "prediction", "reference")) for r in plant),
                 "composite fresh plant rows differ")
    plant_ids = {r["sample_id"] for r in scored_by_key["parent_correct"]}
    cached = [{r["sample_id"]: {k: r[k] for k in ("task", "prediction", "reference")}
               for r in scored_by_key[f"{arm}_composite"] if r["sample_id"] not in plant_ids} for arm in arms]
    _require(cached[0] == cached[1] == cached[2] and len(cached[0]) == 213,
             "composite cached nonplant rows differ")

    comparisons = {}
    candidate = scored_by_key["answer_margin_correct"]
    for baseline in ("parent", "plant_ce"):
        before = scored_by_key[f"{baseline}_correct"]
        deltas = {source: [] for source in science.SOURCES}
        for a, b in zip(before, candidate):
            deltas[a["sample_id"].split("::", 1)[0]].append(
                answer_token_f1(b["prediction"], b["reference"]) - answer_token_f1(a["prediction"], a["reference"]))
        rng = random.Random(science.GATE["bootstrap_seed"])
        draws = []
        for _ in range(science.GATE["bootstrap_repeats"]):
            draws.append(sum(sum(values[rng.randrange(len(values))] for _ in values)
                             for values in deltas.values()) / 43)
        draws.sort()
        comparisons[f"candidate_vs_{baseline}"] = {
            "metric": "source_stratified_paired_micro_token_f1",
            "gain": sum(map(sum, deltas.values())) / 43,
            "ci_lower": draws[49], "ci_upper": draws[1950],
            "source_gains": {s: sum(v) / len(v) for s, v in deltas.items()},
            "source_counts": {s: len(v) for s, v in deltas.items()},
            "repeats": science.GATE["bootstrap_repeats"], "seed": science.GATE["bootstrap_seed"]}
    candidate_metrics = summary["answer_margin_correct"]
    parent_metrics = summary["parent_correct"]
    parent_comparison = comparisons["candidate_vs_parent"]
    ce_comparison = comparisons["candidate_vs_plant_ce"]
    gate = science.GATE
    checks = {
        "parent_reproduced": parent_reproduced,
        "gain_vs_parent": parent_comparison["gain"] >= gate["plant_gain_vs_parent_ge"],
        "gain_vs_ce": ce_comparison["gain"] >= gate["plant_gain_vs_ce_ge"],
        "paired_ci_vs_parent": parent_comparison["ci_lower"] > gate["both_paired_ci_lower_gt"],
        "paired_ci_vs_ce": ce_comparison["ci_lower"] > gate["both_paired_ci_lower_gt"],
        "source_drop": min(parent_comparison["source_gains"].values()) >= gate["source_drop_vs_parent_ge"],
        "plant_em": candidate_metrics["micro_exact_match"] - parent_metrics["micro_exact_match"] >= gate["plant_em_gain_vs_parent_ge"],
        "zero_visual": candidate_metrics["micro_token_f1"] - summary["answer_margin_zero_visual"]["micro_token_f1"] >= gate["correct_minus_zero_f1_ge"],
        "wrong_visual": candidate_metrics["micro_token_f1"] - summary["answer_margin_wrong_visual"]["micro_token_f1"] >= gate["correct_minus_wrong_f1_ge"],
        "plantexpert_concentration": concentration["parent_correct"]["top1_fraction"] - concentration["answer_margin_correct"]["top1_fraction"] >= gate["plantexpert_top1_fraction_drop_ge"],
        "plantexpert_em": sources["answer_margin_correct"]["plantexpertvqa"]["micro_exact_match"] - sources["parent_correct"]["plantexpertvqa"]["micro_exact_match"] > gate["plantexpert_em_gain_gt"],
    }
    return {"metrics": summary, "per_source": sources, "concentration": concentration,
            "comparisons": comparisons, "gate_checks": checks,
            "parent_reproduced": parent_reproduced, "gate_passed": all(checks.values()), "promote": False}


def _raw_rows(payload, count):
    _require(isinstance(payload, Mapping) and payload.get("status") == "SEALED", "raw must be SEALED")
    rows = payload.get("rows")
    _require(isinstance(rows, list) and len(rows) == count, "raw cohort count mismatch")
    _require(all(isinstance(r, Mapping) and set(r) == {"sample_id", "task", "prediction"}
                 and all(isinstance(v, str) for v in r.values()) for r in rows), "invalid/reference-bearing raw")
    ids = [r["sample_id"] for r in rows]
    _require(len(set(ids)) == count and payload.get("ordered_id_hash") == science.identity(ids), "raw ID hash mismatch")
    return rows


def _paired_scored(raw, scored, references=None):
    _require(isinstance(scored, list) and len(raw) == len(scored), "scored count mismatch")
    for index, (r, s) in enumerate(zip(raw, scored)):
        _require(isinstance(s, Mapping) and all(s.get(k) == v for k, v in r.items())
                 and isinstance(s.get("reference"), str), "raw/scored mismatch")
        if references is not None:
            _require(s["reference"] == references[index], "diagnostic reference differs from raw Train")


def validate_diagnostic(folder, pack, initial=False):
    """Recompute a sealed diagnostic without replaying teacher-forced forwards."""
    from pathlib import Path
    from scripts import audit_agrimoe_connector_alignment_v1 as base
    folder = Path(folder)
    seal = base.read_json(folder / "seal.json")
    _require(seal.get("sealed_before_scoring") is True and set(seal.get("artifacts", {})) == {"raw.json", "nll.json"},
             "diagnostic seal incomplete")
    for name, digest in seal["artifacts"].items():
        base.checked({"path": str(folder / name), "sha256": digest})
    _require((folder / "scored.json").stat().st_mtime_ns >= (folder / "seal.json").stat().st_mtime_ns,
             "diagnostic scoring predates seal")
    samples = pack["train"] + pack["probe"]
    ids = [science.sample_id(s) for s in samples]
    raw = _raw_rows(base.read_json(folder / "raw.json"), 80)
    _require([r["sample_id"] for r in raw] == ids, "diagnostic ID order mismatch")
    scored = base.read_json(folder / "scored.json")
    _paired_scored(raw, scored, [s.answer for s in samples])
    nll = base.read_json(folder / "nll.json")
    expected = [(sid, "correct") for sid in ids]
    if initial:
        expected += [(sid, condition) for condition in ("zero_visual", "wrong_visual") for sid in ids[64:]]
    _require(isinstance(nll, list) and len(nll) == len(expected), "diagnostic NLL budget mismatch")
    for row, (sid, condition) in zip(nll, expected):
        _require(row.get("sample_id") == sid and row.get("condition") == condition, "diagnostic NLL order mismatch")
        for field in ("positive_lm", "negative_lm"):
            _finite(row.get(field), field, True)
    summary = {"train": base.metrics(scored[:64]), "probe": base.metrics(scored[64:]),
               "teacher_forced_sample_forwards": 224 if initial else 160,
               "fresh_generations": 80, "finite_losses": True,
               "mean_positive_lm": sum(r["positive_lm"] for r in nll[:80]) / 80,
               "mean_negative_lm": sum(r["negative_lm"] for r in nll[:80]) / 80}
    base.assert_same(base.read_json(folder / "summary.json"), summary, "diagnostic summary")
    return summary


def _checkpoint_audit(out, arm, parent):
    from scripts import audit_agrimoe_connector_alignment_v1 as base
    folder = out / arm
    start = base.read_json(folder / "optimizer_start_audit.json")
    initial = base.load_small_checkpoint(folder / "initial_small_checkpoint.pt")
    final = base.load_small_checkpoint(folder / "checkpoint_final.pt")
    _require(initial.get("arm") == final.get("arm") == arm and initial.get("updates") == 0
             and final.get("updates") == 64, "checkpoint arm/update mismatch")
    a, b = initial["trainable_model"], final["trainable_model"]
    _require(set(a) == set(b) == set(parent) and bool(a), "checkpoint keyset differs")
    _require(all(_equal(a[k], parent[k]) for k in a), "arm initial differs from parent")
    _require(start.get("fresh_optimizer_state_entries") == 0, "optimizer moments not fresh")
    fingerprint = base.tensor_fingerprint(a, list(a))
    _require(start.get("initial_small_fingerprint") == fingerprint, "initial fingerprint differs")
    active = start.get("active_names")
    _require(isinstance(active, Mapping) and set(active) == {"bridge", "lora", "moe"}, "active roles differ")
    names = [name for values in active.values() for name in values]
    _require(all(isinstance(v, list) and v for v in active.values()) and len(set(names)) == len(names)
             and set(names) <= set(a), "invalid active names")
    frozen = start.get("frozen_names")
    _require(isinstance(frozen, list) and len(set(frozen)) == len(frozen) and not set(frozen) & set(names), "frozen/active overlap")
    _require(start.get("group_learning_rates") == {r: science.TRAINING["learning_rate"] for r in active}, "learning rates differ")
    capacity = start.get("training_capacity_factor")
    _require(isinstance(capacity, list) and bool(capacity) and all(v == 1.25 for v in capacity), "training capacity differs")
    changed = {}
    for name in a:
        _require(a[name].dtype == b[name].dtype and a[name].shape == b[name].shape
                 and bool(torch.isfinite(b[name]).all()), "final tensor schema/nonfinite mismatch")
        if name not in names:
            _require(torch.equal(a[name], b[name]), "inactive small tensor changed")
    for role, values in active.items():
        changed[role] = sum(not torch.equal(a[n], b[n]) for n in values)
        _require(changed[role] > 0, "active role did not change")
    frozen_audit = base.read_json(folder / "frozen_parameter_audit.json")
    _require(frozen_audit.get("unchanged") is True
             and frozen_audit.get("before") == frozen_audit.get("after") == start.get("frozen_fingerprint")
             and isinstance(start.get("frozen_fingerprint"), str), "frozen runtime attestation differs")
    return {"initial_fingerprint": fingerprint, "changed_active_tensors": changed,
            "full_runtime_frozen_check": "sealed attestation only"}



def _live_reference_map(config, prepared):
    from pathlib import Path
    from scripts import audit_agrimoe_connector_alignment_v1 as base
    manifest = base.read_json(base.checked(config["parent_live_manifest"]))
    path = (Path(prepared["live_output"]) / "parent_scored.json").resolve()
    artifacts = manifest.get("artifacts")
    _require(isinstance(artifacts, list), "invalid parent live manifest")
    bindings = [spec for spec in artifacts if isinstance(spec, Mapping)
                and isinstance(spec.get("path"), str) and base.resolve(spec["path"]).resolve() == path]
    _require(len(bindings) == 1, "live parent_scored missing/duplicate manifest binding")
    base.checked(bindings[0])
    rows = base.read_json(path)
    _require(isinstance(rows, list) and len(rows) == 256, "live scored cohort must be 256")
    _require(all(isinstance(row, Mapping) and all(isinstance(row.get(k), str)
                 for k in ("sample_id", "task", "reference")) for row in rows), "invalid live scored references")
    ids = [row["sample_id"] for row in rows]
    _require(len(set(ids)) == 256 and science.identity(ids) == prepared["calibration_id_sha256"],
             "live scored calibration identity differs")
    return {row["sample_id"]: (row["task"], row["reference"]) for row in rows}


def _validate_dev_references(rows, reference_map):
    for row in rows:
        _require(row["sample_id"] in reference_map
                 and (row["task"], row["reference"]) == reference_map[row["sample_id"]],
                 "new Dev scored ID/task/reference differs from pinned live references")

def audit(config_path):
    """Verify completed or diagnostic-stop artifacts; publish one new report.

    Large frozen inputs are streamed for SHA verification only, never unpickled.
    Only the bounded CPU pack and small bank checkpoints are deserialized.
    """
    import json
    from pathlib import Path
    from scripts import audit_agrimoe_connector_alignment_v1 as base
    config_path = Path(config_path)
    config = base.read_json(config_path)
    out = base.resolve(config["output_dir"])
    _require(not (out / "completion_audit.json").exists(), "completion audit already exists")
    _require(not (out / "failure.json").exists(), "failure artifact exists")
    result = base.read_json(out / "result.json")
    status = result.get("status")
    _require(status in ("COMPLETE", "STOP_DIAGNOSTIC_NO_TRAIN"), "invalid result status")
    state = base.read_json(out / "pipeline_status.json")
    _require(state.get("phase") == status, "pipeline terminal status differs")
    for name in ("exit_code.txt", "process_exit_code.txt"):
        _require((out / name).read_text().strip() == "0", f"{name}: exit 0 required")
    _require(base.read_json(out / "registration.json") == config, "registration mismatch")
    code = config.get("code")
    _require(isinstance(code, Mapping) and len(code) == 6, "six code bindings required")
    for name, spec in code.items():
        _require(isinstance(name, str) and name.startswith(("scripts/", "tests/"))
                 and base.checked(spec).resolve() == (base.ROOT / name).resolve(), "code path binding differs")
    _require(config.get("scope") == {
        "development_only": True, "previously_consumed": True, "formal_test_used": False,
        "native_references_read": False, "independent_confirmation": False, "sota_claim_supported": False},
        "registered scope differs")
    _require(config.get("schema") == "agrimoe.plant_answer_margin.v1" and config.get("promote") is False, "registration scope mismatch")
    for key, expected in (("selection", science.SELECTION), ("training", science.TRAINING),
                          ("objective", science.OBJECTIVE), ("diagnostic_gate", science.DIAGNOSTIC_GATE),
                          ("gate", science.GATE), ("budget", science.BUDGET)):
        _require(config.get(key) == expected, f"{key} constants mismatch")
    prepared = base.read_json(out / "prepare.json")
    _require(prepared.get("config") == config, "prepare config mismatch")
    for field in ("runtime", "inputs"):
        frozen = prepared.get(field)
        _require(isinstance(frozen, Mapping) and bool(frozen), f"empty prepare {field}")
        for path, digest in frozen.items():
            base.checked({"path": path, "sha256": digest})
    current_runtime = {str(p.relative_to(base.ROOT)): base.sha256_file(p)
                       for directory in ("scripts", "agrimoe", "tests")
                       for p in sorted((base.ROOT / directory).rglob("*"))
                       if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    _require(prepared["runtime"] == current_runtime, "runtime manifest file set/hash differs")
    def check_specs(value):
        if isinstance(value, Mapping):
            if {"path", "sha256"} <= value.keys():
                path = base.checked(value).resolve()
                _require(prepared["inputs"].get(str(path)) == value["sha256"], "config spec missing from frozen inputs")
            else:
                for child in value.values():
                    check_specs(child)
        elif isinstance(value, list):
            for child in value:
                check_specs(child)
    check_specs(config)
    for spec in prepared["banks"].values():
        bank_path = base.checked(spec).resolve()
        _require(prepared["inputs"].get(str(bank_path)) == spec["sha256"], "bank not pinned in frozen inputs")
    seal = base.read_json(out / "prediction_seal.json")
    _require(seal.get("sealed_before_scoring") is True
             and seal.get("registration_sha256") == base.sha256_file(out / "registration.json"), "invalid joint seal")
    artifacts = seal.get("artifacts")
    _require(isinstance(artifacts, Mapping), "invalid artifact map")
    required = {"registration.json", "prepare.json", "pack.pt", "pack_metadata.json"}
    diagnostics = ["parent_diagnostic"] + ([arm + "_diagnostic" for arm in ARMS] if status == "COMPLETE" else [])
    for folder in diagnostics:
        required |= {f"{folder}/{n}.json" for n in ("raw", "nll", "seal", "scored", "summary")}
    required.add("parent_diagnostic/donors.json")
    keys = [f"{arm}_{condition}" for arm in ("parent",) + ARMS for condition in ("correct", "zero_visual", "wrong_visual")]
    keys += [f"{arm}_composite" for arm in ("parent",) + ARMS]
    if status == "COMPLETE":
        required |= {key + "_raw.json" for key in keys} | {"provenance.json", "dev_context_raw.json"}
        for arm in ARMS:
            required |= {f"{arm}/{n}" for n in ("initial_small_checkpoint.pt", "checkpoint_final.pt", "updates.json",
                                                   "optimizer_start_audit.json", "frozen_parameter_audit.json")}
    _require(required <= artifacts.keys(), "incomplete joint artifact seal")
    _require(not any(n.endswith("_scored.json") or n in ("result.json", "scoring_started.json") for n in artifacts),
             "Dev scoring artifact in pre-scoring seal")
    def verify_seal():
        for name, digest in artifacts.items():
            path = (out / name).resolve()
            _require(path.is_relative_to(out.resolve()) and path != out.resolve(), "unsafe seal path")
            base.checked({"path": str(path), "sha256": digest})
    verify_seal()
    pack_path = base.checked({"path": str(out / "pack.pt"), "sha256": prepared["pack_sha256"]})
    _require(pack_path.stat().st_size <= 512 * 1024**2, "pack too large for CPU audit")
    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    _require(pack["metadata"] == base.read_json(out / "pack_metadata.json"), "pack metadata differs")
    _require(pack["metadata"] == base.read_json(base.checked(config["selection_audit"])),
             "pack metadata differs from pinned selection_audit")
    pack_report = validate_pack(pack)
    diagnostic_reports = {name: validate_diagnostic(out / name, pack, name == "parent_diagnostic") for name in diagnostics}
    should_train = diagnostic_reports["parent_diagnostic"]["train"]["micro_exact_match"] < science.DIAGNOSTIC_GATE["train_em_lt"]
    _require(should_train == (status == "COMPLETE"), "diagnostic training gate differs")
    arm_reports = {}
    evaluation = None
    if status == "COMPLETE":
        parent = base.load_small_checkpoint(base.checked(prepared["banks"]["parent"]))["trainable_model"]
        for arm in ARMS:
            steps = base.read_json(out / arm / "updates.json")
            validate_runtime_trace(steps, base.read_json(out / arm / "optimizer_start_audit.json")["active_names"])
            arm_reports[arm] = {"checkpoint": _checkpoint_audit(out, arm, parent),
                                "trace": validate_trace(steps, pack["metadata"], arm)}
        seal_time = (out / "prediction_seal.json").stat().st_mtime_ns
        scoring = base.read_json(out / "scoring_started.json")
        _require(scoring.get("joint_seal_sha256") == base.sha256_file(out / "prediction_seal.json")
                 and scoring.get("dev_references_read") is True
                 and (out / "scoring_started.json").stat().st_mtime_ns >= seal_time, "scoring precedes joint seal")
        # The old scored references are opened only after verify_seal() above.
        reference_map = _live_reference_map(config, prepared)
        raw, scored = {}, {}
        for key in keys:
            raw[key] = _raw_rows(base.read_json(out / (key + "_raw.json")), 256 if key.endswith("composite") else 43)
            path = out / (key + "_scored.json")
            _require(path.stat().st_mtime_ns >= seal_time, "Dev scored predates seal")
            scored[key] = base.read_json(path)
            _paired_scored(raw[key], scored[key])
            _validate_dev_references(scored[key], reference_map)
        live = Path(prepared["live_output"])
        for name in ("parent_raw.json", "adapted_raw.json"):
            path = (live / name).resolve()
            _require(str(path) in prepared["inputs"], "old raw not pinned in inputs")
        ids = {r["sample_id"] for r in raw["parent_correct"]}
        old_parent = [r for r in base.read_json(live / "parent_raw.json")["rows"] if r["sample_id"] in ids]
        reproduced = old_parent == raw["parent_correct"]
        _require(result.get("parent_reproduced") is reproduced, "parent reproduction decision differs")
        cached = _raw_rows(base.read_json(live / "adapted_raw.json"), 256)
        validate_contexts(base.read_json(out / "dev_context_raw.json"), prepared["dev_batch_offsets"], cached, raw)
        _require(science.identity([r["sample_id"] for r in cached]) == prepared["calibration_id_sha256"], "Dev calibration ID hash differs")
        provenance = base.read_json(out / "provenance.json")
        _require(set(provenance) == {arm + "_composite" for arm in ("parent",) + ARMS}, "provenance keys differ")
        for arm in ("parent",) + ARMS:
            key = arm + "_composite"
            fresh = {r["sample_id"]: r for r in raw[arm + "_correct"]}
            bank_sha = prepared["banks"]["parent"]["sha256"] if arm == "parent" else base.sha256_file(out / arm / "checkpoint_final.pt")
            expected_rows, expected_lineage = [], []
            for row in cached:
                is_plant = row["sample_id"] in fresh
                expected_rows.append(fresh[row["sample_id"]] if is_plant else row)
                expected_lineage.append({"sample_id": row["sample_id"], "origin": "fresh" if is_plant else "cached",
                    "checkpoint_sha256": bank_sha if is_plant else prepared["banks"]["adapted"]["sha256"],
                    "source": arm + "_correct_raw.json" if is_plant else str(live / "adapted_raw.json")})
            _require(raw[key] == expected_rows and provenance[key] == expected_lineage, "composite/provenance differs from pinned banks")
        evaluation = compute_evaluation(scored, reproduced)
        base.assert_same(result.get("evaluation"), evaluation, "evaluation")
        budget = {"optimizer_updates": 128, "training_teacher_forced_sample_forwards": 2048,
                  "train_diagnostic_teacher_forced_sample_forwards": 544, "train_diagnostic_generations": 240,
                  "dev_fresh_generations": 396, "total_fresh_generations": 636,
                  "cached_nonplant_predictions_per_composite": 213, "dev_references_read": True}
    else:
        _require(not any((out / arm).exists() for arm in ARMS)
                 and not any((out / (key + suffix)).exists() for key in keys for suffix in ("_raw.json", "_scored.json"))
                 and not (out / "scoring_started.json").exists(), "stop branch contains training/Dev artifacts")
        base.assert_same(result.get("diagnostic"), diagnostic_reports["parent_diagnostic"], "stop diagnostic")
        budget = {"optimizer_updates": 0, "training_teacher_forced_sample_forwards": 0,
                  "train_diagnostic_teacher_forced_sample_forwards": 224, "train_diagnostic_generations": 80,
                  "dev_fresh_generations": 0, "total_fresh_generations": 80, "dev_references_read": False}
    for key, value in budget.items():
        _require(result.get(key) == value, f"budget {key} differs")
    _require(state.get("optimizer_updates") == budget["optimizer_updates"], "pipeline update count differs")
    for key in ("promote", "formal_test_used", "native_references_read", "independent_confirmation", "sota_claim_supported"):
        _require(result.get(key) is False, f"forbidden claim: {key}")
    report = {"schema": "agrimoe.plant_answer_margin.completion_audit.v1", "status": "AUDIT_PASS",
              "audit_implementation": {"path": str(Path(__file__).resolve()), "sha256": base.sha256_file(Path(__file__))},
              "audit_patch": "v2: exact tensor bytes accept identical missing-wavelength NaN; original frozen audit failure preserved",
              "run_status": status, "promote": False, "pack": pack_report, "diagnostics": diagnostic_reports,
              "arms": arm_reports, "evaluation": evaluation, "budget": budget,
              "joint_seal_sha256": base.sha256_file(out / "prediction_seal.json"),
              "result_sha256": base.sha256_file(out / "result.json"), "verification_model_forwards": 0,
              "checkpoint_load_device": "cpu", "scope_limits": [
                  "Previously consumed Development, not independent confirmation, Test or SOTA evidence.",
                  "NLL, gradients, optimizer freshness, negative no-grad and full-runtime frozen checks are sealed runtime attestations, not replayed forwards.",
                  "Small-checkpoint equality is verified; absent base-model tensors and original full Train selection are not reconstructed.",
                  "Filesystem timestamps and hashes support artifact ordering, not proof of when references were first accessed."]}
    verify_seal()
    with (out / "completion_audit.json").open("x") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return report



def validate_contexts(contexts, offsets, calibration_raw, plant_raw):
    """Check all 396 generated context rows retain the original complete batch2."""
    keys = {f"{arm}_{condition}" for arm in ("parent",) + ARMS
            for condition in ("correct", "zero_visual", "wrong_visual")}
    _require(isinstance(contexts, Mapping) and set(contexts) == keys, "context groups differ")
    _require(isinstance(offsets, list) and len(offsets) == len(set(offsets)) == 22
             and offsets == sorted(offsets) and all(isinstance(i, int) and not isinstance(i, bool)
             and 0 <= i <= 254 and i % 2 == 0 for i in offsets), "invalid original batch offsets")
    anchor_ids = {r["sample_id"] for r in plant_raw["parent_correct"]}
    for key in sorted(keys):
        batches = contexts[key]
        _require(isinstance(batches, list) and len(batches) == 22, "context batch count differs")
        filtered, context_ids = [], []
        for batch, offset in zip(batches, offsets):
            _require(isinstance(batch, Mapping) and batch.get("batch_offset") == offset, "context offset differs")
            rows = batch.get("rows")
            _require(isinstance(rows, list) and len(rows) == 2, "context must retain complete batch2")
            for row, original in zip(rows, calibration_raw[offset:offset + 2]):
                _require(set(row) == {"sample_id", "task", "prediction"}
                         and all(isinstance(v, str) for v in row.values())
                         and all(row[k] == original[k] for k in ("sample_id", "task")), "context original batch identity differs")
                context_ids.append(row["sample_id"])
                if row["sample_id"] in anchor_ids:
                    filtered.append(row)
            _require(any(r["sample_id"] in anchor_ids for r in rows), "context batch has no plant")
        _require(len(set(context_ids)) == 44 and filtered == plant_raw[key], "filtered context differs from plant raw43")
    return {"groups": 9, "batches_per_group": 22, "context_rows_per_group": 44, "fresh_generations": 396}


def validate_runtime_trace(steps, active):
    """Check sealed microbatch/role attestations, without claiming GPU replay."""
    for step in steps:
        micros = step.get("micro_trace")
        _require(isinstance(micros, list) and len(micros) == 4, "micro2 x accum4 required")
        ids = []
        for micro in micros:
            _require(isinstance(micro.get("sample_ids"), list) and len(micro["sample_ids"]) == 2,
                     "microbatch IDs differ")
            ids.extend(micro["sample_ids"])
            for field in ("positive_lm", "negative_lm"):
                values = micro.get(field)
                _require(isinstance(values, list) and len(values) == 2, "per-sample LM count differs")
                for value in values:
                    _finite(value, field, True)
            for field in ("margin_penalty", "moe_loss", "mean_loss"):
                _finite(micro.get(field), field)
            expected = sum(max(0., science.OBJECTIVE["margin"] + p - n)
                           for p, n in zip(micro["positive_lm"], micro["negative_lm"])) / 2
            _require(math.isclose(micro["margin_penalty"], expected, rel_tol=1e-4, abs_tol=1e-5), "micro hinge mismatch")
            _require(micro.get("negative_regularizer_weight") == 0., "negative MoE regularizer included")
        _require(ids == step["sample_ids"], "micro ordered IDs differ")
        for field in ("positive_lm", "negative_lm", "margin_penalty", "moe_loss", "mean_loss"):
            expected = (sum(sum(m[field]) for m in micros) / 8 if field in ("positive_lm", "negative_lm")
                        else sum(m[field] for m in micros) / 4)
            _require(math.isclose(step[field], expected, rel_tol=1e-5, abs_tol=1e-6), "micro/update mean mismatch")
        roles = step.get("roles")
        _require(isinstance(roles, Mapping) and set(roles) == set(active), "trace roles differ")
        for role, names in active.items():
            record = roles[role]
            _require(record.get("registered_tensors") == len(names)
                     and isinstance(record.get("gradient_tensors"), int)
                     and 0 < record["gradient_tensors"] <= len(names)
                     and isinstance(record.get("changed_tensors"), int)
                     and 0 < record["changed_tensors"] <= len(names), "trace role tensor counts differ")
            for field in ("preclip_norm", "update_norm", "parameter_norm"):
                _finite(record.get(field), field, True)
            _require(record["preclip_norm"] > 0 and record["update_norm"] > 0, "trace role has no gradient/update")
    return {"microbatches": 256, "role_attestations": "checked, not replayed"}

def main():
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.config), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
