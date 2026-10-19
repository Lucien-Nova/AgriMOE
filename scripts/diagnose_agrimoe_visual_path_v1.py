"""Frozen, reference-blind Development visual-path probes and paired generation."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from scripts import evaluate_agrimoe_contract_repairs_v1 as contracts
from scripts import tune_agrimoe_regularizer_lifecycle_v1 as source
from scripts.diagnose_agrimoe_visual_dependence import transform_stage2_sample, value_sha256

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("correct", "zero_visual", "wrong_visual")
BUDGET = {"sample_count": 256, "micro_batch_size": 2, "optimizer_updates": 0,
          "max_new_tokens": 96, "min_new_tokens": 2, "bootstrap_repeats": 2000,
          "bootstrap_seed": 20261013, "eval_capacity_factor": 2.0}


def build_donors(samples):
    """Public identity/content-only matching; never inspect answers or predictions."""
    rows = []
    strata = defaultdict(list)
    for index, sample in enumerate(samples):
        stage = sample.stage2
        sid = source._sample_id(sample)
        modality = tuple(sorted(stage.modality_ids.unique().tolist()))
        row = {"sample_id": sid, "pair_id": str(stage.pair_id or sid),
               "visual_sha256": value_sha256(stage.visual_tokens), "modality": list(modality)}
        rows.append(row)
        strata[(sid.split("::", 1)[0], modality)].append(index)
    result = {}
    for indices in strata.values():
        ordered = sorted(indices, key=lambda i: rows[i]["sample_id"])
        allowed = {i: [j for j in ordered if rows[i]["pair_id"] != rows[j]["pair_id"]
                       and rows[i]["visual_sha256"] != rows[j]["visual_sha256"]] for i in ordered}
        owners = {}

        def match(index, visited):
            for donor in allowed[index]:
                if donor in visited:
                    continue
                visited.add(donor)
                if donor not in owners or match(owners[donor], visited):
                    owners[donor] = index
                    return True
            return False

        if not all(match(index, set()) for index in ordered):
            raise ValueError("no different-pair, different-content donor bijection in stratum")
        result.update({target: donor for donor, target in owners.items()})
    return [{**rows[i], "donor_index": result[i], "donor_id": rows[result[i]]["sample_id"],
             "donor_visual_sha256": rows[result[i]]["visual_sha256"]} for i in range(len(samples))]


def validate(config):
    if config.get("schema") != "agrimoe.visual_path.v1" or config.get("budget") != BUDGET:
        raise ValueError("fixed visual-path budget required")
    if config.get("scope") != {"development_only": True, "previously_consumed": True,
                              "formal_test_used": False, "native_references_read": False, "promote": False}:
        raise ValueError("development-only scope required")
    resource = config["resource"]
    source.normalize_gpu_uuid(resource["gpu_uuid"])
    if resource["min_free_bytes"] < 30000 * 1024 * 1024 or resource["require_no_compute_apps"] is not True:
        raise ValueError("resource floor/no-compute contract required")
    if not Path(config["output_dir"]).is_absolute(): raise ValueError("absolute output path required")
    prior = json.loads(contracts.checked(config["contract_registration"]).read_text())
    paths, old = contracts.validate(prior)
    for spec in config["code"].values(): contracts.checked(spec)
    return prior, paths, old


def prepare(config):
    prior, _, old = validate(config)
    _, samples = source._load_selection(old)
    if len(samples) != 256 or contracts.identity(samples) != prior["cohort_id_sha256"]:
        raise ValueError("frozen development cohort differs")
    donors = build_donors(samples)
    out = Path(config["output_dir"])
    out.mkdir(exist_ok=False)
    source._write_json(out / "registration.json", config)
    source._write_json(out / "prepare.json", {"cohort_id_sha256": contracts.identity(samples),
                                           "sample_count": len(samples), "donors": donors})
    print("PREPARE_PASS", len(samples), "donors", len(donors), flush=True)


def statistics(values):
    data = torch.tensor(values, dtype=torch.float64)
    if not len(data) or not bool(torch.isfinite(data).all()):
        raise ValueError("empty/nonfinite diagnostic values")
    return {"mean": float(data.mean()), "median": float(data.median()),
            "min": float(data.min()), "max": float(data.max())}


def summarize(probes):
    from scripts.agrimoe_visual_path_probes_v1 import tensor_distance, js_divergence

    result = {}
    for arm in ARMS[1:]:
        before, after = probes["correct"], probes[arm]
        stages = {}
        for stage in ("input_visual", "projector", "query_tokens", "projected_queries", "decoder_prefix"):
            distances = [tensor_distance(a[stage], b[stage]) for a, b in zip(before["means"], after["means"])]
            stages[stage] = {key: statistics([d[key] for d in distances]) for key in ("rel_l2", "cosine")}
        # Query/prefix slots retain structure, unlike variable-sized image token payloads.
        slots = {}
        for stage in ("query_tokens", "projected_queries", "decoder_prefix"):
            distances = [tensor_distance(a[stage], b[stage]) for a, b in zip(before["features"], after["features"])]
            slots[stage] = {key: statistics([d[key] for d in distances]) for key in ("rel_l2", "cosine")}
        js = [js_divergence(a, b) for a, b in zip(before["logprobs"], after["logprobs"])]
        result[arm] = {"stage_mean_distances": stages, "slot_distances": slots,
                       "unprocessed_next_token_js_nats": statistics(js),
                       "unprocessed_next_token_argmax_change_count": int((before["logprobs"].argmax(-1) != after["logprobs"].argmax(-1)).sum())}
    return result


def run(config):
    prior, paths, old = validate(config)
    out = Path(config["output_dir"])
    if json.loads((out / "registration.json").read_text()) != config:
        raise ValueError("registration changed")
    source.check_gpu_resource(config["resource"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["resource"]["gpu_uuid"]:
        raise ValueError("registered UUID isolation required")
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    if torch.cuda.device_count() != 1 or normalized_uuid(torch.cuda.get_device_properties(0).uuid) != config["resource"]["gpu_uuid"]:
        raise ValueError("actual CUDA UUID differs")
    _, samples = source._load_selection(old)
    prepared = json.loads((out / "prepare.json").read_text())
    if contracts.identity(samples) != prepared["cohort_id_sha256"] or build_donors(samples) != prepared["donors"]:
        raise ValueError("cohort/donors changed")
    if len(samples) != BUDGET["sample_count"]: raise ValueError("sample count differs")
    protected = source.protected_assets(old)
    source._write_json(out / "protected_assets_before.json", protected)
    source.check_gpu_resource(config["resource"])
    with (out / "run_started.lock").open("x") as lock:
        json.dump({"pid": os.getpid(), "arms": ARMS, "optimizer_updates": 0}, lock)
    torch.cuda.set_per_process_memory_fraction(.70, 0)
    source._write_json(out / "pipeline_status.json", {"phase": "BUILD_MODEL", "optimizer_updates": 0})
    from scripts.run_agrimoe_track_b import build_model, seed_everything
    from scripts.tune_agrimoe_public_routes_dev import _load_parent_and_restore, _replace_route_config
    from scripts.evaluate_agrimoe_canonical_contract_dev import set_eval_capacity_factor
    from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
    from scripts.agrimoe_visual_path_probes_v1 import probe_prefix
    from agrimoe.models.fusion.projector_masked_v1 import install_mask_safe_projector
    from agrimoe.models.language.qwen_candidate_padding_v1 import install_candidate_padding_fix
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator

    seed_everything(old["seed"])
    vocabulary = ConceptVocabulary.load(contracts.checked(old["inputs"]["vocabulary"]))
    model = build_model(argparse.Namespace(qwen_model=Path(old["qwen"]["path"]),
                        query_config=contracts.checked(old["inputs"]["query_config"]),
                        moe_config=contracts.checked(old["inputs"]["moe_config"])), vocabulary, torch.device("cuda:0"))
    _load_parent_and_restore(model, torch.load(contracts.checked(old["inputs"]["parent"]), map_location="cpu", weights_only=False))
    checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False)["trainable_model"]
    contracts.validate_checkpoint_keys(checkpoint, json.loads(paths["optimizer_audit"].read_text()))
    state = model.state_dict()
    if any(k not in state or state[k].shape != v.shape or state[k].dtype != v.dtype for k, v in checkpoint.items()):
        raise ValueError("checkpoint schema differs")
    model.load_state_dict(checkpoint, strict=False)
    if any(not torch.equal(model.state_dict()[k].cpu(), v) for k, v in checkpoint.items()):
        raise ValueError("checkpoint restore differs")
    del state, checkpoint
    _replace_route_config(model, public=False)
    set_eval_capacity_factor(model, "token_moe")
    model.auxiliary_weight = 0.
    install_generation_repair(model)
    install_mask_safe_projector(model.stage2_model.query_model.visual_projector)
    install_candidate_padding_fix(model)
    model.eval().requires_grad_(False)
    collator = VisionLanguageCollator(vocabulary)
    # Replacing references also prevents the collator from copying real answers to inference batches.
    base = [sanitize_sample(replace(s, answer="__INFERENCE_ONLY__"), format_question=True) for s in samples]
    probes = {}
    for arm in ARMS:
        seed_everything(old["seed"])
        rows, features, means, rms, stats, logprobs = [], [], [], [], [], []
        transformed = [transform_stage2_sample(s, arm, source=base[prepared["donors"][i]["donor_index"]] if arm == "wrong_visual" else None)
                       for i, s in enumerate(base)]
        with torch.no_grad():
            for offset in range(0, len(base), 2):
                subset = transformed[offset:offset + 2]
                batch = collator(subset).to("cuda:0")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    probe = probe_prefix(model, batch)
                    generated = model.generate(batch, max_new_tokens=96, min_new_tokens=2)
                if len(generated) != len(subset) or len(probe["features"]) != len(subset):
                    raise ValueError("probe/generation count differs")
                rows.extend({"sample_id": source._sample_id(s), "task": source._task_key(s), "prediction": str(p)} for s, p in zip(subset, generated))
                features.extend({k: v for k, v in row.items() if k not in ("input_visual", "projector")} for row in probe["features"])
                means.extend(probe["means"])
                rms.extend(probe["rms"])
                stats.extend(probe["prefix_stats"])
                logprobs.append(probe["logprobs"])
                source._write_json(out / "pipeline_status.json", {"phase": "PREDICT_AND_PROBE", "arm": arm,
                                                                "completed": len(rows), "total": len(base), "optimizer_updates": 0})
                if len(rows) % 32 == 0: print(arm, len(rows), "/", len(base), flush=True)
        probes[arm] = {"features": features, "means": means, "rms": rms, "prefix_stats": stats, "logprobs": torch.cat(logprobs)}
        source._write_json(out / f"{arm}.predictions.json", {"status": "SEALED", "ordered_id_hash": contracts.identity(samples), "rows": rows})
    torch.save(probes, out / "visual_path_probes.pt")
    source._write_json(out / "prediction_seal.json", {"sealed_before_scoring": True,
                       "registration_sha256": source.sha256_file(out / "registration.json"),
                       "artifacts": {n: source.sha256_file(out / n) for n in [*(f"{a}.predictions.json" for a in ARMS), "visual_path_probes.pt"]}})
    # References are used only after every arm and diagnostic tensor is jointly sealed.
    scored = {arm: source._score_seal(out / f"{arm}.predictions.json", samples) for arm in ARMS}
    for arm, rows in scored.items(): source._write_json(out / f"{arm}.scored.json", rows)
    sensitivity = summarize(probes)
    metrics = {arm: contracts.metrics(rows) for arm, rows in scored.items()}
    comparisons = {f"correct_minus_{arm}": contracts.compare(scored[arm], scored["correct"]) for arm in ARMS[1:]}
    baseline = json.loads(paths["baseline_predictions"].read_text())["rows"]
    reproduced = [{k: r[k] for k in ("sample_id", "task", "prediction")} for r in scored["correct"]] == baseline
    if not reproduced: raise ValueError("frozen correct generation baseline did not reproduce")
    if source.protected_assets(old) != protected: raise ValueError("protected assets changed")
    source._write_json(out / "protected_assets_verified.json", protected)
    result = {"status": "COMPLETE", "scope": config["scope"], "optimizer_updates": 0, "sample_count": len(samples),
              "metrics": metrics, "comparisons": comparisons, "sensitivity": sensitivity,
              "prefix_stats": {arm: {key: statistics([r[key] for r in probes[arm]["prefix_stats"]])
                                     for key in probes[arm]["prefix_stats"][0]} for arm in ARMS},
              "stage_rms": {arm: {key: statistics([r[key] for r in probes[arm]["rms"]])
                                   for key in probes[arm]["rms"][0]} for arm in ARMS},
              "baseline_predictions_reproduced": reproduced,
              "next_token_distribution_scope": "Unprocessed LM logits, not RequireAlphanumericFirstToken-processed greedy probabilities",
              "interpretation": "Finite nonzero sensitivity is not evidence of useful visual grounding; no independent confirmation or SOTA claim.",
              "next_step": "REGISTER_SINGLE_FACTOR_TRAINING_ONLY_AFTER_REVIEW_OF_PATH_AND_PAIRED_METRICS"}
    source._write_json(out / "result.json", result)
    source._write_json(out / "pipeline_status.json", {"phase": "COMPLETE", "optimizer_updates": 0})
    print(json.dumps({"status": "COMPLETE", "metrics": metrics, "comparisons": comparisons}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    try:
        (prepare if args.mode == "prepare" else run)(config)
    except Exception as error:
        out = Path(config["output_dir"])
        if out.exists(): source._write_json(out / "failure.json", {"phase": "FAILED", "error_type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__": main()
