"""Frozen development metrics for opt-in contract repairs; zero training."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from scripts import tune_agrimoe_regularizer_lifecycle_v1 as source

ROOT = Path(__file__).resolve().parents[1]
BUDGET = {"micro_batch_size": 2, "greedy_max_new_tokens": 96, "greedy_min_new_tokens": 2,
          "eval_capacity_factor": 2.0, "bootstrap_repeats": 2000, "bootstrap_seed": 20261013}


def validate_checkpoint_keys(checkpoint, audit):
    expected = {name for names in audit["trainable_names"].values() for name in names}
    if set(checkpoint) != expected:
        raise ValueError("checkpoint parameter set differs from training audit")


def checked(spec):
    return source._path(spec, "registered artifact")[0]


def identity(samples):
    return source.ordered_id_hash(samples, source._sample_id)


def eligible(samples, tokenizer):
    # Selection uses public candidate contracts, never answers or model scores.
    return [i for i, s in enumerate(samples) if s.answer_mode == "choice" and len(s.valid_letters) >= 2
            and all(len(tokenizer.encode(letter, add_special_tokens=False)) == 1 for letter in s.valid_letters)]


def metrics(rows):
    from agrimoe.trainers.vision_language_trainer import answer_token_f1, normalized_exact_match
    groups = {}
    for row in rows:
        values = groups.setdefault(row["task"], [])
        values.append((answer_token_f1(row["prediction"], row["reference"]), normalized_exact_match(row["prediction"], row["reference"])))
    if not groups: raise ValueError("empty score cohort")
    n = sum(map(len, groups.values()))
    return {"count": n,
            "micro_token_f1": sum(v[0] for g in groups.values() for v in g) / n,
            "micro_exact_match": sum(v[1] for g in groups.values() for v in g) / n,
            "macro_dataset_task_token_f1": sum(sum(v[0] for v in g) / len(g) for g in groups.values()) / len(groups),
            "macro_dataset_task_exact_match": sum(sum(v[1] for v in g) / len(g) for g in groups.values()) / len(groups)}


def compare(before, after):
    if [r["sample_id"] for r in before] != [r["sample_id"] for r in after]: raise ValueError("unpaired cohort")
    if any(a["task"] != b["task"] or a["reference"] != b["reference"] for a, b in zip(before, after)):
        raise ValueError("paired task/reference differs")
    from agrimoe.trainers.vision_language_trainer import answer_token_f1
    paired = [{"task": a["task"], "original_f1": answer_token_f1(a["prediction"], a["reference"]),
               "fixed_f1": answer_token_f1(b["prediction"], b["reference"])} for a, b in zip(before, after)]
    return {"before": metrics(before), "after": metrics(after),
            "paired_macro_token_f1": source.paired_macro_token_f1(paired, repeats=2000, seed=20261013),
            "changed_predictions": sum(a["prediction"] != b["prediction"] for a, b in zip(before, after))}


def validate(config):
    if config["schema"] != "agrimoe.contract_repairs.metrics.v1" or config["optimizer_updates"] != 0:
        raise ValueError("zero-training contract required")
    if config.get("budget") != BUDGET or config.get("promote") is not False:
        raise ValueError("fixed budget and development-only contract required")
    if config.get("empty_choice_policy", "stop") not in ("stop", "report_not_applicable"):
        raise ValueError("invalid empty choice policy")
    paths = {name: checked(spec) for name, spec in config["artifacts"].items()}
    old = json.loads(paths["source_registration"].read_text())
    source.validate_config(old)
    baseline = json.loads(paths["baseline_seal"].read_text())
    relative = "fixed/predictions.json"
    if baseline["artifacts"][relative] != config["artifacts"]["baseline_predictions"]["sha256"]:
        raise ValueError("baseline prediction seal differs")
    if baseline["artifacts"]["fixed/checkpoint_final.pt"] != config["artifacts"]["checkpoint"]["sha256"]:
        raise ValueError("baseline checkpoint seal differs")
    for spec in config["code"].values(): checked(spec)
    return paths, old


def prepare(config):
    paths, old = validate(config)
    _, samples = source._load_selection(old)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(old["qwen"]["path"], local_files_only=True)
    indices = eligible(samples, tokenizer)
    if len(samples) != 256: raise ValueError("expected 256 development samples")
    if not indices and config.get("empty_choice_policy", "stop") != "report_not_applicable":
        raise ValueError("no eligible choice samples")
    if identity(samples) != config["cohort_id_sha256"]: raise ValueError("cohort differs")
    out = Path(config["output_dir"]); out.mkdir(exist_ok=False)
    source._write_json(out / "registration.json", config)
    source._write_json(out / "prepare.json", {"choice_indices": indices, "choice_ids": [source._sample_id(samples[i]) for i in indices],
                                           "cohort_id_sha256": identity(samples), "registration_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()})
    print("PREPARE_PASS", len(samples), "choice", len(indices), flush=True)


def candidate_predictions(model, samples, collator, path):
    from scripts.agrimoe_development_repair import sanitize_sample
    rows = []; prefix_lengths = []
    with torch.no_grad():
        for offset in range(0, len(samples), 2):
            subset = [sanitize_sample(s, format_question=True) for s in samples[offset:offset + 2]]
            batch = collator(subset).to("cuda:0")
            captured = []
            def capture(_module, _args, kwargs):
                captured.extend(kwargs["attention_mask"].sum(1).cpu().tolist())
            hook = model.language_model.register_forward_pre_hook(capture, with_kwargs=True)
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    scores = model.score_candidate_first_tokens(batch, tuple(tuple(s.valid_letters) for s in subset))
            finally: hook.remove()
            prefix_lengths.extend(captured)
            if len(scores) != len(subset): raise ValueError("candidate batch count differs")
            for s, values in zip(subset, scores):
                if len(values) != len(s.valid_letters): raise ValueError("candidate score count differs")
                if not bool(torch.isfinite(torch.tensor(values)).all()): raise ValueError("nonfinite scores")
                choice = max(range(len(values)), key=lambda i: values[i])
                rows.append({"sample_id": source._sample_id(s), "task": source._task_key(s),
                             "prediction": s.valid_letters[choice], "scores": values})
    source._write_json(path, {"status": "SEALED", "rows": rows, "ordered_id_hash": source.ordered_id_hash(rows, lambda r:r["sample_id"]), "prefix_lengths": prefix_lengths})


def run(config):
    paths, old = validate(config)
    out = Path(config["output_dir"])
    if json.loads((out / "registration.json").read_text()) != config: raise ValueError("registration changed")
    source.check_gpu_resource(config["resource"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["resource"]["gpu_uuid"]: raise ValueError("UUID isolation required")
    _, samples = source._load_selection(old)
    if identity(samples) != config["cohort_id_sha256"]: raise ValueError("cohort identity differs")
    before_assets = source.protected_assets(old)
    source.check_gpu_resource(config["resource"])
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    if torch.cuda.device_count() != 1 or normalized_uuid(torch.cuda.get_device_properties(0).uuid) != config["resource"]["gpu_uuid"]:
        raise ValueError("actual CUDA UUID differs")
    torch.cuda.set_per_process_memory_fraction(.70, 0)
    source.acquire_run_lock(out)
    source._write_json(out / "pipeline_status.json", {"phase":"BUILD_MODEL", "pid":os.getpid(), "optimizer_updates":0})
    from scripts.run_agrimoe_track_b import build_model, seed_everything
    from scripts.tune_agrimoe_public_routes_dev import _load_parent_and_restore, _replace_route_config
    from scripts.evaluate_agrimoe_canonical_contract_dev import set_eval_capacity_factor
    from scripts.agrimoe_development_repair import install_generation_repair
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    seed_everything(old["seed"])
    vocabulary = ConceptVocabulary.load(checked(old["inputs"]["vocabulary"]))
    model = build_model(argparse.Namespace(qwen_model=Path(old["qwen"]["path"]), query_config=checked(old["inputs"]["query_config"]),
                                          moe_config=checked(old["inputs"]["moe_config"])), vocabulary, torch.device("cuda:0"))
    _load_parent_and_restore(model, torch.load(checked(old["inputs"]["parent"]), map_location="cpu", weights_only=False))
    checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False)["trainable_model"]
    validate_checkpoint_keys(checkpoint, json.loads(paths["optimizer_audit"].read_text()))
    state = model.state_dict()
    if any(k not in state or state[k].shape != v.shape or state[k].dtype != v.dtype for k,v in checkpoint.items()): raise ValueError("checkpoint schema differs")
    model.load_state_dict(checkpoint, strict=False)
    if any(not torch.equal(model.state_dict()[k].cpu(),v) for k,v in checkpoint.items()): raise ValueError("checkpoint restore differs")
    del checkpoint, state
    _replace_route_config(model, public=False); set_eval_capacity_factor(model, "token_moe")
    model.auxiliary_weight = 0.; install_generation_repair(model); model.eval(); model.requires_grad_(False)
    indices = eligible(samples, model.tokenizer)
    if indices != json.loads((out / "prepare.json").read_text())["choice_indices"]: raise ValueError("choice selection changed")
    choices = [samples[i] for i in indices]
    collator = VisionLanguageCollator(vocabulary)
    candidate_predictions(model, choices, collator, out / "candidate_before.json")
    from agrimoe.models.fusion.projector_masked_v1 import install_mask_safe_projector
    install_mask_safe_projector(model.stage2_model.query_model.visual_projector)
    candidate_predictions(model, choices, collator, out / "candidate_projector_only.json")
    from agrimoe.models.language.qwen_candidate_padding_v1 import install_candidate_padding_fix
    install_candidate_padding_fix(model)
    candidate_predictions(model, choices, collator, out / "candidate_after.json")
    source._write_json(out / "pipeline_status.json", {"phase":"GREEDY_AFTER", "pid":os.getpid(), "optimizer_updates":0})
    source._generate_seal(model, samples, collator, torch.device("cuda:0"), out / "greedy_after.json")
    # Reuse only the hash-bound frozen predictions matching this checkpoint/cohort.
    source._write_json(out / "greedy_before.json", json.loads(paths["baseline_predictions"].read_text()))
    names = ("candidate_before.json", "candidate_projector_only.json", "candidate_after.json", "greedy_before.json", "greedy_after.json")
    source._write_json(out / "prediction_seal.json", {"artifacts":{n:source.sha256_file(out/n) for n in names}, "sealed_before_scoring":True,
                                                  "registration_sha256": source.sha256_file(out / "registration.json")})
    scores = {n:source._score_seal(out/n, choices if n.startswith("candidate") else samples) for n in names}
    for n, rows in scores.items(): source._write_json(out / n.replace(".json", ".scored.json"),rows)
    result = {"schema":"agrimoe.contract_repairs.result.v1", "optimizer_updates":0, "cohort_count":len(samples), "choice_count":len(choices),
              "greedy":compare(scores["greedy_before.json"],scores["greedy_after.json"]),
              "projector_candidate":compare(scores["candidate_before.json"],scores["candidate_projector_only.json"]) if choices else None,
              "combined_candidate":compare(scores["candidate_before.json"],scores["candidate_after.json"]) if choices else None,
              "candidate_after_projector":compare(scores["candidate_projector_only.json"],scores["candidate_after.json"]) if choices else None,
              "candidate_status":"SCORED" if choices else "NOT_APPLICABLE_NO_PUBLIC_CHOICE_CONTRACT",
              "promote":False, "scope":"Previously consumed Development; candidate scoring and greedy are separate estimands."}
    if source.protected_assets(old) != before_assets: raise ValueError("protected assets changed")
    source._write_json(out / "protected_assets_verified.json",before_assets)
    source._write_json(out / "result.json",result)
    source._write_json(out / "pipeline_status.json", {"phase":"COMPLETE", "pid":os.getpid(), "optimizer_updates":0})
    print(json.dumps(result,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True); parser.add_argument("--mode",choices=("prepare","run"),required=True)
    args=parser.parse_args(); config=json.loads(args.config.read_text())
    try:
        (prepare if args.mode=="prepare" else run)(config)
    except Exception as error:
        out = Path(config["output_dir"])
        if args.mode == "run" and out.exists():
            source._write_json(out / "failure.json", {"phase": "FAILED", "error_type": type(error).__name__,
                                                      "message": str(error), "optimizer_updates": 0})
        raise


if __name__ == "__main__": main()
