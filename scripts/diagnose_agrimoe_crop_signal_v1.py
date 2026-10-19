"""Train-only fixed-bank feature/crop-token localization; no parameter updates."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts import validate_agrimoe_task_isolation_shared_v1 as shared
from scripts import audit_agrimoe_connector_alignment_v1 as cpu
from scripts import agrimoe_plant_answer_pack_v1 as science
from scripts import agrimoe_crop_signal_metrics_v1 as metrics
from scripts.agrimoe_development_repair import sanitize_sample
from scripts.agrimoe_visual_path_probes_v1 import probe_prefix, STAGES, tensor_distance
from scripts.diagnose_agrimoe_visual_dependence import transform_stage2_sample

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("correct", "zero_visual", "wrong_visual")
BANKS = ("parent", "plant_ce")
BUDGET = {"optimizer_updates": 0, "backward_calls": 0, "train_count": 64, "probe_count": 16,
          "banks": 2, "conditions": 3, "candidates_per_source": 8,
          "feature_next_token_sample_forwards": 224,
          "candidate_teacher_forced_sample_forwards": 768,
          "stage2_sample_forwards": 416, "fresh_generations": 96,
          "micro_batch_size": 2, "max_new_tokens": 96, "min_new_tokens": 2,
          "automatic_retry": False}
write, read, require = shared.write, shared.read, shared.require


def snapshot(config):
    require(config["schema"] == "agrimoe.crop_signal.v1" and config["budget"] == BUDGET, "contract differs")
    require(config["scope"] == {"train_only": True, "probe_not_independent": True,
            "development_used": False, "formal_test_used": False, "native_references_read": False,
            "promote": False}, "scope differs")
    shared.validate_resource_contract(config)
    live_config = read(cpu.checked(config["parent_live_registration"]))
    previous, context = shared.snapshot(live_config)
    frozen = dict(previous["inputs"])

    def collect(value):
        if isinstance(value, dict):
            if {"path", "sha256"} <= value.keys():
                p = cpu.checked(value).resolve()
                frozen[str(p)] = value["sha256"]
            else:
                for v in value.values(): collect(v)
        elif isinstance(value, list):
            for v in value: collect(v)

    collect(config)
    require(read(cpu.checked(config["source_audit"]))["status"] == "AUDIT_PASS", "source unaudited")
    require(read(cpu.checked(config["source_result"]))["status"] == "COMPLETE", "source incomplete")
    source_out = cpu.checked(config["source_result"]).parent
    require(cpu.checked(config["source_pack"]).parent == source_out, "source pack differs")
    require(config["banks"]["parent"] == previous["banks"]["parent"], "parent bank differs")
    require(cpu.checked(config["banks"]["plant_ce"]) == source_out / "plant_ce/checkpoint_final.pt", "CE bank differs")
    for name, digest in read(source_out / "prediction_seal.json")["artifacts"].items():
        p = cpu.checked({"path": str(source_out / name), "sha256": digest}).resolve()
        frozen[str(p)] = digest
    for asset in shared.source.protected_assets(context[1]):
        p = cpu.checked(asset).resolve()
        frozen[str(p)] = asset["sha256"]
    out = Path(config["output_dir"])
    require(out.is_absolute() and out.resolve() != source_out.resolve(), "separate output required")
    return {"config": config, "runtime": shared.runtime_manifest(), "inputs": frozen}, context


def candidates_from_pack(pack):
    metadata = pack["metadata"]
    result = {}
    for source in science.SOURCES:
        choices = []
        for entity in metadata["selected_entities"][source]:
            rows = [r for r in metadata["train"] if r["source"] == source and r["entity"] == entity]
            answers = {r["answer"] for r in rows}
            require(len(rows) == 4 and len(answers) == 1, "candidate raw answer not unique")
            choices.append({"entity": entity, "answer": next(iter(answers))})
        result[source] = choices
    return result


def prepare(config):
    prepared, _ = snapshot(config)
    pack = torch.load(cpu.checked(config["source_pack"]), map_location="cpu", weights_only=False)
    require(len(pack["train"]) == 64 and len(pack["probe"]) == 16, "pack count differs")
    require(pack["metadata"]["selection"] == science.SELECTION, "pack selection differs")
    prepared["candidates"] = candidates_from_pack(pack)
    prepared["metadata"] = pack["metadata"]
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=False)
    write(out / "registration.json", config)
    write(out / "prepare.json", prepared)
    write(out / "pipeline_status.json", {"phase": "PREPARED", "optimizer_updates": 0})


def blind(samples):
    return [sanitize_sample(replace(s, answer="__INFERENCE_ONLY__"), format_question=True) for s in samples]


def token_contract(tokenizer, answer, entity, maximum):
    encoded = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=True, max_length=maximum)
    ids = list(encoded["input_ids"])
    require(ids == tokenizer.encode(answer, add_special_tokens=False, truncation=True, max_length=maximum),
            "offset tokenizer differs from training IDs")
    crop = metrics.crop_token_indices(answer, entity, encoded["offset_mapping"])
    return {"input_ids": ids, "crop_indices": crop, "offsets": encoded["offset_mapping"]}


def token_losses(logits, labels, contracts, eos_id):
    require(logits.shape[:2] == labels.shape, "logit/label shape differs")
    shifted = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), labels[:, 1:],
                              ignore_index=-100, reduction="none")
    rows = []
    for i, contract in enumerate(contracts):
        positions = torch.nonzero(labels[i] != -100).flatten()
        require(bool((positions > 0).all()), "missing causal prefix")
        actual_ids = labels[i, positions].tolist()
        require(actual_ids == contract["input_ids"] + [eos_id], "packed answer IDs/truncation differs")
        values = shifted[i, positions - 1].detach().float().cpu()
        require(bool(torch.isfinite(values).all()), "nonfinite token loss")
        crop = contract["crop_indices"]
        others = [j for j in range(len(values)) if j not in crop]
        rows.append({"whole_nll": float(values.mean()), "crop_nll": float(values[crop].mean()),
                     "other_nll": float(values[others].mean()), "token_ids": actual_ids,
                     "token_nll": values.tolist(), "crop_indices": crop,
                     "other_includes_eos": True})
    return rows


def score_candidates(model, batch, records, candidates):
    predictions = model.stage2_model(batch.stage2)["predictions"]
    visual, mask = model._prepare_visual_prefix(predictions)
    rows = [{"sample_id": r["sample_id"], "source": r["source"], "entity": r["entity"],
             "candidate_entities": [c["entity"] for c in candidates[r["source"]]],
             "whole_nll": [], "crop_nll": [], "other_nll": [], "candidate_trace": []} for r in records]
    for column in range(8):
        choices = [candidates[r["source"]][column] for r in records]
        answers = tuple(c["answer"] for c in choices)
        contracts = [token_contract(model.tokenizer, c["answer"], c["entity"], model.max_answer_tokens) for c in choices]
        inputs, attention, labels = model._language_inputs(visual, mask, batch.questions, answers)
        with model.moe_controller.route(batch.stage2, predictions["pooled_query"],
                decoder_visual_summary=model._decoder_visual_summary(batch, predictions),
                decoder_expert_features=model._decoder_expert_features(batch, predictions)):
            output = model.language_model(inputs_embeds=inputs, attention_mask=attention, use_cache=False)
        losses = token_losses(output.logits, labels, contracts, model.tokenizer.eos_token_id)
        for row, choice, trace in zip(rows, choices, losses):
            for name in ("whole_nll", "crop_nll", "other_nll"): row[name].append(trace[name])
            row["candidate_trace"].append({"entity": choice["entity"], "answer": choice["answer"], **trace})
    return rows


def feature_forward(model, batch):
    probe = probe_prefix(model, batch)
    # Stage means are deliberately fixed-width; this is a simple readout, not all information.
    return {"means": probe["means"], "prefix_stats": probe["prefix_stats"],
            "next_token_argmax": probe["logprobs"].argmax(dim=-1).tolist()}


def condition_samples(pack, condition):
    donors = {science.sample_id(s): s for s in pack["train"]}
    return [transform_stage2_sample(s, condition, source=donors[r["negative_donor_id"]])
            for s, r in zip(pack["probe"], pack["metadata"]["probe"])]


def describe(features, scores, generated, prepared):
    from scripts.audit_agrimoe_connector_alignment_v1 import answer_token_f1, normalized_exact_match
    summary = {"banks": {}, "chance_rank_accuracy": .125, "optimizer_updates": 0,
               "scope": "Train-only diagnostic; probe not independent; no promotion"}
    meta = prepared["metadata"]
    for bank in BANKS:
        result = {"conditions": {}, "feature_readout": {}, "visual_distances": {}}
        train = features[bank + "_train_correct"]["means"]
        for condition in CONDITIONS:
            key = bank + "_" + condition
            rows = scores[key]
            raw = generated[key]
            result["conditions"][condition] = {"ranking": metrics.rank_summary(rows),
                "free_em": sum(normalized_exact_match(r["prediction"], m["answer"]) for r, m in zip(raw, meta["probe"])) / 16,
                "free_f1": sum(answer_token_f1(r["prediction"], m["answer"]) for r, m in zip(raw, meta["probe"])) / 16,
                "target_mean_losses": {name: sum(r[name][r["candidate_entities"].index(r["entity"])] for r in rows) / 16
                                       for name in ("whole_nll", "crop_nll", "other_nll")}}
        for stage in STAGES:
            a = torch.stack([f[stage] for f in train])
            b = torch.stack([f[stage] for f in features[bank + "_correct"]["means"]])
            result["feature_readout"][stage] = metrics.centroid_accuracy(a, meta["train"], b, meta["probe"])
        for condition in CONDITIONS[1:]:
            result["visual_distances"][condition] = {
                stage: sum(tensor_distance(a[stage], b[stage])["rel_l2"] for a, b in
                           zip(features[bank + "_correct"]["means"], features[bank + "_" + condition]["means"])) / 16
                for stage in STAGES}
        summary["banks"][bank] = result
    return summary


def run(config):
    out = Path(config["output_dir"])
    require(not any((out / n).exists() for n in ("run_started.lock", "failure.json", "result.json")), "already attempted")
    prepared = read(out / "prepare.json")
    current, (paths, old, _) = snapshot(config)
    require(all(prepared[k] == v for k, v in current.items()), "prepared runtime/input changed")
    shared.resource_guard(config)
    write(out / "run_started.lock", {"pid": os.getpid()})
    try:
        from scripts.diagnose_agrimoe_supervision import normalized_uuid
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one CUDA device required")
        require(normalized_uuid(torch.cuda.get_device_properties(0).uuid) == config["resource"]["gpu_uuid"], "CUDA UUID differs")
        shared.apply_allocator_cap(config)
        pack = torch.load(cpu.checked(config["source_pack"]), map_location="cpu", weights_only=False)
        require(pack["metadata"] == prepared["metadata"], "pack metadata changed")
        model, _, collator = shared.build(paths, old, {**config["banks"], "adapted": config["banks"]["plant_ce"]})
        model.eval().requires_grad_(False)
        require(model.tokenizer.is_fast, "offset tokenizer required")
        # Validate every candidate token span before the first diagnostic forward.
        contracts = {source: [token_contract(model.tokenizer, c["answer"], c["entity"], model.max_answer_tokens)
                              for c in choices] for source, choices in prepared["candidates"].items()}
        write(out / "token_contracts.json", contracts)
        features, scores, generations = {}, {}, {}
        before = {}
        for bank in BANKS:
            weights = cpu.load_small_checkpoint(cpu.checked(config["banks"][bank]))["trainable_model"]
            model.load_state_dict(weights, strict=False)
            require(all(torch.equal(model.state_dict()[k].cpu(), v) for k, v in weights.items()), "bank restore differs")
            before[bank] = cpu.tensor_fingerprint(model.state_dict(), list(model.state_dict()))
            for split, condition in (("train", "correct"),) + tuple(("probe", c) for c in CONDITIONS):
                key = bank + ("_train_correct" if split == "train" else "_" + condition)
                samples = pack["train"] if split == "train" else condition_samples(pack, condition)
                means, stats, argmax, score_rows, raw = [], [], [], [], []
                for offset in range(0, len(samples), 2):
                    subset = samples[offset:offset + 2]
                    batch = collator(blind(subset)).to("cuda:0")
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        result = feature_forward(model, batch)
                        means.extend(result["means"]); stats.extend(result["prefix_stats"]); argmax.extend(result["next_token_argmax"])
                        if split == "probe":
                            score_rows.extend(score_candidates(model, batch, prepared["metadata"]["probe"][offset:offset + 2], prepared["candidates"]))
                            predictions = model.generate(batch, max_new_tokens=96, min_new_tokens=2)
                            require(len(predictions) == 2, "generation count differs")
                            raw.extend({"sample_id": science.sample_id(s), "prediction": str(p)} for s, p in zip(subset, predictions))
                    shared.source._write_json(out / "pipeline_status.json", {"phase": "DIAGNOSE", "key": key,
                                             "samples_completed": offset + 2, "optimizer_updates": 0})
                features[key] = {"means": means, "prefix_stats": stats, "next_token_argmax": argmax}
                if split == "probe": scores[key], generations[key] = score_rows, raw
                print(key, len(samples), "samples done", flush=True)
            require(before[bank] == cpu.tensor_fingerprint(model.state_dict(), list(model.state_dict())), "state changed during inference")
        torch.save(features, out / "features.pt")
        write(out / "candidate_scores.json", scores)
        write(out / "generations.json", generations)
        write(out / "state_audit.json", {"bank_fingerprints": before, "unchanged": True, "optimizer_updates": 0})
        artifacts = ("registration.json", "prepare.json", "token_contracts.json", "features.pt",
                     "candidate_scores.json", "generations.json", "state_audit.json")
        write(out / "diagnostic_seal.json", {"sealed_before_summary": True,
             "artifacts": {n: cpu.sha256_file(out / n) for n in artifacts}})
        result = {"status": "COMPLETE", "summary": describe(features, scores, generations, prepared),
                  "budget": BUDGET, "promote": False, "development_used": False,
                  "formal_test_used": False, "native_references_read": False,
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}
        source_out = cpu.checked(config["source_result"]).parent
        reproduced = {}
        for bank in BANKS:
            historical = read(source_out / (bank + "_diagnostic") / "raw.json")["rows"][64:]
            expected = [{"sample_id": row["sample_id"], "prediction": row["prediction"]} for row in historical]
            reproduced[bank] = generations[bank + "_correct"] == expected
        result["historical_probe_generation_reproduced"] = reproduced
        write(out / "result.json", result)
        (out / "exit_code.txt").write_text("0\n")
        shared.source._write_json(out / "pipeline_status.json", {"phase": "COMPLETE", "optimizer_updates": 0})
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    except BaseException as exc:
        write(out / "failure.json", {"error_type": type(exc).__name__, "message": str(exc), "automatic_retry": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else run)(read(args.config))


if __name__ == "__main__": main()
