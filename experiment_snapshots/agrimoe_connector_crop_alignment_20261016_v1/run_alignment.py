"""One-shot, parent-initialized connector crop-token alignment (Train only)."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from scripts import diagnose_agrimoe_crop_signal_v1 as base
from scripts import diagnose_agrimoe_crop_signal_v2 as v2
from scripts import tune_agrimoe_connector_alignment_v1 as connector
from scripts import validate_agrimoe_task_isolation_shared_v1 as shared
from scripts import audit_agrimoe_connector_alignment_v1 as cpu
from scripts.agrimoe_development_repair import sanitize_sample

require, read, write = shared.require, shared.read, shared.write
HERE = Path(__file__).resolve().parent
SCHEMA = "agrimoe.connector_crop_alignment.v1"
TRAINING = {"updates": 64, "micro_batch_size": 2, "gradient_accumulation": 4,
            "effective_batch_size": 8, "exposures": 512, "epochs": 8,
            "lr": 1e-4, "weight_decay": .01, "betas": [.9, .999], "eps": 1e-8,
            "clip": 1., "seed": 20261016, "capacity_factor": 2., "auxiliary_weight": 0.,
            "model_mode": "eval_with_grad", "objective": "sample_mean_crop_token_ce"}
BUDGET = {"optimizer_updates": 64, "backward_calls": 256,
          "train_count": 64, "probe_count": 16, "training_teacher_forced_sample_forwards": 512,
          "candidate_teacher_forced_sample_forwards": 1792, "fresh_generations": 96,
          "candidate_prefix_sample_forwards": 224, "max_stage2_sample_forwards": 832,
          "micro_batch_size": 2, "gradient_accumulation": 4, "effective_batch_size": 8,
          "max_new_tokens": 96, "min_new_tokens": 2, "automatic_retry": False}
GATE = {"train_crop_rank_ge": .75, "probe_crop_rank_gain_ge": .125,
        "correct_minus_zero_ge": .125, "correct_minus_wrong_ge": .125,
        "free_em_gain_ge": 0., "finite_required": True, "active_changed_required": True,
        "frozen_invariant_required": True, "exact_budget_required": True, "promote": False}
SCOPE = {"train_only": True, "probe_not_independent": True, "development_used": False,
         "formal_test_used": False, "native_references_read": False, "promote": False}


def crop_loss(logits, labels, contracts, eos_id):
    """Differentiable causal crop CE; normalize tokens within sample, then samples."""
    require(logits.shape[:2] == labels.shape and len(contracts) == labels.shape[0],
            "logit/label/contract shape differs")
    losses = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), labels[:, 1:],
                             ignore_index=-100, reduction="none")
    rows = []
    for index, contract in enumerate(contracts):
        positions = torch.nonzero(labels[index] != -100).flatten()
        require(bool((positions > 0).all()), "missing causal prefix")
        require(labels[index, positions].tolist() == contract["input_ids"] + [eos_id],
                "packed answer IDs/truncation differs")
        crop = contract["crop_indices"]
        require(bool(crop) and len(crop) == len(set(crop)) and
                all(isinstance(i, int) and 0 <= i < len(contract["input_ids"]) for i in crop),
                "invalid crop indices (EOS excluded)")
        rows.append(losses[index, positions[crop] - 1].mean())
    result = torch.stack(rows).mean()
    require(bool(torch.isfinite(result)), "nonfinite crop CE")
    return result


def crop_forward(model, batch, contracts, gradient_audit=None):
    predictions = model.stage2_model(batch.stage2)["predictions"]
    visual, mask = model._prepare_visual_prefix(predictions)
    inputs, attention, labels = model._language_inputs(visual, mask, batch.questions, batch.answers)
    if gradient_audit is not None:
        require(visual.requires_grad, "visual prefix detached")
        visual.retain_grad()
        gradient_audit["_prefix"] = visual
        gradient_audit["prefix_requires_grad"] = visual.requires_grad
        gradient_audit["inputs_requires_grad"] = inputs.requires_grad
    with model.moe_controller.route(batch.stage2, predictions["pooled_query"],
            decoder_visual_summary=model._decoder_visual_summary(batch, predictions),
            decoder_expert_features=model._decoder_expert_features(batch, predictions)):
        output = model.language_model(inputs_embeds=inputs, attention_mask=attention, use_cache=False)
    loss = crop_loss(output.logits, labels, contracts, model.tokenizer.eos_token_id)
    if gradient_audit is not None:
        gradient_audit["logits_requires_grad"] = output.logits.requires_grad
        gradient_audit["loss_requires_grad"] = loss.requires_grad
        require(all(gradient_audit[k] is True for k in ("prefix_requires_grad", "inputs_requires_grad",
                "logits_requires_grad", "loss_requires_grad")), "broken visual gradient chain")
    return loss


def atomic_metadata(name, value):
    require(name in {"history_partial.json", "pipeline_status.json"}, "only dynamic metadata may be replaced")
    temporary = HERE / (name + ".tmp")
    try:
        with temporary.open("x") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, HERE / name)
    finally:
        if temporary.exists():
            temporary.unlink()


def disable_language_checkpointing(model):
    model.language_model.gradient_checkpointing_disable()
    require(model.language_model.is_gradient_checkpointing is False,
            "language gradient checkpointing must be disabled for routed backward")


def first_backward_audit(model, names, gradient_audit):
    prefix = gradient_audit.pop("_prefix")
    require(prefix.grad is not None and bool(torch.isfinite(prefix.grad).all()), "missing/nonfinite prefix gradient")
    norm = float(prefix.grad.float().norm())
    require(math.isfinite(norm) and norm > 0., "nonfinite/zero prefix gradient")
    parameters = dict(model.named_parameters())
    language_none = all(p.grad is None for n, p in parameters.items() if n.startswith("language_model."))
    moe_none = all(parameters[n].grad is None for n in names["moe"])
    require(language_none and moe_none, "language/MoE gradient forbidden")
    gradient_audit.update({"prefix_gradient_finite": True, "prefix_gradient_norm": norm,
                          "language_gradients_none": language_none, "moe_gradients_none": moe_none})


def collect_specs(value, inputs):
    if isinstance(value, dict):
        if {"path", "sha256"} <= value.keys():
            path = cpu.checked(value).resolve()
            require(str(path) not in inputs or inputs[str(path)] == value["sha256"], "conflicting SHA")
            inputs[str(path)] = value["sha256"]
        else:
            for child in value.values():
                collect_specs(child, inputs)
    elif isinstance(value, list):
        for child in value:
            collect_specs(child, inputs)


def snapshot(config, config_path):
    require(config["schema"] == SCHEMA and config["budget"] == BUDGET and
            config["training"] == TRAINING and config["gate"] == GATE and config["scope"] == SCOPE,
            "alignment contract differs")
    require(Path(config["output_dir"]).is_absolute() and Path(config["output_dir"]).resolve() == HERE,
            "output must be runner directory")
    shared.validate_resource_contract(config)
    inputs = {}
    collect_specs(config, inputs)
    code_paths = {cpu.checked(spec).resolve() for spec in config["code"].values()}
    require(code_paths == {HERE / "run_alignment.py", HERE / "test_alignment.py"}, "local code binding differs")
    require(cpu.checked(config["protocol"]).resolve() == HERE / "protocol.md", "protocol binding differs")
    source = read(cpu.checked(config["source_registration"]))
    require(source["candidate_rule"] == v2.RULE, "v2 source required")
    current, context = base.snapshot(source)
    old_out = Path(source["output_dir"])
    require(old_out.resolve() != HERE, "source output is immutable")
    previous = read(old_out / "prepare.json")
    require(all(previous[key] == value for key, value in current.items()), "old v2 snapshot changed")
    require(read(old_out / "registration.json") == source, "old registration differs")
    require(read(old_out / "result.json")["status"] == "COMPLETE", "old diagnostic incomplete")
    seal = read(old_out / "diagnostic_seal.json")
    require(seal["sealed_before_summary"] is True, "old seal missing")
    for name, sha in seal["artifacts"].items():
        path = cpu.checked({"path": str(old_out / name), "sha256": sha}).resolve()
        inputs[str(path)] = sha
    for name in ("result.json", "diagnostic_seal.json"):
        path = old_out / name
        inputs[str(path.resolve())] = cpu.sha256_file(path)
    inputs.update(current["inputs"])
    path = Path(config_path).resolve()
    inputs[str(path)] = cpu.sha256_file(path)
    prepared = {"config": config, "config_path": str(path), "config_sha256": cpu.sha256_file(path),
                "runtime": shared.runtime_manifest(), "inputs": inputs,
                "metadata": previous["metadata"], "candidates": previous["candidates"]}
    return prepared, source, context


def validate_pack(pack, prepared):
    require(len(pack["train"]) == 64 and len(pack["probe"]) == 16 and
            pack["metadata"] == prepared["metadata"] and
            pack["metadata"]["selection"] == base.science.SELECTION, "pack/selection differs")
    for split, per_entity in (("train", 4), ("probe", 1)):
        records = pack["metadata"][split]
        ids = [base.science.sample_id(s) for s in pack[split]]
        require(ids == [r["sample_id"] for r in records] and len(set(ids)) == len(ids), "pack order/IDs differ")
        require(Counter(r["source"] for r in records) == {s: len(ids) // 2 for s in base.science.SOURCES},
                "unbalanced sources")
        counts = Counter((r["source"], r["entity"]) for r in records)
        require(len(counts) == 16 and set(counts.values()) == {per_entity}, "unbalanced entities")
        require(all(s.answer == r["answer"] and base.science.entity_record(s)["entity"] == r["entity"]
                    for s, r in zip(pack[split], records)), "original answer/entity differs")
    require(not {base.science.sample_id(s) for s in pack["train"]} &
            {base.science.sample_id(s) for s in pack["probe"]}, "train/probe overlap")
    require(v2.candidates_from_pack(pack) == prepared["candidates"], "v2 candidates changed")


def prepare(config, config_path):
    require(not (HERE / "prepare.json").exists(), "prepare already exists")
    require(not any((HERE / n).exists() for n in ("registration.json", "run_started.lock", "result.json", "failure.json")),
            "registration already attempted")
    prepared, source, _ = snapshot(config, config_path)
    pack = torch.load(cpu.checked(source["source_pack"]), map_location="cpu", weights_only=False)
    validate_pack(pack, prepared)
    write(HERE / "registration.json", config)
    write(HERE / "prepare.json", prepared)
    return prepared


def activate_bridge(model, names, small_keys):
    require(set(names) == {"bridge", "lora", "moe"} and
            set(n for values in names.values() for n in values) == set(small_keys), "small bank roles differ")
    require(len([n for values in names.values() for n in values]) == len(set(small_keys)), "overlapping roles")
    active = connector.activate_roles(model, names, "connector_only")
    require(set(active) == {"bridge"} and
            {n for n, p in model.named_parameters() if p.requires_grad} == set(active["bridge"]),
            "non-bridge parameter active")
    require(not any(n.startswith("language_model.") for n in active["bridge"]), "language-side bridge forbidden")
    model.eval()
    return active["bridge"]


def mode_guard(model):
    require(not any(m.training for m in model.modules()), "model must remain eval with grad")
    require(model.auxiliary_weight == 0., "auxiliary loss forbidden")
    require(model.language_model.is_gradient_checkpointing is False, "language checkpointing enabled")
    require(all(layer.config.capacity_factor == 2. and layer.router.active_noise == 0.
                for layer in model.moe_controller.layers), "capacity/router differs")


def evaluate(model, collator, pack, prepared, counters):
    scores, generations = {}, {}
    mode_guard(model)
    for split, condition in (("train", "correct"),) + tuple(("probe", c) for c in base.CONDITIONS):
        key = split + "_" + condition
        samples = pack["train"] if split == "train" else base.condition_samples(pack, condition)
        scores[key] = []
        if split == "probe":
            generations[key] = []
        for offset in range(0, len(samples), 2):
            subset = samples[offset:offset + 2]
            batch = collator(base.blind(subset)).to("cuda:0")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                scores[key].extend(base.score_candidates(model, batch,
                    prepared["metadata"][split][offset:offset + 2], prepared["candidates"]))
                counters["candidate_prefix_sample_forwards"] += len(subset)
                counters["candidate_teacher_forced_sample_forwards"] += 8 * len(subset)
                if split == "probe":
                    values = model.generate(batch, max_new_tokens=96, min_new_tokens=2)
                    require(len(values) == len(subset), "generation count differs")
                    counters["fresh_generations"] += len(subset)
                    generations[key].extend({"sample_id": base.science.sample_id(s), "prediction": str(p)}
                                            for s, p in zip(subset, values))
        print(f"evaluate {key}: {len(samples)} samples done", flush=True)
    return scores, generations


def gate(before, after, audit):
    checks = {"train_rank": after["train_correct"]["crop_accuracy"] >= .75,
              "probe_gain": after["probe_correct"]["crop_accuracy"] - before["probe_correct"]["crop_accuracy"] >= .125,
              "correct_minus_zero": after["probe_correct"]["crop_accuracy"] - after["probe_zero_visual"]["crop_accuracy"] >= .125,
              "correct_minus_wrong": after["probe_correct"]["crop_accuracy"] - after["probe_wrong_visual"]["crop_accuracy"] >= .125,
              "free_em": after["probe_correct"]["free_em"] >= before["probe_correct"]["free_em"],
              **{name: audit[name] is True for name in ("finite", "active_changed", "frozen_invariant", "exact_budget")}}
    return {"passed": all(checks.values()), "checks": checks, "diagnostic_only": True, "promote": False}


def summarize(scores, generations, prepared):
    result = {key: base.metrics.rank_summary(rows) for key, rows in scores.items()}
    for key, rows in scores.items():
        target_nll = [r["crop_nll"][r["candidate_entities"].index(r["entity"])] for r in rows]
        result[key]["target_crop_nll"] = sum(target_nll) / len(target_nll)
        for source in base.science.SOURCES:
            selected = [v for v, r in zip(target_nll, rows) if r["source"] == source]
            result[key]["per_source"][source]["target_crop_nll"] = sum(selected) / len(selected)
    for key, rows in generations.items():
        meta = prepared["metadata"]["probe"]
        require([r["sample_id"] for r in rows] == [m["sample_id"] for m in meta], "generation order differs")
        hits = [cpu.normalized_exact_match(r["prediction"], m["answer"]) for r, m in zip(rows, meta)]
        f1 = [cpu.answer_token_f1(r["prediction"], m["answer"]) for r, m in zip(rows, meta)]
        result[key]["free_em"] = sum(hits) / len(hits)
        result[key]["free_f1"] = sum(f1) / len(f1)
        for source in base.science.SOURCES:
            selected = [h for h, m in zip(hits, meta) if m["source"] == source]
            result[key]["per_source"][source]["free_em"] = sum(selected) / len(selected)
            source_f1 = [v for v, m in zip(f1, meta) if m["source"] == source]
            result[key]["per_source"][source]["free_f1"] = sum(source_f1) / len(source_f1)
    return result


def save_checkpoint(path, payload):
    with path.open("xb") as stream:
        torch.save(payload, stream)


def run(config, config_path):
    require(not any((HERE / name).exists() for name in
            ("run_started.lock", "failure.json", "result.json", "alignment_seal.json", "checkpoint_final.pt")),
            "run already attempted")
    prepared = read(HERE / "prepare.json")
    current, source, (paths, old, _) = snapshot(config, config_path)
    require(current == prepared and read(HERE / "registration.json") == config, "prepared/config/runtime/input changed")
    for path, sha in prepared["inputs"].items():
        cpu.checked({"path": path, "sha256": sha})
    shared.resource_guard(config)
    write(HERE / "run_started.lock", {"pid": os.getpid()})
    try:
        atomic_metadata("pipeline_status.json", {"phase": "BUILD", "update": 0, "mean_loss": None})
        from scripts.diagnose_agrimoe_supervision import normalized_uuid
        from scripts.run_agrimoe_track_b import seed_everything
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and
                normalized_uuid(torch.cuda.get_device_properties(0).uuid) == config["resource"]["gpu_uuid"], "CUDA device differs")
        shared.apply_allocator_cap(config)
        pack = torch.load(cpu.checked(source["source_pack"]), map_location="cpu", weights_only=False)
        validate_pack(pack, prepared)
        # shared.build restores parent; adapted is intentionally also parent, never plant_ce.
        parent = source["banks"]["parent"]
        model, bank, collator = shared.build(paths, old, {"parent": parent, "adapted": parent})
        del bank
        disable_language_checkpointing(model)
        initial = cpu.load_small_checkpoint(cpu.checked(parent))["trainable_model"]
        require(all(torch.equal(model.state_dict()[k].cpu(), v) for k, v in initial.items()), "parent restore differs")
        names = read(paths["optimizer_audit"])["trainable_names"]
        active = activate_bridge(model, names, initial)
        seed_everything(TRAINING["seed"])
        mode_guard(model)
        parameters = dict(model.named_parameters())
        all_state = sorted(model.state_dict())
        frozen = sorted(set(all_state) - set(active))
        initial_full = cpu.tensor_fingerprint(model.state_dict(), all_state)
        frozen_before = cpu.tensor_fingerprint(model.state_dict(), frozen)
        active_before = cpu.tensor_fingerprint(model.state_dict(), active)
        contracts = [base.token_contract(model.tokenizer, s.answer, r["entity"], model.max_answer_tokens)
                     for s, r in zip(pack["train"], prepared["metadata"]["train"])]
        candidate_contracts = {s: [base.token_contract(model.tokenizer, c["answer"], c["entity"], model.max_answer_tokens)
                                 for c in choices] for s, choices in prepared["candidates"].items()}
        write(HERE / "token_contracts.json", {"train": contracts, "candidates": candidate_contracts})
        counters = {k: 0 for k in ("optimizer_updates", "backward_calls", "training_teacher_forced_sample_forwards",
                                   "candidate_teacher_forced_sample_forwards", "fresh_generations", "candidate_prefix_sample_forwards")}
        atomic_metadata("pipeline_status.json", {"phase": "EVALUATE_BEFORE", "update": 0, "mean_loss": None})
        scores_before, raw_before = evaluate(model, collator, pack, prepared, counters)
        require(cpu.tensor_fingerprint(model.state_dict(), all_state) == initial_full, "pre-eval mutated state")
        optimizer = torch.optim.AdamW([parameters[n] for n in active], lr=1e-4, weight_decay=.01,
                                     betas=(.9, .999), eps=1e-8)
        history = []
        gradient_audit = {}
        atomic_metadata("pipeline_status.json", {"phase": "TRAIN", "update": 0, "mean_loss": None})
        for update in range(64):
            mode_guard(model)
            optimizer.zero_grad(set_to_none=True)
            losses, ids = [], []
            with torch.enable_grad():
                for micro in range(4):
                    start = (update * 8 + micro * 2) % 64
                    subset = pack["train"][start:start + 2]
                    # Preserve original answers; only question formatting follows the frozen pipeline.
                    samples = [sanitize_sample(s, format_question=True) for s in subset]
                    require(all(s.answer == t.answer for s, t in zip(samples, subset)), "answer changed")
                    batch = collator(samples).to("cuda:0")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        first_micro = update == 0 and micro == 0
                        loss = crop_forward(model, batch, contracts[start:start + 2],
                                            gradient_audit if first_micro else None)
                    require(loss.requires_grad, "crop loss detached")
                    (loss / 4).backward()
                    if first_micro:
                        first_backward_audit(model, names, gradient_audit)
                        write(HERE / "first_backward_audit.json", gradient_audit)
                    losses.append(float(loss.detach()))
                    ids.extend(base.science.sample_id(s) for s in subset)
                    counters["backward_calls"] += 1
                    counters["training_teacher_forced_sample_forwards"] += 2
            require(all(p.grad is None for n, p in parameters.items() if n not in active), "frozen gradient")
            gradients = [parameters[n].grad for n in active if parameters[n].grad is not None]
            require(bool(gradients) and all(bool(torch.isfinite(g).all()) for g in gradients), "missing/nonfinite gradients")
            norm = torch.nn.utils.clip_grad_norm_([parameters[n] for n in active], 1., error_if_nonfinite=True)
            require(float(norm) > 0., "zero active gradient")
            optimizer.step()
            require(all(bool(torch.isfinite(parameters[n]).all()) for n in active), "nonfinite active parameter")
            counters["optimizer_updates"] += 1
            history.append({"update": update + 1, "sample_ids": ids, "exposures": (update + 1) * 8,
                            "micro_crop_losses": losses, "mean_crop_loss": sum(losses) / 4,
                            "preclip_norm": float(norm)})
            status = {"phase": "TRAIN", "update": update + 1, "mean_loss": history[-1]["mean_crop_loss"]}
            atomic_metadata("history_partial.json", {**status, "history": history})
            atomic_metadata("pipeline_status.json", status)
            print(json.dumps(status), flush=True)
        atomic_metadata("pipeline_status.json", {"phase": "EVALUATE_AFTER", "update": 64, "mean_loss": history[-1]["mean_crop_loss"]})
        scores_after, raw_after = evaluate(model, collator, pack, prepared, counters)
        frozen_after = cpu.tensor_fingerprint(model.state_dict(), frozen)
        active_after = cpu.tensor_fingerprint(model.state_dict(), active)
        counters["stage2_sample_forwards_upper_bound"] = (counters["training_teacher_forced_sample_forwards"] +
            counters["candidate_prefix_sample_forwards"] + counters["fresh_generations"])
        exact = all(counters[k] == BUDGET[k] for k in counters if k != "stage2_sample_forwards_upper_bound") and counters["stage2_sample_forwards_upper_bound"] == 832
        expected_ids = [base.science.sample_id(s) for s in pack["train"]] * 8
        require([sid for row in history for sid in row["sample_ids"]] == expected_ids, "exposure order differs")
        audit = {"finite": True, "active_changed": active_before != active_after,
                 "frozen_invariant": frozen_before == frozen_after, "exact_budget": exact,
                 "active_names": active, "frozen_names": frozen, "roles": names,
                 "changed_active_tensors": [n for n in active if not torch.equal(model.state_dict()[n].cpu(), initial[n])],
                 "initial_full_fingerprint": initial_full,
                 "final_full_fingerprint": cpu.tensor_fingerprint(model.state_dict(), all_state),
                 "frozen_before": frozen_before, "frozen_after": frozen_after,
                 "active_before": active_before, "active_after": active_after, "counters": counters,
                 "first_backward": gradient_audit, "language_gradient_checkpointing": False}
        state = model.state_dict()
        small = {n: state[n].detach().cpu().clone() for n in initial}
        save_checkpoint(HERE / "checkpoint_final.pt", {"trainable_model": small, "roles": names,
                        "arm": "connector_only", "updates": 64, "parent": parent, "training": TRAINING})
        save_checkpoint(HERE / "bridge_final.pt", {"trainable_model": {n: small[n] for n in active},
                        "active_names": active, "parent": parent, "updates": 64})
        write(HERE / "history.json", history)
        write(HERE / "candidate_scores.json", {"before": scores_before, "after": scores_after})
        write(HERE / "generations.json", {"before": raw_before, "after": raw_after})
        write(HERE / "frozen_audit.json", audit)
        # Revalidate code, protocol, config, runtime and all upstream inputs before sealing.
        require(snapshot(config, config_path)[0] == prepared, "inputs changed during run")
        files = ("first_backward_audit.json", "registration.json", "prepare.json", "token_contracts.json", "history.json", "candidate_scores.json",
                 "generations.json", "frozen_audit.json", "checkpoint_final.pt", "bridge_final.pt")
        write(HERE / "alignment_seal.json", {"sealed_before_summary": True,
              "artifacts": {name: cpu.sha256_file(HERE / name) for name in files}})
        before = summarize(scores_before, raw_before, prepared)
        after = summarize(scores_after, raw_after, prepared)
        result = {"status": "COMPLETE", "before": before, "after": after,
                  "diagnostic_gate": gate(before, after, audit), "budget": BUDGET, "actual": counters,
                  "scope": SCOPE, "promote": False, "independent_confirmation": False,
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}
        write(HERE / "result.json", result)
        atomic_metadata("pipeline_status.json", {"phase": "COMPLETE", "update": 64, "mean_loss": history[-1]["mean_crop_loss"],
                                                "diagnostic_gate_passed": result["diagnostic_gate"]["passed"]})
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return result
    except BaseException as exc:
        write(HERE / "failure.json", {"error_type": type(exc).__name__, "message": str(exc), "automatic_retry": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else run)(read(args.config), args.config)


if __name__ == "__main__":
    main()
