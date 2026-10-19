"""Fixed-budget, Train-only plant-bank learning with sealed consumed-Dev evaluation."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
import math
import os
from pathlib import Path

import torch

from scripts import agrimoe_plant_answer_pack_v1 as packer
from scripts import validate_agrimoe_task_isolation_shared_v1 as shared
from scripts import audit_agrimoe_connector_alignment_v1 as cpu
from scripts import tune_agrimoe_connector_alignment_v1 as connector
from scripts import tune_agrimoe_public_routes_dev as routes
from scripts import tune_agrimoe_adaptation_warmup_dev as warmup
from scripts.diagnose_agrimoe_visual_path_v1 import build_donors
from scripts.diagnose_agrimoe_visual_dependence import transform_stage2_sample
from scripts.agrimoe_development_repair import sanitize_sample

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("plant_ce", "answer_margin")
CONDITIONS = ("correct", "zero_visual", "wrong_visual")
write, read, require = shared.write, shared.read, shared.require


def validate_config(config):
    require(config["schema"] == "agrimoe.plant_answer_margin.v1", "schema differs")
    require(config["promote"] is False and config["scope"] == {
        "development_only": True, "previously_consumed": True,
        "formal_test_used": False, "native_references_read": False,
        "independent_confirmation": False, "sota_claim_supported": False}, "scope differs")
    for key, value in (("selection", packer.SELECTION), ("training", packer.TRAINING),
                       ("objective", packer.OBJECTIVE), ("diagnostic_gate", packer.DIAGNOSTIC_GATE),
                       ("gate", packer.GATE), ("budget", packer.BUDGET)):
        require(config[key] == value, f"{key} differs")
    shared.validate_resource_contract(config)
    require(Path(config["output_dir"]).is_absolute(), "absolute output required")


def snapshot(config):
    validate_config(config)
    frozen = {}

    def collect(value):
        if isinstance(value, dict):
            if {"path", "sha256"} <= value.keys():
                path = cpu.checked(value).resolve()
                frozen[str(path)] = value["sha256"]
            else:
                for child in value.values(): collect(child)
        elif isinstance(value, list):
            for child in value: collect(child)

    collect(config)
    live = read(cpu.checked(config["parent_live_registration"]))
    prepared, context = shared.snapshot(live)
    live_out = Path(live["output_dir"])
    require(read(cpu.checked(config["parent_live_result"]))["status"] == "COMPLETE", "live incomplete")
    require(read(cpu.checked(config["parent_live_audit"]))["status"] == "AUDIT_PASS", "live unaudited")
    require(cpu.checked(config["parent_live_result"]).resolve() == live_out / "result.json", "live result differs")
    require(cpu.checked(config["parent_live_audit"]).resolve() == live_out / "completion_audit.json", "live audit differs")
    require((live_out / "exit_code.txt").read_text().strip() == "0", "live exit differs")
    for artifact in read(cpu.checked(config["parent_live_manifest"]))["artifacts"]:
        collect(artifact)
    require(Path(config["output_dir"]).resolve() != live_out.resolve(), "new output required")
    frozen.update(prepared["inputs"])
    for asset in shared.source.protected_assets(context[1]):
        path = cpu.checked(asset).resolve()
        frozen[str(path)] = asset["sha256"]
    banks = prepared["banks"]
    return {"runtime": shared.runtime_manifest(), "inputs": frozen, "banks": banks,
            "live_output": str(live_out), "config": config}, context


def load_data(old):
    from agrimoe.data.mmap_cache import load_private_mmap_cache
    cache = load_private_mmap_cache(cpu.checked(old["inputs"]["cache"]))
    _, calibration = warmup.select_data(cache)
    return cache, calibration


def plant_context(samples):
    offsets = [i for i in range(0, len(samples), 2)
               if any(int(s.stage2.semantics.task_id) == 1 for s in samples[i:i + 2])]
    require(len(offsets) == 22 and sum(len(samples[i:i + 2]) for i in offsets) == 44,
            "original complete batch context changed")
    require(sum(int(s.stage2.semantics.task_id) == 1 for s in samples) == 43, "plant count differs")
    return offsets


def prepare(config):
    prepared, (_, old, _) = snapshot(config)
    cache, calibration = load_data(old)
    pack = packer.build_pack(cache["train"])
    require(pack["metadata"] == read(cpu.checked(config["selection_audit"])), "prior CPU selection differs")
    plant_context(calibration)
    prepared["calibration_id_sha256"] = packer.identity([packer.sample_id(s) for s in calibration])
    prepared["dev_batch_offsets"] = plant_context(calibration)
    prepared["dev_donors"] = build_donors(calibration)
    out = Path(config["output_dir"])
    out.mkdir(exist_ok=False, parents=True)
    write(out / "registration.json", config)
    torch.save(pack, out / "pack.pt")
    write(out / "pack_metadata.json", pack["metadata"])
    prepared["pack_sha256"] = cpu.sha256_file(out / "pack.pt")
    write(out / "prepare.json", prepared)
    write(out / "pipeline_status.json", {"phase": "PREPARED", "optimizer_updates": 0})
    print("PREPARED: Train64/probe16, both arms64updates; no GPU forward", flush=True)


def raw_payload(rows):
    return {"status": "SEALED", "ordered_id_hash": packer.identity([r["sample_id"] for r in rows]), "rows": rows}


def blind(samples):
    return [sanitize_sample(replace(s, answer="__INFERENCE_ONLY__"), format_question=True) for s in samples]


def generated(model, collator, samples):
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictions = model.generate(collator(blind(samples)).to("cuda:0"), max_new_tokens=96, min_new_tokens=2)
    require(len(predictions) == len(samples), "generation count differs")
    return [{"sample_id": packer.sample_id(s), "task": shared.source._task_key(s), "prediction": str(p)}
            for s, p in zip(samples, predictions)]


def losses(model, collator, samples):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(collator([sanitize_sample(s, format_question=True) for s in samples]).to("cuda:0"))
    values = result["per_sample_language_loss"].detach().float().cpu().tolist()
    require(all(math.isfinite(v) for v in values), "nonfinite diagnostic NLL")
    return values


def set_capacity(model, value):
    for layer in model.moe_controller.layers:
        layer.config = replace(layer.config, capacity_factor=value)
        layer.router.config = replace(layer.router.config, capacity_factor=value)


def diagnostics(model, collator, pack, folder, initial=False):
    folder.mkdir()
    set_capacity(model, 2.)
    model.eval()
    samples, negatives = pack["train"] + pack["probe"], pack["negative_train"] + pack["negative_probe"]
    rows, trace = [], []
    for offset in range(0, 80, 2):
        pos, neg = samples[offset:offset + 2], negatives[offset:offset + 2]
        positive, negative = losses(model, collator, pos), losses(model, collator, neg)
        rows.extend(generated(model, collator, pos))
        trace.extend({"sample_id": packer.sample_id(s), "condition": "correct", "positive_lm": p, "negative_lm": n}
                     for s, p, n in zip(pos, positive, negative))
    if initial:
        donors = build_donors(pack["probe"])
        for condition in CONDITIONS[1:]:
            for offset in range(0, 16, 2):
                positive, negative = [], []
                for index in range(offset, offset + 2):
                    donor = pack["probe"][donors[index]["donor_index"]]
                    positive.append(transform_stage2_sample(pack["probe"][index], condition, source=donor))
                    negative.append(transform_stage2_sample(pack["negative_probe"][index], condition, source=donor))
                pos_lm, neg_lm = losses(model, collator, positive), losses(model, collator, negative)
                trace.extend({"sample_id": packer.sample_id(s), "condition": condition, "positive_lm": p, "negative_lm": n}
                             for s, p, n in zip(positive, pos_lm, neg_lm))
        write(folder / "donors.json", donors)
    write(folder / "raw.json", raw_payload(rows))
    write(folder / "nll.json", trace)
    write(folder / "seal.json", {"sealed_before_scoring": True,
                                 "artifacts": {n: cpu.sha256_file(folder / n) for n in ("raw.json", "nll.json")}})
    scored = [{**r, "reference": s.answer} for r, s in zip(rows, samples)]
    write(folder / "scored.json", scored)
    summary = {"train": cpu.metrics(scored[:64]), "probe": cpu.metrics(scored[64:]),
               "teacher_forced_sample_forwards": 224 if initial else 160, "fresh_generations": 80,
               "finite_losses": all(math.isfinite(v[k]) for v in trace for k in ("positive_lm", "negative_lm")),
               "mean_positive_lm": sum(v["positive_lm"] for v in trace[:80]) / 80,
               "mean_negative_lm": sum(v["negative_lm"] for v in trace[:80]) / 80}
    write(folder / "summary.json", summary)
    print(folder.name, json.dumps(summary), flush=True)
    return summary


def margin_objective(positive, negative, arm):
    require(arm in ARMS, "unknown arm")
    pos = positive["per_sample_language_loss"]
    neg = negative["per_sample_language_loss"]
    penalty = torch.relu(.1 + pos - neg).mean()
    base = pos.mean() + positive["moe_loss"]
    return base + (.1 * penalty if arm == "answer_margin" else 0.), penalty


def train_arm(model, collator, pack, prepared, paths, out, arm):
    from scripts.run_agrimoe_track_b import seed_everything
    seed_everything(packer.SEED)
    initial = cpu.load_small_checkpoint(cpu.checked(prepared["banks"]["parent"]))["trainable_model"]
    model.load_state_dict(initial, strict=False)
    require(all(torch.equal(model.state_dict()[k].cpu(), v) for k, v in initial.items()), "arm restore differs")
    names = read(paths["optimizer_audit"])["trainable_names"]
    active = connector.activate_roles(model, names, "joint")
    set_capacity(model, 1.25)
    require(all(l.config.capacity_factor == l.router.config.capacity_factor == 1.25
                and l.router.active_noise == 0. for l in model.moe_controller.layers), "training router contract")
    parameters = dict(model.named_parameters())
    frozen = [n for n, p in parameters.items() if not p.requires_grad]
    frozen_before = cpu.tensor_fingerprint(model.state_dict(), frozen)
    optimizer = torch.optim.AdamW([{"name": role, "params": [parameters[n] for n in ns], "lr": 1e-4}
                                  for role, ns in active.items()], betas=(.9, .999), eps=1e-8, weight_decay=.01)
    folder = out / arm
    folder.mkdir()
    write(folder / "optimizer_start_audit.json", {"active_names": active, "fresh_optimizer_state_entries": len(optimizer.state),
          "initial_small_fingerprint": cpu.tensor_fingerprint(initial, list(initial)),
          "frozen_names": frozen, "frozen_fingerprint": frozen_before,
          "training_capacity_factor": [l.config.capacity_factor for l in model.moe_controller.layers],
          "group_learning_rates": {g["name"]: g["lr"] for g in optimizer.param_groups}})
    torch.save({"trainable_model": initial, "arm": arm, "updates": 0}, folder / "initial_small_checkpoint.pt")
    positives = [sanitize_sample(s, format_question=True) for s in pack["train"]]
    negatives = [sanitize_sample(s, format_question=True) for s in pack["negative_train"]]
    stream = pack["metadata"]["stream_indices"]
    history = []
    optimizer.zero_grad(set_to_none=True)
    for update in range(1, 65):
        model.train()
        micro_trace, ids = [], []
        for micro in range(4):
            indices = stream[(update - 1) * 8 + micro * 2:(update - 1) * 8 + micro * 2 + 2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                positive = model(collator([positives[i] for i in indices]).to("cuda:0"))
                with torch.no_grad() if arm == "plant_ce" else nullcontext():
                    negative = model(collator([negatives[i] for i in indices]).to("cuda:0"))
                loss, penalty = margin_objective(positive, negative, arm)
            require(bool(torch.isfinite(loss)), "nonfinite training loss; no retry")
            (loss / 4).backward()
            micro_trace.append({"sample_ids": [packer.sample_id(pack["train"][i]) for i in indices],
                "positive_lm": positive["per_sample_language_loss"].detach().float().cpu().tolist(),
                "negative_lm": negative["per_sample_language_loss"].detach().float().cpu().tolist(),
                "margin_penalty": float(penalty.detach()), "moe_loss": float(positive["moe_loss"].detach()),
                "mean_loss": float(loss.detach()), "negative_regularizer_weight": 0.})
            ids.extend(micro_trace[-1]["sample_ids"])
        audit = routes.audited_step(model, optimizer, active)
        means = {k: sum(m[k] for m in micro_trace) / 4 for k in ("margin_penalty", "moe_loss", "mean_loss")}
        means.update({k: sum(sum(m[k]) for m in micro_trace) / 8 for k in ("positive_lm", "negative_lm")})
        history.append({"update": update, "sample_ids": ids, "micro_trace": micro_trace, **means, **audit})
        write_json(out / "pipeline_status.json", {"phase": "TRAIN", "arm": arm, "update": update,
                   "optimizer_updates": update + (64 if arm == "answer_margin" else 0)})
        write_json(folder / "updates.json", history)
        print(arm, update, means, flush=True)
    frozen_after = cpu.tensor_fingerprint(model.state_dict(), frozen)
    require(frozen_before == frozen_after, "frozen parameters changed")
    write(folder / "frozen_parameter_audit.json", {"before": frozen_before, "after": frozen_after, "unchanged": True,
                                                  "scope": "full_runtime_frozen"})
    final = {n: model.state_dict()[n].detach().cpu().clone() for n in initial}
    torch.save({"trainable_model": final, "arm": arm, "updates": 64}, folder / "checkpoint_final.pt")
    del optimizer
    model.requires_grad_(False)
    diagnostics(model, collator, pack, out / (arm + "_diagnostic"))


def write_json(path, value):
    shared.source._write_json(path, value)


def dev_generate(model, collator, samples, prepared, out):
    offsets = plant_context(samples)
    donors = prepared["dev_donors"]
    require(donors == build_donors(samples), "donor plan differs")
    bank_specs = {"parent": prepared["banks"]["parent"], **{
        arm: {"path": str(out / arm / "checkpoint_final.pt"), "sha256": cpu.sha256_file(out / arm / "checkpoint_final.pt")}
        for arm in ARMS}}
    plant_rows, contexts = {}, {}
    set_capacity(model, 2.)
    model.requires_grad_(False)
    for bank_name, spec in bank_specs.items():
        weights = cpu.load_small_checkpoint(cpu.checked(spec))["trainable_model"]
        model.load_state_dict(weights, strict=False)
        require(all(torch.equal(model.state_dict()[k].cpu(), v) for k, v in weights.items()), "Dev bank restore differs")
        for condition in CONDITIONS:
            key = bank_name + "_" + condition
            rows = []
            contexts[key] = []
            for offset in offsets:
                subset = [transform_stage2_sample(samples[i], condition, source=samples[donors[i]["donor_index"]])
                          for i in range(offset, offset + 2)]
                batch_rows = generated(model, collator, subset)
                contexts[key].append({"batch_offset": offset, "rows": batch_rows})
                rows.extend(r for r, s in zip(batch_rows, subset) if int(s.stage2.semantics.task_id) == 1)
            require(len(rows) == 43, "Dev plant count differs")
            plant_rows[key] = rows
            write(out / (key + "_raw.json"), raw_payload(rows))
            print("Dev", key, "43 plants /44 generated contexts", flush=True)
    write(out / "dev_context_raw.json", contexts)
    cached = read(Path(prepared["live_output"]) / "adapted_raw.json")["rows"]
    provenance = {}
    for bank_name in bank_specs:
        fresh = {r["sample_id"]: r for r in plant_rows[bank_name + "_correct"]}
        rows, lineage = [], []
        require([r["sample_id"] for r in cached] == [packer.sample_id(s) for s in samples], "cached order differs")
        for row, sample in zip(cached, samples):
            is_plant = int(sample.stage2.semantics.task_id) == 1
            chosen = fresh[row["sample_id"]] if is_plant else row
            rows.append(chosen)
            lineage.append({"sample_id": row["sample_id"], "origin": "fresh" if is_plant else "cached",
                            "checkpoint_sha256": bank_specs[bank_name]["sha256"] if is_plant else prepared["banks"]["adapted"]["sha256"],
                            "source": bank_name + "_correct_raw.json" if is_plant else str(Path(prepared["live_output"]) / "adapted_raw.json")})
        key = bank_name + "_composite"
        plant_rows[key] = rows
        provenance[key] = lineage
        write(out / (key + "_raw.json"), raw_payload(rows))
    write(out / "provenance.json", provenance)
    return plant_rows


def seal(out):
    files = sorted(p for p in out.rglob("*") if p.is_file() and
                   p.name not in ("run.log", "prepare.log", "pipeline_status.json", "run_started.lock")
                   and p.suffix not in (".log",))
    write(out / "prediction_seal.json", {"sealed_before_scoring": True,
          "registration_sha256": cpu.sha256_file(out / "registration.json"),
          "artifacts": {str(p.relative_to(out)): cpu.sha256_file(p) for p in files}})


def run(config):
    out = Path(config["output_dir"])
    require(not any((out / name).exists() for name in ("run_started.lock", "failure.json", "result.json", "prediction_seal.json")), "already attempted")
    prepared = read(out / "prepare.json")
    current, (paths, old, _) = snapshot(config)
    require(all(prepared[k] == current[k] for k in current), "prepared runtime/input/config changed")
    require(cpu.sha256_file(out / "pack.pt") == prepared["pack_sha256"], "pack changed")
    shared.resource_guard(config)
    write(out / "run_started.lock", {"pid": os.getpid()})
    try:
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one CUDA device required")
        from scripts.diagnose_agrimoe_supervision import normalized_uuid
        require(normalized_uuid(torch.cuda.get_device_properties(0).uuid) == config["resource"]["gpu_uuid"], "CUDA UUID differs")
        shared.apply_allocator_cap(config)
        pack = torch.load(out / "pack.pt", map_location="cpu", weights_only=False)
        require(pack["metadata"] == read(out / "pack_metadata.json"), "pack metadata differs")
        write_json(out / "pipeline_status.json", {"phase": "BUILD", "optimizer_updates": 0})
        model, _, collator = shared.build(paths, old, prepared["banks"])
        initial = diagnostics(model, collator, pack, out / "parent_diagnostic", initial=True)
        should_train = initial["finite_losses"] and initial["train"]["micro_exact_match"] < .90
        if not should_train:
            require(initial["finite_losses"], "nonfinite parent diagnostic")
            seal(out)
            result = {"status": "STOP_DIAGNOSTIC_NO_TRAIN", "promote": False, "diagnostic": initial,
                      "optimizer_updates": 0, "training_teacher_forced_sample_forwards": 0,
                      "train_diagnostic_teacher_forced_sample_forwards": 224,
                      "train_diagnostic_generations": 80, "dev_fresh_generations": 0,
                      "total_fresh_generations": 80, "dev_references_read": False}
        else:
            for arm in ARMS: train_arm(model, collator, pack, prepared, paths, out, arm)
            _, calibration = load_data(old)
            require(packer.identity([packer.sample_id(s) for s in calibration]) == prepared["calibration_id_sha256"], "Dev cohort changed")
            raw = dev_generate(model, collator, calibration, prepared, out)
            seal(out)
            # Only now extract Development reference answers; inference used sentinels.
            refs = {packer.sample_id(s): s.answer for s in calibration}
            write(out / "scoring_started.json", {"joint_seal_sha256": cpu.sha256_file(out / "prediction_seal.json"),
                                               "dev_references_read": True})
            scored = {key: [{**r, "reference": refs[r["sample_id"]]} for r in rows] for key, rows in raw.items()}
            for key, rows in scored.items(): write(out / (key + "_scored.json"), rows)
            old_parent = [r for r in read(Path(prepared["live_output"]) / "parent_raw.json")["rows"]
                          if r["sample_id"] in {x["sample_id"] for x in raw["parent_correct"]}]
            reproduced = old_parent == raw["parent_correct"]
            from scripts.audit_agrimoe_plant_answer_margin_v1 import compute_evaluation
            result = {"status": "COMPLETE", "promote": False, "evaluation": compute_evaluation(scored, reproduced),
                      "parent_reproduced": reproduced, "optimizer_updates": 128,
                      "training_teacher_forced_sample_forwards": 2048,
                      "train_diagnostic_teacher_forced_sample_forwards": 544,
                      "train_diagnostic_generations": 240, "dev_fresh_generations": 396,
                      "total_fresh_generations": 636, "cached_nonplant_predictions_per_composite": 213,
                      "dev_references_read": True}
        result.update({"formal_test_used": False, "native_references_read": False,
                       "independent_confirmation": False, "sota_claim_supported": False,
                       "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                       "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)})
        write(out / "result.json", result)
        (out / "exit_code.txt").write_text("0\n")
        write_json(out / "pipeline_status.json", {"phase": result["status"], "optimizer_updates": result["optimizer_updates"]})
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    except BaseException as exc:
        write(out / "failure.json", {"error_type": type(exc).__name__, "message": str(exc), "automatic_retry": False})
        write_json(out / "pipeline_status.json", {"phase": "FAILED"})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else run)(read(args.config))


if __name__ == "__main__":
    main()
