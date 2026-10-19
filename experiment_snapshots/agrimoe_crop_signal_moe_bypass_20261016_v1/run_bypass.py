"""Fixed-weight specialist-residual bypass on the same sixteen Train-derived probes."""
import argparse
import json
import os
from pathlib import Path
import torch
from scripts import diagnose_agrimoe_crop_signal_v1 as base
from scripts import validate_agrimoe_task_isolation_shared_v1 as shared
from scripts import audit_agrimoe_connector_alignment_v1 as cpu
from scripts import agrimoe_crop_signal_metrics_v1 as metrics

BUDGET = {"optimizer_updates": 0, "backward_calls": 0, "candidate_teacher_forced_sample_forwards": 512,
          "fresh_generations": 64, "stage2_sample_forwards": 128,
          "banks": 2, "conditions": ["correct", "zero_visual"], "probe_count": 16,
          "candidates_per_source": 8, "automatic_retry": False}


def prepare(config):
    require, read = base.require, base.read
    require(config["schema"] == "agrimoe.crop_signal.moe_bypass.v1" and config["budget"] == BUDGET, "contract differs")
    cpu.checked(config["code"])
    source = read(cpu.checked(config["source_config"]))
    source_prepared = read(cpu.checked(config["source_prepare"]))
    current, context = base.snapshot(source)
    require(all(source_prepared[k] == v for k, v in current.items()), "source runtime/input changed")
    require(read(cpu.checked(config["source_audit"]))["status"] == "AUDIT_PASS", "source not audited")
    require(read(cpu.checked(config["source_result"]))["status"] == "COMPLETE", "source incomplete")
    shared.validate_resource_contract(config)
    out = Path(config["output_dir"])
    require(out.is_absolute() and out.resolve() == Path(__file__).resolve().parent, "independent output differs")
    inputs = dict(current["inputs"])
    for key in ("source_config", "source_prepare", "source_audit", "source_result", "code"):
        spec = config[key]; inputs[str(cpu.checked(spec).resolve())] = spec["sha256"]
    base.write(out / "registration.json", config)
    base.write(out / "prepare.json", {"runtime": shared.runtime_manifest(), "inputs": inputs, "config": config})


def run(config):
    out = Path(config["output_dir"])
    require, read = base.require, base.read
    require(not any((out / n).exists() for n in ("run_started.lock", "failure.json", "result.json")), "already attempted")
    prepared = read(out / "prepare.json")
    require(prepared["runtime"] == shared.runtime_manifest() and prepared["config"] == config, "runtime/config changed")
    for path, digest in prepared["inputs"].items(): cpu.checked({"path": path, "sha256": digest})
    shared.resource_guard(config)
    base.write(out / "run_started.lock", {"pid": os.getpid()})
    try:
        from scripts.diagnose_agrimoe_supervision import normalized_uuid
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and normalized_uuid(torch.cuda.get_device_properties(0).uuid) == config["resource"]["gpu_uuid"], "CUDA device differs")
        shared.apply_allocator_cap(config)
        source = read(cpu.checked(config["source_config"]))
        original = read(cpu.checked(config["source_prepare"]))
        _, (paths, old, _) = base.snapshot(source)
        pack = torch.load(cpu.checked(source["source_pack"]), map_location="cpu", weights_only=False)
        model, _, collator = shared.build(paths, old, {**source["banks"], "adapted": source["banks"]["plant_ce"]})
        model.eval().requires_grad_(False)
        scores, raw, fingerprints = {}, {}, {}
        for bank in base.BANKS:
            weights = cpu.load_small_checkpoint(cpu.checked(source["banks"][bank]))["trainable_model"]
            model.load_state_dict(weights, strict=False)
            require(all(torch.equal(model.state_dict()[k].cpu(), v) for k, v in weights.items()), "restore differs")
            fingerprints[bank] = cpu.tensor_fingerprint(model.state_dict(), list(model.state_dict()))
            for layer in model.moe_controller.layers:
                layer.router.zero_specialist_routes(set(range(layer.config.num_specialists)))
                require(layer.router.zeroed_specialists == set(range(layer.config.num_specialists)), "residual not bypassed")
            for condition in BUDGET["conditions"]:
                key = bank + "_" + condition
                samples = base.condition_samples(pack, condition)
                scores[key], raw[key] = [], []
                for offset in range(0, 16, 2):
                    subset = samples[offset:offset + 2]
                    batch = collator(base.blind(subset)).to("cuda:0")
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        scores[key].extend(base.score_candidates(model, batch, original["metadata"]["probe"][offset:offset + 2], original["candidates"]))
                        values = model.generate(batch, max_new_tokens=96, min_new_tokens=2)
                    require(len(values) == 2, "generation count differs")
                    raw[key].extend({"sample_id": base.science.sample_id(s), "prediction": str(p)} for s, p in zip(subset, values))
                print(key, "residual bypass done16", flush=True)
            require(cpu.tensor_fingerprint(model.state_dict(), list(model.state_dict())) == fingerprints[bank], "weights changed")
        base.write(out / "candidate_scores.json", scores)
        base.write(out / "generations.json", raw)
        base.write(out / "state_audit.json", {"unchanged": True, "full_fingerprints": fingerprints,
                   "intervention": "zero_specialist_routes(all) after capacity routing; shared dense FFN and LoRA retained"})
        files = ("registration.json", "prepare.json", "candidate_scores.json", "generations.json", "state_audit.json")
        base.write(out / "diagnostic_seal.json", {"sealed_before_summary": True, "artifacts": {n: cpu.sha256_file(out / n) for n in files}})
        from scripts.audit_agrimoe_connector_alignment_v1 import normalized_exact_match, answer_token_f1
        full = read(cpu.checked(config["source_result"]))["summary"]["banks"]
        summary = {}
        for key in scores:
            bank, condition = next((b, key[len(b) + 1:]) for b in base.BANKS if key.startswith(b + "_"))
            rows = raw[key]; meta = original["metadata"]["probe"]
            bypass = {"ranking": metrics.rank_summary(scores[key]),
                      "free_em": sum(normalized_exact_match(r["prediction"], m["answer"]) for r, m in zip(rows, meta)) / 16,
                      "free_f1": sum(answer_token_f1(r["prediction"], m["answer"]) for r, m in zip(rows, meta)) / 16,
                      "target_mean_losses": {name: sum(r[name][r["candidate_entities"].index(r["entity"])] for r in scores[key]) / 16 for name in ("whole_nll", "crop_nll", "other_nll")}}
            summary[key] = {"full_residual_cached": full[bank]["conditions"][condition], "zero_residual_fresh": bypass}
        base.write(out / "result.json", {"status": "COMPLETE", "summary": summary, "budget": BUDGET,
                   "promote": False, "train_only": True, "development_used": False, "formal_test_used": False,
                   "native_references_read": False, "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
                   "limits": "Fixed-weight residual intervention, not a separately trained Dense baseline. Cached full-residual reference from prior completed registered run."})
        (out / "exit_code.txt").write_text("0\n")
        print("COMPLETE residual bypass; no training", flush=True)
    except BaseException as exc:
        base.write(out / "failure.json", {"error_type": type(exc).__name__, "message": str(exc), "automatic_retry": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else run)(base.read(args.config))


if __name__ == "__main__": main()
