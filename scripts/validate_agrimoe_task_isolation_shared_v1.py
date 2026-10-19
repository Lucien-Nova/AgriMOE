"""User-authorized GPU0 shared, memory-capped fresh inference on consumed Development only."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path

import torch

from scripts import audit_agrimoe_visual_margin_v1 as audit
from scripts import replay_agrimoe_task_isolation_v1 as replay
from scripts import tune_agrimoe_visual_margin_v1 as visual
from scripts.agrimoe_task_adapter_bank_v1 import TaskAdapterBank, bank_for_task

ROOT = Path(__file__).resolve().parents[1]
source = visual.source
REQUIRED_CODE = ("scripts/validate_agrimoe_task_isolation_shared_v1.py",
                 "tests/test_validate_agrimoe_task_isolation_shared_v1.py")
write = replay.write_new
read = audit.read_json
require = audit.require


def runtime_manifest():
    return {str(p.relative_to(ROOT)): audit.sha256_file(p)
            for directory in ("scripts", "agrimoe", "tests")
            for p in sorted((ROOT / directory).rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}



GPU0_UUID = "GPU-cda6fe81-63da-c256-362d-226bd355b6e1"
ALLOCATOR_CAP_BYTES = 20 * 1024**3


def validate_resource_contract(config):
    resource = config["resource"]
    require(config.get("shared_authorization") == "user_explicit_gpu0", "explicit GPU0 authorization required")
    require(resource["gpu_uuid"] == GPU0_UUID and
            resource["require_no_compute_apps"] is False and
            resource["min_free_bytes"] >= 24000 * 1024**2 and
            resource.get("cuda_allocator_cap_bytes") == ALLOCATOR_CAP_BYTES,
            "invalid shared GPU0 resource contract")


def apply_allocator_cap(config):
    validate_resource_contract(config)
    total = torch.cuda.get_device_properties(0).total_memory
    cap = config["resource"]["cuda_allocator_cap_bytes"]
    require(0 < cap < total, "allocator cap exceeds device memory")
    torch.cuda.set_per_process_memory_fraction(cap / total, device=0)


def snapshot(config):
    """Hash-only preparation: never deserialize a cache or checkpoint."""
    require(config.get("schema") == "agrimoe.task_isolation.shared.v1", "live v1 schema required")
    require(config.get("promote", False) is False and
            all(config.get("scope", {}).get(key, False) is False
                for key in ("promote", "formal_test_used", "native_references_read")), "non-promoting consumed-Dev scope required")
    validate_resource_contract(config)
    require(Path(config["output_dir"]).is_absolute(), "absolute output_dir required")
    for name in REQUIRED_CODE:
        require(audit.checked(config["code"][name]).resolve() == ROOT / name, "code binding differs")
    frozen = {}

    def collect(value):
        if isinstance(value, dict):
            if {"path", "sha256"} <= value.keys():
                p = visual.checked(value).resolve()
                frozen[str(p)] = value["sha256"]
            else:
                for child in value.values():
                    collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    collect(config)
    replay_config = read(audit.checked(config["replay_registration"]))
    collect(replay_config)
    source_dir = replay.verify_source(replay_config)
    replay_result = Path(replay_config["output_dir"]) / "result.json"
    result = read(replay_result)
    require(result["status"] == "REPLAY_COMPLETE" and result["new_model_inference"] is False
            and result["promote"] is False, "completed non-inference replay required")
    source_config = read(audit.checked(config["source_registration"]))
    require(audit.resolve(source_config["output_dir"]).resolve() == source_dir.resolve(), "source output differs")
    manifest = read(audit.checked(replay_config["source_paper_manifest"]))
    require(any(audit.checked(spec).resolve() == (source_dir / "registration.json").resolve()
                and spec["sha256"] == config["source_registration"]["sha256"]
                for spec in manifest["artifacts"]), "source registration not covered")
    registration, prior, paths, old = visual.validate(source_config)
    for value in (source_config, registration, prior, old):
        collect(value)
    completion = read(source_dir / "completion_audit.json")
    require(completion["status"] == "AUDIT_PASS" and
            (source_dir / "exit_code.txt").read_text().strip() == "0", "source AUDIT_PASS/exit0 required")
    out = Path(config["output_dir"]).resolve()
    for previous in (source_dir.resolve(), Path(replay_config["output_dir"]).resolve()):
        require(not out.is_relative_to(previous) and not previous.is_relative_to(out), "independent output required")
    for p in (replay_result, source_dir / "completion_audit.json", source_dir / "exit_code.txt",
              source_dir / "prediction_seal.json", Path(paths["checkpoint"]), Path(paths["optimizer_audit"])):
        frozen[str(p.resolve())] = audit.sha256_file(p)
    for name, digest in read(source_dir / "prediction_seal.json")["artifacts"].items():
        frozen[str((source_dir / name).resolve())] = digest
    for name, digest in old["qwen"]["files"].items():
        p = Path(old["qwen"]["path"]) / name
        audit.checked({"path": str(p), "sha256": digest})
        frozen[str(p.resolve())] = digest
    prepared = {"config": config, "runtime": runtime_manifest(), "inputs": frozen,
                "banks": replay_config["banks"], "replay_result_sha256": audit.sha256_file(replay_result)}
    return prepared, (paths, old, source_dir)


def prepare(config):
    prepared, _ = snapshot(config)
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=False)
    write(out / "registration.json", config)
    write(out / "prepare.json", prepared)
    write(out / "pipeline_status.json", {"phase": "PREPARED", "optimizer_updates": 0})
    return prepared


def resource_guard(config):
    try:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == config["resource"]["gpu_uuid"],
                "CUDA_VISIBLE_DEVICES must equal registered UUID")
        require(os.environ.get("CUDA_DEVICE_ORDER") in (None, "PCI_BUS_ID"), "invalid CUDA_DEVICE_ORDER")
        source.check_gpu_resource(config["resource"])
    except Exception as exc:
        raise RuntimeError(f"RESOURCE_UNAVAILABLE: {exc}") from exc


def build(paths, old, banks):
    from scripts.run_agrimoe_track_b import build_model, seed_everything
    from scripts import tune_agrimoe_public_routes_dev as routes
    from scripts.evaluate_agrimoe_canonical_contract_dev import set_eval_capacity_factor
    from scripts.agrimoe_development_repair import install_generation_repair
    from agrimoe.models.fusion.projector_masked_v1 import install_mask_safe_projector
    from agrimoe.models.language.qwen_bridge_regularizer_v1 import install_regularizer_lifecycle_fix
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator

    seed_everything(visual.TRAINING["seed"])
    vocabulary = ConceptVocabulary.load(visual.checked(old["inputs"]["vocabulary"]))
    model = build_model(argparse.Namespace(qwen_model=Path(old["qwen"]["path"]),
                        query_config=visual.checked(old["inputs"]["query_config"]),
                        moe_config=visual.checked(old["inputs"]["moe_config"])), vocabulary, torch.device("cuda:0"))
    routes._load_parent_and_restore(model, torch.load(visual.checked(old["inputs"]["parent"]),
                                                   map_location="cpu", weights_only=False))
    parent = audit.load_small_checkpoint(audit.checked(banks["parent"]))["trainable_model"]
    require(audit.checked(banks["parent"]).resolve() == Path(paths["checkpoint"]).resolve(), "fixed parent differs")
    visual.contracts.validate_checkpoint_keys(parent, read(paths["optimizer_audit"]))
    adapted = audit.load_small_checkpoint(audit.checked(banks["adapted"]))["trainable_model"]
    model.load_state_dict(parent, strict=False)
    require(all(torch.equal(model.state_dict()[k].cpu(), v) for k, v in parent.items()), "restore differs")
    routes._replace_route_config(model, public=False)
    install_generation_repair(model)
    install_mask_safe_projector(model.stage2_model.query_model.visual_projector)
    install_regularizer_lifecycle_fix(model)
    model.auxiliary_weight = 0.
    require(all(layer.router.active_noise == 0. for layer in model.moe_controller.layers), "router noise")
    model.requires_grad_(False)
    model.eval()
    set_eval_capacity_factor(model, "token_moe")
    return model, TaskAdapterBank(model, parent, adapted), VisionLanguageCollator(vocabulary)


def generate(model, bank, samples, collator, device, out, banks):
    from scripts.agrimoe_development_repair import sanitize_sample

    sanitized = [sanitize_sample(s, format_question=True) for s in visual.inference_samples(samples)]
    rows = {name: [] for name in ("parent", "adapted", "isolated")}
    provenance = []
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(sanitized), 2):
            subset = sanitized[offset:offset + 2]
            predictions = {}
            for task, name in ((0, "adapted"), (1, "parent")):
                require(bank.activate(task) == name, "bank activation differs")
                with torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else nullcontext():
                    predictions[name] = model.generate(collator(subset).to(device), max_new_tokens=96, min_new_tokens=2)
                require(len(predictions[name]) == len(subset), "generation count drift")
            for index, sample in enumerate(subset):
                sid, task = source._sample_id(sample), source._task_key(sample)
                tid = replay.task_id(task)
                selected = bank_for_task(tid)
                for name in rows:
                    chosen = selected if name == "isolated" else name
                    rows[name].append({"sample_id": sid, "task": task, "prediction": str(predictions[chosen][index])})
                provenance.append({"sample_id": sid, "task": task, "task_id": tid, "bank": selected,
                                   "checkpoint": banks[selected], "batch_offset": offset,
                                   "batch_sample_ids": [source._sample_id(s) for s in subset]})
    for name, values in rows.items():
        write(out / f"{name}_raw.json", {"status": "SEALED", "ordered_id_hash": audit.id_hash([r["sample_id"] for r in values]), "rows": values})
    write(out / "provenance.json", provenance)
    artifacts = [f"{name}_raw.json" for name in rows] + ["provenance.json", "prepare.json", "registration.json"]
    write(out / "prediction_seal.json", {"sealed_before_scoring": True, "new_model_inference": True,
                                         "artifacts": {p: audit.sha256_file(out / p) for p in artifacts}})


def score(out, samples, source_dir):
    seal = read(out / "prediction_seal.json")
    require(seal["sealed_before_scoring"] is True, "seal required before references")
    for name, digest in seal["artifacts"].items():
        audit.checked({"path": str(out / name), "sha256": digest})
    scored = {name: source._score_seal(out / f"{name}_raw.json", samples)
              for name in ("parent", "adapted", "isolated")}
    for name, rows in scored.items():
        write(out / f"{name}_scored.json", rows)
    historical = {name: read(source_dir / path) for name, path in
                  (("parent", "parent_reference.json"), ("adapted", "visual_margin/predictions.json"))}
    reproduced = {name: read(out / f"{name}_raw.json")["rows"] == raw["rows"] for name, raw in historical.items()}
    joint = source._score_seal(source_dir / "joint/predictions.json", samples)
    comparisons = {f"vs_{name}": visual.contracts.compare(rows, scored["isolated"])
                   for name, rows in (("joint", joint), ("parent", scored["parent"]), ("adapted", scored["adapted"]))}
    return {"status": "COMPLETE", "new_model_inference": True, "promote": False,
            "optimizer_updates": 0, "fresh_generations": 512, "samples_per_bank": 256,
            "historical_raw_reproduced": reproduced, "comparisons": comparisons,
            "formal_test_used": False, "native_references_read": False,
            "independent_confirmation": False, "sota_claim_supported": False,
            "limitations": ["Posthoc policy on consumed Development; two checkpoint banks, not one improved checkpoint."]}


def run(config):
    out = Path(config["output_dir"])
    require(not any((out / name).exists() for name in ("run_started.lock", "failure.json", "result.json", "exit_code.txt", "prediction_seal.json")), "run already started/failed/completed")
    prepared, (paths, old, source_dir) = snapshot(config)
    require(read(out / "prepare.json") == prepared and read(out / "registration.json") == config, "prepared/runtime changed")
    resource_guard(config)
    with (out / "run_started.lock").open("x") as stream:
        stream.write(str(os.getpid()))
    def phase(value):
        source._write_json(out / "pipeline_status.json", {"phase": value, "optimizer_updates": 0})
    try:
        phase("STARTED")
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one CUDA device required")
        from scripts.diagnose_agrimoe_supervision import normalized_uuid
        require(normalized_uuid(torch.cuda.get_device_properties(0).uuid) == config["resource"]["gpu_uuid"], "actual CUDA UUID differs")
        apply_allocator_cap(config)
        phase("DATA")
        train, calibration = visual.data(old)
        require(len(train) == 512 and len(calibration) == 256, "original cohort counts required")
        del train
        phase("BUILD")
        model, bank, collator = build(paths, old, prepared["banks"])
        phase("GENERATING")
        generate(model, bank, calibration, collator, torch.device("cuda:0"), out, prepared["banks"])
        phase("SEALED")
        result = score(out, calibration, source_dir)
        result["shared_resource"] = {"gpu_uuid": config["resource"]["gpu_uuid"],
                                     "cuda_allocator_cap_bytes": ALLOCATOR_CAP_BYTES,
                                     "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                                     "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}
        write(out / "result.json", result)
        (out / "exit_code.txt").write_text("0\n")
        phase("COMPLETE")
        return result
    except BaseException as exc:
        write(out / "failure.json", {"status": "FAILED", "error_type": type(exc).__name__, "message": str(exc)})
        phase("FAILED")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    args = parser.parse_args()
    try:
        (prepare if args.mode == "prepare" else run)(read(args.config))
    except RuntimeError as exc:
        if str(exc).startswith("RESOURCE_UNAVAILABLE"):
            parser.exit(2, f"{exc}\n")
        raise


if __name__ == "__main__":
    main()
