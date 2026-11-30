"""Bounded single-arm LoRA worker; controlled by the dual-GPU scale launcher."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from agrimoe.data.stage4_cache import atomic_write_json
from scripts import agrimoe_lora_scale_data_v1 as data
from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import compare_agrimoe_short_decode_v1 as d
from scripts import train_agrimoe_content_replay_sft_v3 as strict
from scripts import train_agrimoe_direct_residual_formal_v1 as training
from scripts.agrimoe_accumulated_step_v1 import AccumulatedStepAudit
from scripts.agrimoe_arm_integrity_v1 import assert_arm_integrity, capture_arm_integrity
from scripts.agrimoe_plant_answer_pack_v1 import entity_record, visual_sha
from scripts.agrimoe_training_targets_v1 import training_batch
from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract
from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint, tree_digest
from scripts.run_agrimoe_track_b import seed_everything
from scripts.train_agrimoe_mean_residual_v1 import Requests

ROOT = Path(__file__).resolve().parents[1]
TRIAL = "agrimoe_lora_data_scale_20261105_gpu01_v1"
GPU_UUIDS = {
    "control": "GPU-cda6fe81-63da-c256-362d-226bd355b6e1",
    "candidate": "GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25",
}


def continuation_protocol(c):
    if c.get("schema") == "agrimoe.cddm_sampling.v1":
        from scripts import agrimoe_cddm_sampling_v1 as sampling

        return sampling
    if c.get("schema") in {"agrimoe.plant_name_sampling.v1", "agrimoe.plant_species_loss.v1"}:
        from scripts import agrimoe_plant_name_sampling_v1 as names

        return names
    return None


def registered_gpus(c):
    if c["schema"] == "agrimoe.cddm_sampling.v1":
        return continuation_protocol(c).registered_gpus(c)
    if c["schema"] == "agrimoe.plant_species_loss.v1":
        from scripts import agrimoe_plant_species_loss_v1 as species

        return species.GPU_UUIDS
    if c["schema"] == "agrimoe.plant_name_sampling.v1":
        from scripts import agrimoe_plant_name_sampling_v1 as names

        return names.GPU_UUIDS
    if c["schema"] == "agrimoe.lora_balance_run.v2":
        from scripts import agrimoe_lora_balance_v2 as balance

        return balance.GPU_UUIDS
    return GPU_UUIDS


def requires_idle_gpu(c, arm):
    """GPU sharing is scoped to the explicitly registered GPU4 candidate only."""
    if c.get("schema") == "agrimoe.cddm_sampling.v1":
        protocol = continuation_protocol(c)
        return not (c["experiment_id"] == protocol.SHARED_RUN and arm == "candidate")
    return c["resource"]["require_no_compute_apps"]


def validate(c, ready=False):
    if c["schema"] == "agrimoe.cddm_sampling.v1":
        return continuation_protocol(c).validate(c, ready)
    if c["schema"] == "agrimoe.plant_species_loss.v1":
        from scripts import agrimoe_plant_species_loss_v1 as species

        return species.validate(c, ready)
    if c["schema"] == "agrimoe.plant_name_sampling.v1":
        from scripts import agrimoe_plant_name_sampling_v1 as names

        return names.validate(c, ready)
    if c["schema"] == "agrimoe.lora_balance_run.v2":
        from scripts import agrimoe_lora_balance_v2 as balance

        return balance.validate(c, ready)
    if c["schema"] == "agrimoe.lora_balance_run.v1":
        from scripts import agrimoe_lora_balance_v1 as balance

        return balance.validate(c, ready)
    d.require(
        c["schema"] == "agrimoe.lora_scale_run.v1"
        and c["experiment_id"] == TRIAL
        and c["seed"] == data.SEED,
        "Registered scale identity",
    )
    draft = d.read(d.checked(ROOT, c["proposal"]))
    d.require(
        c["training"] == draft["training"]
        and c["generation"] == draft["generation"]
        and c["budget"] == draft["proposed_budget_not_authorization"],
        "Fixed science and dual-arm budget",
    )
    d.require(
        c["checkpoint"] == draft["parent_checkpoint"]
        and c["scorer"] == draft["evaluation"]["scorer"],
        "Original parent/scorer",
    )
    r = c["resource"]
    d.require(
        r["gpu_uuids"] == GPU_UUIDS
        and r["allocator_cap_bytes"] == 20 * 1024**3
        and r["minimum_free_bytes"] == 24000 * 1024**2
        and r["require_no_compute_apps"] is True,
        "User-selected GPUs0/1 with clean startup",
    )
    d.require(
        c["output_dir"] == "outputs/" + TRIAL and c["checkpoint_interval_updates"] == 256,
        "Fresh output and fixed periodic checkpoint interval",
    )
    d.require(
        c["scope"]["test_access"] is False
        and c["scope"]["native_access"] is False
        and c["scope"]["automatic_next_stage"] is False
        and c["scope"]["development"] == 2283,
        "Train/consumed Development only",
    )
    if ready:
        d.require(
            c["execution_enabled"] is True
            and c["approved_by_user"] is True
            and bool(c["authorization_reference"])
            and d.sha(c["source_tree_sha256"])
            and c["prepared_data"] is not None,
            "Committed authorized execution required",
        )
    return ROOT / c["output_dir"]


def checkpoint(path, payload):
    with Path(path).open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    evidence.sync_directory(Path(path).parent)


def seal_directory(out, name, files):
    d.require(
        len(files) == len(set(files)) and all((out / n).is_file() for n in files),
        "Complete unique seal members required",
    )
    evidence.durable_json(out / name, {n: d.digest(out / n) for n in files})


def verify_seal(out, name, expected=None):
    seal = d.read(out / name)
    d.require(
        bool(seal)
        and (expected is None or set(seal) == set(expected))
        and all(
            Path(n).is_absolute() is False and ".." not in Path(n).parts and d.digest(out / n) == h
            for n, h in seal.items()
        ),
        "Sealed evidence drift",
    )
    return seal


def append_json(stream, value):
    stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def sync_stream(stream):
    stream.flush()
    os.fsync(stream.fileno())


def optimizer_states(model, optimizer, names):
    parameters = dict(model.named_parameters())
    return {
        n: {
            k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
            for k, v in optimizer.state.get(parameters[n], {}).items()
        }
        for n in names
    }


def train(
    model,
    names,
    samples,
    batches,
    observed,
    arm,
    semantic,
    out,
    parent,
    collator,
    device="cuda:0",
    bindings=None,
    resume=None,
    loss_weighting=None,
):
    completed, position = 0, 0
    if resume is not None:
        from scripts.agrimoe_lora_resume_state_v1 import load_bank

        completed, position = load_bank(model, names, parent, resume, batches, out, bindings)
    parameters = dict(model.named_parameters())
    optimizer = torch.optim.AdamW(
        [parameters[n] for n in names], lr=1e-5, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8
    )
    stepper = AccumulatedStepAudit(model, optimizer, names)
    table_hashes = {k: fingerprint({"table": v}) for k, v in semantic["tables"].items()}
    if resume is not None:
        from scripts.agrimoe_lora_resume_state_v1 import restore_optimizer, restore_rng

        counters = restore_optimizer(model, optimizer, stepper, names, resume)
        restore_rng(resume, device)
        evidence.durable_json(
            out / "resume_state.json",
            {
                "completed_updates": completed,
                "data_position": position,
                "model_exact": evidence.exact_tree(
                    {n: model.state_dict()[n] for n in parent}, resume["trainable_model"]
                ),
                "optimizer_exact": True,
                "optimizer_parameter_steps": counters,
                "rng_exact": True,
                "execution": evidence.execution_snapshot(),
            },
        )
    reports = []
    (out / "checkpoints").mkdir(exist_ok=resume is not None)
    # These append-only receipts survive an OOM or signal even before the phase seal.
    with (
        (out / "target_receipts.jsonl").open("a" if resume is not None else "x") as receipt,
        (out / "reports.jsonl").open("a" if resume is not None else "x") as report_file,
    ):
        for indices in batches[completed:]:

            def losses():
                nonlocal position
                for index in indices:
                    sample = samples[index]
                    batch = training_batch([sample], collator)
                    d.require(
                        torch.equal(batch.stage2.visual_tokens[0], sample.stage2.visual_tokens),
                        "Train visual tensor changed",
                    )
                    batch = batch.to(device)
                    entity = entity_record(sample)
                    auxiliary, target_index, table_sha = None, None, None
                    if entity and entity["entity"] in semantic["spec"]["classes"][entity["source"]]:
                        source = entity["source"]
                        target_index = semantic["spec"]["classes"][source].index(entity["entity"])
                        auxiliary = (semantic["tables"][source].to(device), target_index)
                        table_sha = table_hashes[source]
                    observed.begin("train", arm, "correct", position)
                    context = (
                        torch.autocast("cuda", dtype=torch.bfloat16)
                        if str(device).startswith("cuda")
                        else nullcontext()
                    )
                    with torch.enable_grad(), context:
                        weight_args = {}
                        if loss_weighting is not None:
                            from scripts.agrimoe_plant_species_loss_v1 import ce_weight

                            weight_args["ce_weight"] = ce_weight(
                                arm,
                                sample.stage2.sample_id.split("::", 1)[0],
                                sample.stage2.semantics.task_id,
                                loss_weighting,
                            )
                        loss, details = training._ce_loss(
                            model, batch, (sample.answer,), auxiliary, **weight_args
                        )
                    observed.end()
                    append_json(
                        receipt,
                        {
                            "position": position,
                            "sample_id": sample.stage2.sample_id,
                            "answer_token_ids": details["answer_token_ids"][0],
                            "visual_sha256": visual_sha(sample),
                            "semantic_target": target_index,
                            "table_sha256": table_sha,
                            **{k: details[k] for k in ("ce", "auxiliary", "total")},
                            **(
                                {"ce_weight": details["ce_weight"]}
                                if loss_weighting is not None
                                else {}
                            ),
                        },
                    )
                    position += 1
                    yield loss

            report = stepper.step(losses, micro_count=len(indices))
            by_id = {id(parameters[n]): n for n in names}
            report["optimizer_groups"] = [
                {
                    "names": [by_id[id(p)] for p in g["params"]],
                    "lr": g["lr"],
                    "weight_decay": g["weight_decay"],
                    "betas": list(g["betas"]),
                    "eps": g["eps"],
                }
                for g in optimizer.param_groups
            ]
            reports.append(report)
            append_json(report_file, report)
            sync_stream(receipt)
            sync_stream(report_file)
            training.progress(
                out,
                "training",
                arm=arm,
                step=report["step"],
                total_steps=len(batches),
                completed=position,
                total=sum(map(len, batches)),
            )
            if report["step"] % 256 == 0 or report["step"] == len(batches):
                import numpy as np

                payload = {
                    "trainable_model": {n: model.state_dict()[n].detach().cpu() for n in parent},
                    "optimizer_states": optimizer_states(model, optimizer, names),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "completed_updates": report["step"],
                    "data_position": position,
                    "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": (
                        torch.cuda.get_rng_state() if str(device).startswith("cuda") else None
                    ),
                    "bindings": bindings,
                    "target_receipts_sha256": d.digest(out / "target_receipts.jsonl"),
                    "reports_sha256": d.digest(out / "reports.jsonl"),
                    "automatic_resume": False,
                }
                name = f"checkpoints/update{report['step']:06d}.pt"
                checkpoint(out / name, payload)
                evidence.durable_json(
                    out / (name + ".sha256.json"),
                    {
                        "sha256": d.digest(out / name),
                        "completed_updates": report["step"],
                        "data_position": position,
                    },
                )
                atomic_write_json(
                    out / "latest_checkpoint.json",
                    {"path": name, "completed_updates": report["step"], "data_position": position},
                )
                strict.require_strict_snapshot(evidence.execution_snapshot())
    return optimizer_states(model, optimizer, names)


def generate(model, collator, crop, blind, dev, label, arm, observed, out):
    model.requires_grad_(False).eval()
    for p in model.parameters():
        p.grad = None
    before, controls = fingerprint(model.state_dict()), runtime_contract(model)
    seed_everything(data.SEED)
    start = evidence.execution_snapshot()
    rows, inputs = [], []
    for i, sample in enumerate(dev):
        batch = collator(crop.base.blind([sample])).to("cuda:0")
        blind.assert_label_blind(batch)
        d.require(
            batch.answers == ("__INFERENCE_ONLY__",)
            and torch.equal(batch.stage2.visual_tokens[0].cpu(), sample.stage2.visual_tokens),
            "Original label-blind generation input",
        )
        crop.mode_guard(model)
        inputs.append(
            {
                "visual_sha256": visual_sha(sample),
                "prompt_sha256": d.prompt_hash(batch.questions[0]),
            }
        )
        observed.begin("gen", "baseline" if label == "baseline" else arm, "correct", i)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            answer = model.generate(batch, max_new_tokens=96, min_new_tokens=1)
        observed.end()
        d.require(len(answer) == 1 and isinstance(answer[0], str), "Generation shape")
        rows.append({"sample_id": sample.stage2.sample_id, "prediction": answer[0]})
        if (i + 1) % 25 == 0 or i + 1 == len(dev):
            training.progress(
                out, "generation", arm=arm, condition=label, completed=i + 1, total=len(dev)
            )
    evidence.durable_json(out / (label + "_predictions.json"), rows)
    evidence.durable_json(out / (label + "_inputs.json"), inputs)
    evidence.durable_json(
        out / (label + "_runtime.json"),
        {
            "before_model": before,
            "after_model": fingerprint(model.state_dict()),
            "before_controls": controls,
            "after_controls": runtime_contract(model),
            "before_execution": start,
            "after_execution": evidence.execution_snapshot(),
        },
    )
    d.require(
        before == fingerprint(model.state_dict()) and controls == runtime_contract(model),
        "Generation changed frozen model/runtime",
    )
    strict.require_strict_snapshot(start)
    strict.require_strict_snapshot(evidence.execution_snapshot())


def worker(c, path, arm):
    from scripts.agrimoe_deterministic_update_v1 import strict_determinism
    from scripts.diagnose_agrimoe_supervision import normalized_uuid

    root = validate(c, True)
    gpus = registered_gpus(c)
    out = root / arm
    d.require(os.environ.get("AGRIMOE_SCALE_WORKER") == str(out), "Controller required")
    fd = int(os.environ.get("AGRIMOE_SCALE_LEASE", "-1"))
    held, wanted = os.fstat(fd), (root / "launcher.lock").stat()
    d.require(
        (held.st_dev, held.st_ino) == (wanted.st_dev, wanted.st_ino)
        and tree_digest() == c["source_tree_sha256"]
        and d.digest(path) == d.digest(root / "registration.json"),
        "Lease/config/source identity",
    )
    if c["schema"] in {"agrimoe.plant_species_loss.v1", "agrimoe.cddm_sampling.v1"}:
        from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

        check_gpu_resource(
            {
                "gpu_uuid": gpus[arm],
                "min_free_bytes": c["resource"]["minimum_free_bytes"],
                "require_no_compute_apps": requires_idle_gpu(c, arm),
            }
        )
    props = torch.cuda.get_device_properties(0)
    d.require(
        torch.cuda.device_count() == 1 and normalized_uuid(props.uuid) == gpus[arm],
        "Actual bound GPU UUID",
    )
    torch.cuda.set_per_process_memory_fraction(20 * 1024**3 / props.total_memory)
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(1)
    with strict_determinism():
        ready, directory, records, plans = data.prepared(c)
        source, record, original, train_samples, dev, refs = data.base_inputs(c)
        samples = data.Samples(records, train_samples, d.read(directory / "chunk_hashes.json"))
        model, collator, crop, blind = d.load_model(source, record, Path(c["asset_root"]))
        assets = Path(c["asset_root"])
        parent = torch.load(
            d.checked(assets, c["checkpoint"]), map_location="cpu", weights_only=False
        )["trainable_model"]
        protocol = continuation_protocol(c)
        if protocol is not None:
            parent = protocol.restore_parent(c, model)
        pc = d.read(d.checked(assets, original["parent_registration"]))
        roles = d.read(d.checked(assets, pc["bindings"]["optimizer_audit"]))["trainable_names"]
        semantic = torch.load(
            d.checked(assets, c["semantic_targets"]), map_location="cpu", weights_only=False
        )
        initial_full = fingerprint(model.state_dict())
        checkpoint(out / "initial_bank.pt", {"trainable_model": parent})
        evidence.durable_json(
            out / "setup.json",
            {
                "initial_full": initial_full,
                "execution": evidence.execution_snapshot(),
                "gpu_uuid": gpus[arm],
                "prepared_data_sha256": c["prepared_data"]["sha256"],
            },
        )
        with Requests(model, out / "partial_request_trace.json") as observed:
            generate(model, collator, crop, blind, dev, "baseline", arm, observed, out)
            seal_directory(
                out,
                "baseline_seal.json",
                [
                    "setup.json",
                    "baseline_predictions.json",
                    "baseline_inputs.json",
                    "baseline_runtime.json",
                ],
            )
            training.progress(out, "waiting_for_baseline_validation", arm=arm)
            deadline = time.monotonic() + c["budget"]["seconds_per_worker"]
            release = (
                out / "baseline_release.json"
                if c.get("execution", {}).get("mode") == "serial_arms"
                else root / "baseline_barrier.json"
            )
            while not release.exists():
                d.require(time.monotonic() < deadline, "Baseline barrier timeout")
                time.sleep(2)
            barrier = d.read(release)
            d.require(
                barrier["baseline_seals"][arm] == d.digest(out / "baseline_seal.json")
                and barrier["config_sha256"] == d.digest(path),
                "Controller baseline release",
            )
            names = strict.select_arm(model, roles, arm, parent)
            d.require(
                sum(dict(model.named_parameters())[n].numel() for n in names) == 3686400,
                "LoRA parameter count",
            )
            integrity = capture_arm_integrity(model, names)
            before_execution = evidence.execution_snapshot()
            seed_everything(data.SEED)
            states = train(
                model,
                names,
                samples,
                plans[arm],
                observed,
                arm,
                semantic,
                out,
                parent,
                collator,
                loss_weighting=(
                    c["loss_weighting"] if c["schema"] == "agrimoe.plant_species_loss.v1" else None
                ),
                bindings={
                    "config_sha256": d.digest(path),
                    "source_tree_sha256": c["source_tree_sha256"],
                    "prepared_data": c["prepared_data"],
                    "checkpoint": c["checkpoint"],
                    **(
                        {
                            "continuation_parent": c["continuation_parent"],
                            **(
                                {"loss_weighting": c["loss_weighting"]}
                                if c["schema"] == "agrimoe.plant_species_loss.v1"
                                else {}
                            ),
                        }
                        if protocol is not None
                        else {}
                    ),
                },
            )
            bank = {n: model.state_dict()[n].detach().cpu() for n in parent}
            checkpoint(out / "final.pt", {"trainable_model": bank, "optimizer_states": states})
            after = assert_arm_integrity(model, integrity)
            evidence.durable_json(
                out / "training_runtime.json",
                {
                    "initial_full": initial_full,
                    "active_names": names,
                    "frozen_before": integrity["frozen_sha256"],
                    "frozen_after": after["frozen_sha256"],
                    "controls_before": integrity["controls"],
                    "controls_after": after["controls"],
                    "active_before": fingerprint({n: parent[n] for n in names}),
                    "active_after": fingerprint({n: bank[n] for n in names}),
                    "active_parameter_count": 3686400,
                    "before_execution": before_execution,
                    "after_execution": evidence.execution_snapshot(),
                },
            )
            seal_directory(
                out,
                "training_seal.json",
                ["final.pt", "target_receipts.jsonl", "reports.jsonl", "training_runtime.json"],
            )
            generate(model, collator, crop, blind, dev, "final", arm, observed, out)
            evidence.durable_json(out / "request_trace.json", observed.records)
        evidence.durable_json(
            out / "runtime.json",
            {
                "gpu_uuid": gpus[arm],
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "execution": evidence.execution_snapshot(),
            },
        )
        d.require(tree_digest() == c["source_tree_sha256"], "Source changed during execution")
        fixed = [
            str(p.relative_to(out))
            for p in sorted(out.rglob("*"))
            if p.is_file() and p.name not in {"run.log", "progress.json", "latest_checkpoint.json"}
        ]
        seal_directory(out, "measurement_seal.json", fixed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--arm", choices=data.ARMS, required=True)
    args = parser.parse_args()
    d.require(d.digest(args.config) == args.config_sha256, "Frozen worker registration")
    worker(d.read(args.config), args.config, args.arm)


if __name__ == "__main__":
    main()
