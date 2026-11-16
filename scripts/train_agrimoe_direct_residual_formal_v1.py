"""Formal Train-only direct-residual worker with sealed Development predictions.

Execution requires a committed registration and explicit resource authorization.
A null authorized wall limit means finish the finite registered workload, not
retry or add epochs. Failed workers never produce successful receipts or metrics.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from scripts import agrimoe_formal_residual_v1 as contract

ROOT = contract.ROOT


def progress(out, phase, **counts):
    from agrimoe.data.stage4_cache import atomic_write_json

    value = {"phase": phase, "updated_unix": time.time(), **counts}
    atomic_write_json(out / "progress.json", value)
    if counts.get("completed", 0) % 25 == 0 or counts.get("step", 0) % 10 == 0:
        print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


def _load_cache(config):
    from agrimoe.data.mmap_cache import load_private_mmap_cache

    audit_path = contract.checked(config["cache"]["audit"])
    cache_path = contract.checked(config["cache"])
    audit = contract.read(audit_path)
    contract.require(
        audit.get("status") == "PASS" and audit.get("sealed_test_used") is False,
        "Formal cache audit is not a Train/Calibration-only pass",
    )
    contract.require(
        audit.get("cache_sha256") == config["cache"]["sha256"],
        "Formal cache hash",
    )
    cache = load_private_mmap_cache(cache_path)
    contract.require(
        set(cache) == {"format_version", "provenance", "train", "calibration"},
        "Unexpected formal cache partitions",
    )
    contract.require(
        len(cache["train"]) == 23999 and len(cache["calibration"]) == 2283, "Formal cache counts"
    )
    contract.require(
        cache["provenance"]["selection"]["sealed_test_used"] is False,
        "Cache provenance crossed Test boundary",
    )
    return cache


def _ce_loss(model, batch, expected_answers, semantic=None, *, ce_weight=None):
    from agrimoe.models.language.qwen_bridge import per_sample_causal_language_loss
    from scripts.agrimoe_training_targets_v1 import assert_causal_targets, assert_original_answers

    assert_original_answers(batch.answers, expected_answers)
    predictions = model.stage2_model(batch.stage2)["predictions"]
    visual, mask = model._prepare_visual_prefix(predictions)
    inputs, attention, labels = model._language_inputs(visual, mask, batch.questions, batch.answers)
    actual = assert_causal_targets(labels, model.tokenizer, expected_answers, 256)
    route = (
        model.moe_controller.route(
            batch.stage2,
            predictions["pooled_query"],
            decoder_visual_summary=model._decoder_visual_summary(batch, predictions),
            decoder_expert_features=model._decoder_expert_features(batch, predictions),
        )
        if model.moe_controller is not None
        else nullcontext()
    )
    with route:
        logits = model.language_model(
            inputs_embeds=inputs, attention_mask=attention, use_cache=False
        ).logits
    ce = per_sample_causal_language_loss(logits, labels).mean()
    from scripts.agrimoe_visual_semantic_targets_v1 import alignment_loss

    auxiliary = alignment_loss(visual, mask, semantic[0], semantic[1]) if semantic else ce * 0
    if ce_weight is None:
        loss = ce + 0.1 * auxiliary
    else:
        import math

        contract.require(
            type(ce_weight) in (int, float) and math.isfinite(ce_weight) and ce_weight > 0,
            "Finite positive CE weight",
        )
        loss = ce * ce_weight + 0.1 * auxiliary
    return loss, {
        "ce": float(ce.detach()),
        "auxiliary": float(auxiliary.detach()),
        "total": float(loss.detach()),
        "answer_token_ids": actual,
        **({"ce_weight": ce_weight} if ce_weight is not None else {}),
    }


def _active_names(model, roles, arm, parent):
    # The protocol exposes the actual residual parameter through the shared bounded module.
    from scripts import agrimoe_direct_residual_protocol_v4 as old

    if arm == "control":
        names = list(roles["bridge"]) + list(roles["lora"])
    else:
        names = list(roles["bridge"]) + list(roles["lora"]) + [old.shared.prior.EXTRA_NAME]
    parameters = dict(model.named_parameters())
    contract.require(
        set(names) <= set(parent) and set(names) <= set(parameters), "Formal parameter whitelist"
    )
    model.requires_grad_(False)
    for name in names:
        parameters[name].requires_grad_(True)
    return names


def train_arm(
    model,
    names,
    samples,
    collator,
    requests,
    arm,
    seed,
    device,
    spec,
    tables,
    batches=None,
    on_step=None,
):
    from scripts import agrimoe_direct_residual_protocol_v4 as old
    from scripts.agrimoe_accumulated_step_v1 import AccumulatedStepAudit
    from scripts.agrimoe_training_targets_v1 import training_batch

    parameters = dict(model.named_parameters())
    shared = [n for n in names if n != old.shared.prior.EXTRA_NAME]
    groups = [{"params": [parameters[n] for n in shared], "lr": 1e-5}]
    if old.shared.prior.EXTRA_NAME in names:
        groups.append({"params": [parameters[old.shared.prior.EXTRA_NAME]], "lr": 1e-3})
    optimizer = torch.optim.AdamW(groups, lr=1e-5, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    order = batches if batches is not None else contract.schedule(seed, len(samples), 4, 128)
    from scripts.agrimoe_plant_answer_pack_v1 import entity_record, visual_sha

    table_hashes = {
        key: old.shared.legacy.fingerprint({"table": value}) for key, value in tables.items()
    }
    stepper = AccumulatedStepAudit(model, optimizer, names)
    reports, receipts = [], []
    position = 0
    for batch_indices in order:

        def losses():
            nonlocal position
            for index in batch_indices:
                sample = samples[index]
                batch = training_batch([sample], collator)
                contract.require(
                    torch.equal(batch.stage2.visual_tokens[0], sample.stage2.visual_tokens),
                    "Actual Train visual changed",
                )
                batch = batch.to(device)
                record = entity_record(sample)
                semantic = None
                target = None
                table_sha = None
                if record and record["entity"] in spec["classes"][record["source"]]:
                    source = record["source"]
                    target = spec["classes"][source].index(record["entity"])
                    semantic = (tables[source].to(device), target)
                    table_sha = table_hashes[source]
                requests.begin("train", arm, "correct", position)
                context = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if str(device).startswith("cuda")
                    else nullcontext()
                )
                with torch.enable_grad(), context:
                    loss, details = _ce_loss(model, batch, (sample.answer,), semantic)
                requests.end()
                receipts.append(
                    {
                        "position": position,
                        "sample_id": sample.stage2.sample_id,
                        "answer_token_ids": details["answer_token_ids"][0],
                        "semantic_target": target,
                        "table_sha256": table_sha,
                        "visual_sha256": visual_sha(sample),
                        "ce": details["ce"],
                        "auxiliary": details["auxiliary"],
                        "total": details["total"],
                    }
                )
                position += 1
                yield loss

        report = stepper.step(losses, micro_count=len(batch_indices))
        by_id = {id(parameters[n]): n for n in names}
        report["optimizer_groups"] = [
            {
                "names": [by_id[id(v)] for v in group["params"]],
                "lr": group["lr"],
                "weight_decay": group["weight_decay"],
                "betas": list(group["betas"]),
                "eps": group["eps"],
            }
            for group in optimizer.param_groups
        ]
        reports.append(report)
        if on_step is not None:
            on_step(report["step"], position)
    states = {
        n: {
            k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
            for k, v in optimizer.state.get(parameters[n], {}).items()
        }
        for n in names
    }
    return reports, receipts, states


def _generation_sample(sample, condition, donors, crop):
    if condition == "correct":
        return sample
    if condition == "zero_visual":
        return crop.base.transform_stage2_sample(sample, "zero_visual")
    donor = donors[sample.stage2.sample_id]
    return crop.base.transform_stage2_sample(sample, "wrong_visual", source=donor)


def worker(config, trial, config_path, config_sha, out):
    contract.validate(config, ready=True)
    contract.require(
        os.environ.get("AGRIMOE_FORMAL_WORKER") == str(out)
        and os.environ.get("CUDA_VISIBLE_DEVICES") == trial["gpu_uuid"],
        "Launcher required",
    )
    fd = int(os.environ.get("AGRIMOE_FORMAL_LEASE_FD", "-1"))
    contract.require(fd >= 0, "Inherited launcher lease required")
    held, expected = os.fstat(fd), (out / "launcher.lock").stat()
    contract.require(
        (held.st_dev, held.st_ino) == (expected.st_dev, expected.st_ino), "Launcher lease inode"
    )
    contract.require(
        contract.digest(config_path) == config_sha
        and contract.digest(out / "registration.json") == config_sha,
        "Worker config changed",
    )
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest

    contract.require(tree_digest() == config["source_tree_sha256"], "Worker source changed")
    controller = contract.controller_provenance(config, config_sha)
    pro = contract.read(out / "provenance.json")
    contract.require(all(pro[k] == v for k, v in controller.items()), "Worker controller changed")
    from scripts.diagnose_agrimoe_supervision import normalized_uuid

    properties = torch.cuda.get_device_properties(0)
    contract.require(
        torch.cuda.device_count() == 1 and normalized_uuid(properties.uuid) == trial["gpu_uuid"],
        "Actual GPU",
    )
    torch.cuda.set_per_process_memory_fraction(
        config["resource"]["allocator_cap_bytes"] / properties.total_memory
    )
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(1)
    from scripts.run_agrimoe_track_b import seed_everything

    seed_everything(trial["seed"])
    progress(out, "loading_cache", seed=trial["seed"])
    cache = _load_cache(config)
    progress(out, "loading_parent", seed=trial["seed"])
    from scripts import agrimoe_direct_residual_protocol_v4 as old

    parent_config = contract.read(contract.checked(config["parent_registration"]))
    old.validate(parent_config, True)
    model, parent, collator, legacy_pack, crop, blind = old.shared.load_parent(parent_config)
    model = model.to("cuda:0")
    roles = old.shared.read(
        old.shared.legacy.checked(parent_config["bindings"]["optimizer_audit"])
    )["trainable_names"]
    train, development = list(cache["train"]), list(cache["calibration"])
    contract.validate_samples(train, development)
    from scripts.agrimoe_arm_integrity_v1 import assert_arm_integrity, capture_arm_integrity
    from scripts.agrimoe_visual_semantic_targets_v1 import build_spec, build_tables

    spec = build_spec(legacy_pack["metadata"]["train"], model.tokenizer)
    with torch.no_grad():
        tables = build_tables(
            spec,
            lambda ids: (
                model.language_model.get_input_embeddings()(torch.tensor(ids, device="cuda:0"))
                .detach()
                .float()
                .cpu()
            ),
        )
    torch.save({"spec": spec, "tables": tables}, out / "private_semantic_targets.pt")
    donors = {sid: development[index] for sid, index in contract.donor_indices(development).items()}
    from scripts.train_agrimoe_mean_residual_v1 import Requests

    raw, reports, receipts, runtime = {}, {}, {}, {}
    torch.save(
        {
            "trainable_model": {n: v.detach().cpu().clone() for n, v in parent.items()},
            "initial_fingerprint": old.shared.legacy.fingerprint(parent),
        },
        out / "initial_bank.pt",
    )
    references = contract.reference_rows(development)
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha

    visual_receipts = []
    with Requests(model, out / "partial_request_trace.json") as requests:

        def generate(arm, condition):
            progress(
                out, "generation", arm=arm, condition=condition, completed=0, total=len(development)
            )
            rows = []
            for i, sample in enumerate(development):
                value = _generation_sample(sample, condition, donors, crop)
                batch = collator(crop.base.blind([value])).to("cuda:0")
                blind.assert_label_blind(batch)
                contract.require(
                    torch.equal(batch.stage2.visual_tokens[0].cpu(), value.stage2.visual_tokens),
                    "Generation visual changed",
                )
                visual_receipts.append(
                    {
                        "arm": arm,
                        "condition": condition,
                        "position": i,
                        "sample_id": sample.stage2.sample_id,
                        "visual_sha256": visual_sha(value),
                    }
                )
                crop.mode_guard(model)
                requests.begin("gen", arm, condition, i)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    answer = model.generate(batch, max_new_tokens=96, min_new_tokens=2)
                requests.end()
                contract.require(
                    len(answer) == 1 and isinstance(answer[0], str), "Generation shape"
                )
                rows.append({"sample_id": sample.stage2.sample_id, "prediction": answer[0]})
                if (i + 1) % 25 == 0 or i + 1 == len(development):
                    progress(
                        out,
                        "generation",
                        arm=arm,
                        condition=condition,
                        completed=i + 1,
                        total=len(development),
                    )
            raw[f"{arm}_{condition}"] = rows

        seed_everything(trial["seed"])
        initial_full = old.shared.legacy.fingerprint(model.state_dict())
        generate("parent", "correct")
        for arm in ("control", "candidate"):
            model.requires_grad_(False)
            for parameter in model.parameters():
                parameter.grad = None
            model.load_state_dict(parent, strict=False)
            contract.require(
                old.shared.legacy.fingerprint(model.state_dict()) == initial_full, "Common parent"
            )
            names = _active_names(model, roles, arm, parent)
            model.eval()
            integrity = capture_arm_integrity(model, names)
            active_before = old.shared.legacy.fingerprint({n: model.state_dict()[n] for n in names})
            seed_everything(trial["seed"])
            progress(out, "training", arm=arm, step=0, total_steps=752, completed=0, total=95996)
            reports[arm], receipts[arm], states = train_arm(
                model,
                names,
                train,
                collator,
                requests,
                arm,
                trial["seed"],
                "cuda:0",
                spec,
                tables,
                on_step=lambda step, count: progress(
                    out,
                    "training",
                    arm=arm,
                    step=step,
                    total_steps=752,
                    completed=count,
                    total=95996,
                ),
            )
            assert_arm_integrity(model, integrity)
            runtime[arm] = {
                "active_names": names,
                "optimizer_steps": len(reports[arm]),
                "sample_exposures": sum(r["backward_calls"] for r in reports[arm]),
                "frozen_before": integrity["frozen_sha256"],
                "frozen_after": integrity["frozen_sha256"],
                "initial_full": initial_full,
                "active_before": active_before,
                "active_after": old.shared.legacy.fingerprint(
                    {n: model.state_dict()[n] for n in names}
                ),
            }
            torch.save(
                {
                    "trainable_model": {n: model.state_dict()[n].detach().cpu() for n in parent},
                    "optimizer_states": states,
                },
                out / f"{arm}.pt",
            )
            model.requires_grad_(False)
            for condition in ("correct", "zero_visual", "wrong_visual"):
                generate(arm, condition)
            contract.require(
                old.shared.legacy.fingerprint(
                    {n: v for n, v in model.state_dict().items() if n not in names}
                )
                == integrity["frozen_sha256"],
                "Evaluation changed frozen state",
            )
        trace = requests.records
    contract.write(
        out / "private_training.json",
        {
            "reports": reports,
            "target_receipts": receipts,
            "order": [
                index
                for batch in contract.schedule(trial["seed"], len(train), 4, 128)
                for index in batch
            ],
            "train_count": len(train),
            "sample_exposures": 95996,
        },
    )
    contract.write(out / "private_visual_receipts.json", visual_receipts)
    contract.write(out / "private_predictions.json", raw)
    contract.write(out / "private_references.json", references)
    contract.write(out / "private_donors.json", {k: v.stage2.sample_id for k, v in donors.items()})
    contract.write(out / "request_trace.json", trace)
    budget = contract.validate_trace(trace, contract.schedule(trial["seed"]), len(development))
    contract.write(
        out / "runtime.json",
        {
            "arms": runtime,
            **budget,
            "gpu_uuid": trial["gpu_uuid"],
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
    )
    contract.require(tree_digest() == config["source_tree_sha256"], "Source changed during worker")
    contract.seal(out)
    progress(
        out,
        "sealed",
        optimizer_updates=budget["optimizer_updates"],
        backward_calls=budget["backward_calls"],
    )


def run(config, trial, config_path, config_sha, authorize_uuid):
    contract.validate(config, ready=True)
    contract.require(authorize_uuid == trial["gpu_uuid"], "Explicit GPU UUID required")
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    _clean_git(ROOT, ["agrimoe", "scripts", "tests", "configs"])
    contract.require(tree_digest() == config["source_tree_sha256"], "Source not frozen")
    contract.require(contract.digest(config_path) == config_sha, "Config changed")
    controller = contract.controller_provenance(config, config_sha)
    _clean_git(
        ROOT.parent / "autoresearch",
        [config["controller_plan"].split("/", 2)[-1], "workflow.json", "program.md"],
    )

    check_gpu_resource(
        {
            "gpu_uuid": trial["gpu_uuid"],
            "min_free_bytes": config["resource"]["minimum_free_bytes"],
            "require_no_compute_apps": False,
        }
    )
    out = ROOT / config["output_root"] / trial["trial_id"]
    contract.require(not out.exists(), "No overwrite/retry")
    out.mkdir(parents=True)
    started = time.monotonic()
    (out / "registration.json").write_bytes(config_path.read_bytes())
    pro = {
        "config_sha256": config_sha,
        "source_tree_sha256": config["source_tree_sha256"],
        "trial": trial,
        **controller,
        "project_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    }
    contract.write(out / "provenance.json", pro)
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {"GITHUB_TOKEN", "GH_TOKEN", "OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
    }
    env.update(
        CUDA_VISIBLE_DEVICES=trial["gpu_uuid"],
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        AGRIMOE_FORMAL_WORKER=str(out),
    )
    cmd = [
        sys.executable,
        "-m",
        "scripts.train_agrimoe_direct_residual_formal_v1",
        "--mode",
        "worker",
        "--config",
        str(config_path),
        "--trial-id",
        trial["trial_id"],
        "--config-sha256",
        config_sha,
    ]
    code = None
    try:
        with (out / "launcher.lock").open("x") as lease, (out / "run.log").open("x") as log:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            env["AGRIMOE_FORMAL_LEASE_FD"] = str(lease.fileno())
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lease.fileno(),),
            )
            try:
                limit = config["resource"]["seconds_per_trial"]
                timeout = None if limit is None else max(0, limit - (time.monotonic() - started))
                code = proc.wait(timeout=timeout)
                if code != 0:
                    raise RuntimeError(f"formal worker failed with exit code {code}")
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                code = proc.returncode
                raise
    finally:
        receipt = {
            "trial_id": trial["trial_id"],
            "config_sha256": config_sha,
            "elapsed_seconds": time.monotonic() - started,
            "exit_code": code,
            "launcher_succeeded": code == 0
            and (out / "measurement_seal.json").exists()
            and contract.elapsed_allowed(config, time.monotonic() - started),
        }
        if not receipt["launcher_succeeded"]:
            contract.write(out / "failure.json", {"exit_code": code, "automatic_retry": False})
        if (out / "provenance.json").exists():
            receipt["provenance_sha256"] = contract.digest(out / "provenance.json")
        if (out / "measurement_seal.json").exists():
            receipt["measurement_seal_sha256"] = contract.digest(out / "measurement_seal.json")
        contract.write(out / "completion_receipt.json", receipt)
    contract.require(receipt["launcher_succeeded"], "Worker did not complete sealed evidence")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("validate", "run", "worker"), default="validate")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--trial-id")
    parser.add_argument("--config-sha256")
    parser.add_argument("--authorize-gpu-uuid")
    args = parser.parse_args(argv)
    config = contract.read(args.config)
    contract.validate(config, ready=args.mode != "validate")
    if args.mode == "validate":
        print(
            "METADATA_VALID: no model/data opened; execution_enabled="
            + str(config["execution_enabled"])
        )
        return
    contract.require(args.config_sha256 == contract.digest(args.config), "Config hash")
    trial = next(t for t in config["trials"] if t["trial_id"] == args.trial_id)
    out = ROOT / config["output_root"] / trial["trial_id"]
    if args.mode == "run":
        run(config, trial, args.config.resolve(), args.config_sha256, args.authorize_gpu_uuid)
    else:
        worker(config, trial, args.config.resolve(), args.config_sha256, out)


if __name__ == "__main__":
    main()
