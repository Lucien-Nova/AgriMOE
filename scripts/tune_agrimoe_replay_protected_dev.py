"""Independent replay-protected Train-only pilot with two-GPU DDP."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timedelta
from dataclasses import replace
import gc
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("control_original_mix", "expanded_balanced_mix")


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def tensor_bytes(tensor):
    import torch

    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def compatible_task_sample(sample, num_tasks=6):
    task_id = sample.stage2.semantics.task_id
    if task_id is None or 0 <= task_id < num_tasks:
        return sample
    semantics = replace(sample.stage2.semantics, task_id=None)
    return replace(sample, stage2=replace(sample.stage2, semantics=semantics))


def micro_indices(update, micro, rank, *, world_size=2, micro_batch=2, accumulation=32):
    if (not 1 <= update <= 64 or world_size <= 0 or micro_batch <= 0
            or accumulation <= 0 or not 0 <= rank < world_size
            or not 0 <= micro < accumulation):
        raise ValueError("Invalid batch coordinates")
    start = ((update - 1) * accumulation + micro) * world_size * micro_batch
    start += rank * micro_batch
    return list(range(start, start + micro_batch))


STATUS = "AGRIMOE_REPLAY_PROTECTED_PILOT_PREREGISTERED"
TASK_ID_POLICY = "unsupported_as_missing_no_alias"
AMENDED_TASK_ID_POLICY = "formal_old_preserved_all_fullscale_new_missing_no_alias"
OBJECTIVE_CAVEAT = (
    "Both arms use the same LM-only objective with zero auxiliary weight. "
    "Results are not same-condition comparisons against the preceding pilot."
)
LEARNING_RATES = {"bridge": 1e-5, "lora": 1e-5, "moe": 1e-4}
GPU_UUIDS = [
    "GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25",
    "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82",
]
MIXTURES = {
    ARMS[0]: {"CDDM": 4096, "PlantExpertVQA": 4096},
    ARMS[1]: {"CDDM": 2048, "PlantExpertVQA": 2048, "Agriculture-Vision": 1536,
              "BigEarthNet-S2": 1536, "SICKLE": 624, "WHU-Hi": 400},
}
TOKEN_CAVEAT = (
    "Equal exposures/updates are not equal text tokens or FLOPs. "
    "Collator exposes valid input visual tokens but no text token mask; "
    "visual counts are not decoder visual-token counts."
)


def validate(config):
    if config.get("schema_version") != 1 or config.get("status") != STATUS:
        raise ValueError("Unregistered replay-protected pilot")
    training = config["training"]
    expected = {
        "updates_per_arm": 64, "global_train_exposures_per_arm": 8192,
        "world_size": 2, "per_rank_micro_batch": 2,
        "gradient_accumulation": 32, "global_effective_batch": 128,
        "max_grad_norm": 1.0, "top_decoder_unfrozen": False,
        "architecture": "canonical_token_moe", "router_noise": 0.0,
        "trainable_roles": ["bridge", "lora", "moe"],
        "learning_rates": LEARNING_RATES, "task_id_policy": TASK_ID_POLICY,
    }
    if any(training.get(key) != value for key, value in expected.items()):
        raise ValueError("Registered training budget or architecture drift")
    if tuple(config["arms"]) != ARMS or config["mixtures"] != MIXTURES:
        raise ValueError("Arm or mixture exposure drift")
    boundary = config["data_boundary"]
    expected_boundary = {
        "parameter_updates_from": ["train"], "model_selection_from": ["development"],
        "retained_or_test_forwards": 0, "formal_test_forwards": 0,
        "plantdoc_confirmation_forwards": 0, "plantdoc_references_read": False,
        "automatic_test_after_training": False,
    }
    if any(boundary.get(key) != value for key, value in expected_boundary.items()):
        raise ValueError("Train-only boundary violated")
    parent = config["parent"]
    if (parent.get("optimizer_policy") != "fresh_adamw_no_moment_restore"
            or parent.get("policy") != "common_formal_seed20260911_epoch1_moe_bridge_alignment_parent"):
        raise ValueError("Common parent/fresh optimizer policy drift")
    resources = config["resources"]
    expected_resources = {
        "launcher": "torchrun_ddp", "physical_gpu_indices": [1, 5],
        "gpu_uuids": GPU_UUIDS, "gpu5_is_shared": True,
        "do_not_signal_foreign_processes": True, "memory_fraction": 0.62,
        "minimum_free_memory_mib_per_gpu_before_load": 30000,
    }
    if any(resources.get(key) != value for key, value in expected_resources.items()):
        raise ValueError("GPU authorization or resource budget drift")
    budget = config["budget"]
    if (budget.get("maximum_accepted_updates_total") != 128
            or budget.get("maximum_accepted_exposures_total") != 16384
            or budget.get("automatic_fullscale_training") is not False):
        raise ValueError("Total pilot budget drift")
    run_dir = ROOT / config["outputs"]["run_dir"]
    if run_dir.resolve() == (ROOT / "outputs/agrimoe_balanced_expansion_pilot_20261012_v1").resolve():
        raise ValueError("Replay pilot must use a new run directory")
    if run_dir.exists() or run_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite run directory: {run_dir}")


def parameter_fingerprint(parameters, names):
    checksum = hashlib.sha256()
    for name in sorted(names):
        checksum.update(name.encode())
        checksum.update(tensor_bytes(parameters[name]))
    return checksum.hexdigest()


def synchronized_fingerprint(distributed, parameters, names, *, label="trainable parameters"):
    fingerprints = [None, None]
    distributed.all_gather_object(fingerprints, parameter_fingerprint(parameters, names))
    if fingerprints[0] != fingerprints[1]:
        raise RuntimeError(f"DDP {label} diverged between ranks")
    return fingerprints[0]


def synchronized_gradient_fingerprint(distributed, parameters, names):
    gradients = {name: parameters[name].grad for name in names if parameters[name].grad is not None}
    return synchronized_fingerprint(distributed, gradients, gradients, label="preclip gradients")


def input_visual_token_count(batch):
    return int(batch.stage2.visual_mask.sum())


def validate_optimizer_groups(groups, active_names, config):
    expected = config["training"]["learning_rates"]
    if (set(active_names) != set(expected) or any(not names for names in active_names.values())
            or len(groups) != len(expected)
            or {group["name"]: group["lr"] for group in groups} != expected):
        raise ValueError("Runtime trainable roles or learning rates drift")


def validate_pack(pack, audit, config, config_sha256, pack_sha256):
    if (audit.get("passed") is not True or audit.get("pack_sha256") != pack_sha256
            or audit.get("config_sha256") != config_sha256):
        raise ValueError("Data pack registration binding mismatch")
    if set(pack) != set(ARMS) or any(len(pack[arm]) != 8192 for arm in ARMS):
        raise ValueError("Data pack arm/count mismatch")
    for arm in ARMS:
        counts = audit["counts"][arm]
        if (counts["total"] != 8192 or counts["datasets"] != config["mixtures"][arm]
                or counts["unique_visual_groups"] != (4096 if arm == ARMS[0] else 8192)):
            raise ValueError("Data pack audited mixture/count drift")
    if (audit.get("original_stream_unchanged_in_both_arms") is not True
            or audit["boundary"] != {"partition": "train", "model_forwards": 0,
                                      "reference_files_opened": 0}):
        raise ValueError("Replay pack Train-only boundary drift")


def contract_audit_identity(path, sha256, config_sha256, training_amendment_sha256=None):
    if path is None or sha256 is None:
        raise ValueError("Training requires a sealed passing contract audit")
    path = Path(path)
    if path.is_symlink() or digest(path) != sha256:
        raise ValueError("Contract audit identity mismatch")
    audit = json.loads(path.read_text())
    if audit.get("passed") is not True or audit.get("config_sha256") != config_sha256:
        raise ValueError("Contract audit must pass and bind this registration")
    if (training_amendment_sha256 is not None
            and audit.get("training_amendment_sha256") != training_amendment_sha256):
        raise ValueError("Contract audit training amendment binding mismatch")
    return {"path": str(path.resolve()), "sha256": sha256}


def training_amendment_identity(path, sha256, config_sha256):
    if path is None or sha256 is None:
        raise ValueError("Training requires a sealed training amendment")
    path = Path(path)
    if path.is_symlink() or digest(path) != sha256:
        raise ValueError("Training amendment identity mismatch")
    amendment = json.loads(path.read_text())
    expected = {
        "status": "REPLAY_PROTECTED_OBJECTIVE_AMENDMENT_PREREGISTERED",
        "training_objective": "sample_balanced_language_loss_only",
        "formal_parent_and_pack_unchanged": True, "optimizer_updates_before_amendment": 0,
        "additional_training_exposures_authorized": 0, "budget_changes": False,
        "acceptance_changes": False, "development_cohort_changes": False,
    }
    if (any(amendment.get(key) != value for key, value in expected.items())
            or amendment.get("config_sha256") != config_sha256
            or amendment.get("task_id_policy") != AMENDED_TASK_ID_POLICY
            or amendment.get("auxiliary_weight") != 0.0
            or isinstance(amendment.get("auxiliary_weight"), bool)
            or amendment.get("applies_to_both_arms") is not True):
        raise ValueError("Training amendment binding or objective policy drift")
    return {"path": str(path.resolve()), "sha256": sha256, **{
        key: amendment[key] for key in (
            "config_sha256", "task_id_policy", "auxiliary_weight", "applies_to_both_arms"
        )
    }}


def source_task_sample(sample, record):
    source = record.get("source")
    if source == "formal_train":
        return compatible_task_sample(sample)
    if source != "fullscale_train":
        raise ValueError("Unknown or missing selection source")
    semantics = replace(sample.stage2.semantics, task_id=None)
    return replace(sample, stage2=replace(sample.stage2, semantics=semantics))


def validate_selection(pack, selection, config):
    if (selection.get("partition") != "train" or selection.get("seed") != config["seed"]
            or set(selection.get("arms", {})) != set(ARMS)):
        raise ValueError("Selection registration or Train-only boundary drift")
    for arm in ARMS:
        records = selection["arms"][arm]
        if len(records) != len(pack[arm]) or len(records) != 8192:
            raise ValueError("Pack/selection count mismatch")
        for index, (sample, record) in enumerate(zip(pack[arm], records)):
            source = record.get("source")
            if source not in ("formal_train", "fullscale_train"):
                raise ValueError("Unknown or missing selection source")
            expected_source = "fullscale_train" if arm == ARMS[1] and index % 2 else "formal_train"
            if source != expected_source:
                raise ValueError("Selection original/new slot source drift")
            if (sample.stage2.sample_id != record.get("sample_id")
                    or sample.stage2.pair_id != record.get("visual_group_id")
                    or sample.stage2.semantics.task_id != record.get("task_id")):
                raise ValueError("Pack/selection sample identity or task mismatch")
    control, expanded = (selection["arms"][arm] for arm in ARMS)
    for index in range(0, 8192, 2):
        if (control[index] != control[index + 1] or control[index] != expanded[index]):
            raise ValueError("Selection common original replay stream drift")


def checked(spec):
    path = ROOT / spec["path"]
    if path.is_symlink() or digest(path) != spec["sha256"]:
        raise ValueError(f"Artifact identity mismatch: {path}")
    return path


def resource_check(config):
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"
    ], text=True)
    rows = [row.split(",") for row in output.splitlines()]
    mapping = {int(row[0]): row[1].strip() for row in rows}
    free = {row[1].strip(): int(row[2]) for row in rows}
    for index, uuid in zip(config["resources"]["physical_gpu_indices"], GPU_UUIDS):
        if mapping.get(index) != uuid:
            raise PermissionError("Physical GPU UUID mapping differs from authorization")
    minimum = config["resources"]["minimum_free_memory_mib_per_gpu_before_load"]
    for uuid in config["resources"]["gpu_uuids"]:
        if free.get(uuid, 0) < minimum:
            raise RuntimeError(f"Insufficient free memory on {uuid}; no foreign processes modified")
    return free


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--mode", choices=("validate", "communication", "run"), default="validate")
    parser.add_argument("--contract-audit", type=Path)
    parser.add_argument("--contract-audit-sha256")
    parser.add_argument("--training-amendment", type=Path)
    parser.add_argument("--training-amendment-sha256")
    args = parser.parse_args()
    if digest(args.config) != args.config_sha256:
        raise ValueError("Registration changed")
    config = json.loads(args.config.read_text())
    validate(config)
    training_amendment = None
    if args.mode == "run" or args.training_amendment or args.training_amendment_sha256:
        training_amendment = training_amendment_identity(
            args.training_amendment, args.training_amendment_sha256, args.config_sha256
        )
    contract_audit = None
    if args.mode == "run" or args.contract_audit or args.contract_audit_sha256:
        contract_audit = contract_audit_identity(
            args.contract_audit, args.contract_audit_sha256, args.config_sha256,
            training_amendment["sha256"] if training_amendment else None,
        )
    if args.mode == "validate":
        checked(config["parent"]["checkpoint"])
        checked(config["parent"]["run_config"])
        print(json.dumps({"status": "DDP_CONFIGURATION_PASS", "contract_audit": contract_audit,
                          "training_amendment": training_amendment}), flush=True)
        return

    import torch
    import torch.distributed as distributed
    from torch.nn.parallel import DistributedDataParallel

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or rank not in (0, 1) or local_rank != rank:
        raise ValueError("Exactly two ranks required")
    faulthandler.enable()
    faulthandler.dump_traceback_later(300, repeat=True)
    print(f"rank={rank} initializing_cuda", flush=True)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    from scripts.tune_agrimoe_public_routes_dev import normalize_gpu_uuid
    observed_uuid = normalize_gpu_uuid(torch.cuda.get_device_properties(local_rank).uuid)
    if observed_uuid != config["resources"]["gpu_uuids"][rank]:
        raise PermissionError("Physical GPU mapping differs from authorization")
    resource_check(config)
    torch.cuda.set_per_process_memory_fraction(config["resources"]["memory_fraction"], local_rank)
    print(f"rank={rank} initializing_nccl uuid={observed_uuid}", flush=True)
    distributed.init_process_group("nccl", timeout=timedelta(minutes=45))
    probe = torch.tensor(float(rank + 1), device=device)
    distributed.all_reduce(probe)
    if float(probe) != 3.0:
        raise RuntimeError("NCCL all-reduce failed")
    print(f"rank={rank} uuid={observed_uuid} NCCL_PASS", flush=True)
    if args.mode == "communication":
        distributed.destroy_process_group()
        return

    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.run_agrimoe_track_b import build_model, seed_everything
    from scripts import tune_agrimoe_public_routes_dev as routes

    data_dir = ROOT / config["outputs"]["data_dir"]
    audit = json.loads((data_dir / "audit.json").read_text())
    pack_path = data_dir / "train_pack.pt"
    pack_sha256 = digest(pack_path)
    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    validate_pack(pack, audit, config, args.config_sha256, pack_sha256)
    selection_path = data_dir / "selection.json"
    selection_sha256 = digest(selection_path)
    selection = json.loads(selection_path.read_text())
    validate_selection(pack, selection, config)
    output = ROOT / config["outputs"]["run_dir"]
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "execution.json", {
            "config_sha256": args.config_sha256, "pack_sha256": pack_sha256,
            "world_size": 2, "gpu_uuids": config["resources"]["gpu_uuids"],
            "physical_gpu_indices": config["resources"]["physical_gpu_indices"],
            "memory_fraction": config["resources"]["memory_fraction"],
            "pid": os.getpid(), "status": "TRAIN_STARTING", "formal_test_forwards": 0,
            "started_at": datetime.now().astimezone().isoformat(),
            "runner_sha256": digest(Path(__file__)), "contract_audit": contract_audit,
            "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
            "nccl_ib_disable": os.environ.get("NCCL_IB_DISABLE"),
            "task_id_policy": AMENDED_TASK_ID_POLICY, "token_flops_caveat": TOKEN_CAVEAT,
            "training_amendment": training_amendment, "auxiliary_weight": 0.0,
            "training_amendment_sha256": training_amendment["sha256"],
            "selection_sha256": selection_sha256, "objective_caveat": OBJECTIVE_CAVEAT,
            "fullscale_task_ids_masked": {ARMS[0]: 0, ARMS[1]: 4096},
        })
    distributed.barrier()
    parent = torch.load(checked(config["parent"]["checkpoint"]), map_location="cpu", weights_only=False)
    vocabulary = ConceptVocabulary.load(ROOT / routes.FILES["concept_vocabulary"])
    collator = VisionLanguageCollator(vocabulary)
    common_parent_fingerprint = None
    for arm in ARMS:
        seed_everything(config["seed"])
        print(f"rank={rank} arm={arm} building_model", flush=True)
        model = build_model(argparse.Namespace(
            qwen_model=ROOT.parent / "models/Qwen2.5-3B-Instruct",
            query_config=ROOT / routes.FILES["query_config"],
            moe_config=ROOT / routes.FILES["moe_config"],
            concept_vocabulary=ROOT / routes.FILES["concept_vocabulary"],
        ), vocabulary, device)
        names, checkpoint_names = routes._load_parent_and_restore(model, parent)
        routes._replace_route_config(model, public=False)
        model.auxiliary_weight = 0.0
        groups, active_names = routes.parameter_groups(model, names, "token_moe")
        validate_optimizer_groups(groups, active_names, config)
        trainable = {name for role in active_names.values() for name in role}
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and name not in trainable:
                raise ValueError(f"Unregistered trainable parameter: {name}")
        optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        ddp = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False,
                                      find_unused_parameters=True)
        train = [sanitize_sample(sample, format_question=False) for sample in pack[arm]]
        unsupported_count = sum(sample.stage2.semantics.task_id is not None
                                and not 0 <= sample.stage2.semantics.task_id < 6 for sample in train)
        records = selection["arms"][arm]
        train = [source_task_sample(sample, record) for sample, record in zip(train, records)]
        fullscale_masked_count = sum(record["source"] == "fullscale_train" for record in records)
        masked_count = sum(record["source"] == "fullscale_train" or (
            sample.stage2.semantics.task_id is not None
            and not 0 <= sample.stage2.semantics.task_id < 6
        ) for sample, record in zip(pack[arm], records))
        if optimizer.state:
            raise ValueError("Optimizer must start without restored moments")
        parameters = dict(model.named_parameters())
        parent_fingerprint = synchronized_fingerprint(distributed, parameters, trainable)
        if common_parent_fingerprint is None:
            common_parent_fingerprint = parent_fingerprint
        elif parent_fingerprint != common_parent_fingerprint:
            raise RuntimeError("Arms did not start from identical parent parameters")
        folder = output / arm
        if rank == 0:
            folder.mkdir(exist_ok=False)
            write_json(folder / "optimizer_start_audit.json", {
                "moment_entries_at_start": len(optimizer.state),
                "trainable_roles": active_names,
                "parent_sha256": config["parent"]["checkpoint"]["sha256"],
                "unsupported_task_ids_masked": unsupported_count,
                "task_id_policy": AMENDED_TASK_ID_POLICY,
                "training_amendment": training_amendment, "auxiliary_weight": 0.0,
                "training_amendment_sha256": training_amendment["sha256"],
                "fullscale_task_ids_masked": fullscale_masked_count,
                "task_ids_masked": masked_count, "objective_caveat": OBJECTIVE_CAVEAT,
                "selection_sha256": selection_sha256,
                "learning_rates": {group["name"]: group["lr"] for group in groups},
                "synchronized_parent_parameter_sha256": parent_fingerprint,
            })
        distributed.barrier()
        ddp.train()
        optimizer.zero_grad(set_to_none=True)
        history = []
        for update in range(1, 65):
            update_started = time.monotonic()
            model.moe_controller.set_training_progress((188 + update - 1) / 751)
            for layer in model.moe_controller.layers:
                layer.router.active_noise = 0.0
                layer.router.set_semantic_progress(0.0)
            loss_sum = torch.zeros((), device=device)
            input_visual_tokens = 0
            for micro in range(32):
                indices = micro_indices(update, micro, rank)
                batch = collator([train[index] for index in indices])
                input_visual_tokens += input_visual_token_count(batch)
                batch = batch.to(device)
                context = ddp.no_sync() if micro < 31 else nullcontext()
                with context:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        result = ddp(batch)
                        loss, _ = objective_aligned_loss(result, objective="sample-balanced",
                                                        auxiliary_weight=float(model.auxiliary_weight))
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("Nonfinite training loss")
                    (loss / 32).backward()
                loss_sum += loss.detach()
                if update == 1 and (micro + 1) % 8 == 0:
                    print(f"rank={rank} arm={arm} first_update_micro={micro + 1}/32", flush=True)
            gradient_fingerprint = synchronized_gradient_fingerprint(
                distributed, parameters, trainable
            )
            step_audit = routes.audited_step(model, optimizer, active_names)
            distributed.all_reduce(loss_sum)
            summary = {
                "arm": arm, "update": update, "global_exposures": update * 128,
                "mean_loss": float(loss_sum / 64), "rank": rank,
                "max_memory_allocated_mib": torch.cuda.max_memory_allocated(device) / (1 << 20),
                "elapsed_seconds": time.monotonic() - update_started,
                **step_audit,
            }
            summary["synchronized_parameter_sha256"] = synchronized_fingerprint(
                distributed, parameters, trainable
            )
            rank_audits = [None, None]
            distributed.all_gather_object(rank_audits, {
                "rank": rank, "input_visual_tokens": input_visual_tokens,
                "elapsed_seconds": time.monotonic() - update_started, **step_audit,
            })
            summary.update({
                "rank_step_audits": rank_audits, "max_grad_norm": 1.0,
                "synchronized_preclip_gradient_sha256": gradient_fingerprint,
                "clip_applied_after_ddp_sync": True, "ddp_sync_micro": 32,
                "no_sync_microbatches": 31,
                "global_input_visual_tokens": sum(row["input_visual_tokens"] for row in rank_audits),
                "global_text_valid_tokens": None, "token_flops_caveat": TOKEN_CAVEAT,
                "elapsed_seconds": time.monotonic() - update_started,
                "max_rank_elapsed_seconds": max(row["elapsed_seconds"] for row in rank_audits),
            })
            history.append(summary)
            write_json(folder / f"rank_{rank}_updates.json", history)
            print(json.dumps(summary), flush=True)
            if update == 1:
                faulthandler.cancel_dump_traceback_later()
        distributed.barrier()
        if rank == 0:
            parameters = dict(model.named_parameters())
            temporary = folder / "checkpoint_pilot.pt.tmp"
            torch.save({
                "trainable_model": {name: parameters[name].detach().cpu() for name in checkpoint_names},
                "arm": arm, "pilot_updates": 64, "seed": config["seed"],
                "training_amendment": training_amendment, "auxiliary_weight": 0.0,
                "training_amendment_sha256": training_amendment["sha256"],
                "config_sha256": args.config_sha256,
            }, temporary)
            temporary.replace(folder / "checkpoint_pilot.pt")
            write_json(folder / "summary.json", {
                "status": "TRAIN_COMPLETE_AWAITING_DEVELOPMENT", "updates": 64,
                "global_exposures": 8192, "formal_test_forwards": 0,
                "elapsed_seconds": sum(row["max_rank_elapsed_seconds"] for row in history),
                "input_visual_tokens": sum(row["global_input_visual_tokens"] for row in history),
                "text_valid_tokens": None, "token_flops_caveat": TOKEN_CAVEAT,
            })
        del ddp, optimizer, model, groups, result, loss, batch, train, parameters, layer
        gc.collect()
        torch.cuda.empty_cache()
        distributed.barrier()
    if rank == 0:
        write_json(output / "training_complete.json", {
            "status": "TWO_ARMS_TRAIN_COMPLETE_AWAITING_DEVELOPMENT",
            "config_sha256": args.config_sha256, "formal_test_forwards": 0,
        })
    distributed.destroy_process_group()


if __name__ == "__main__":
    main()
