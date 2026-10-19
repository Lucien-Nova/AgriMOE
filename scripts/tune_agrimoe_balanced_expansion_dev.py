"""Bounded two-arm Train-only continuation with two-GPU DDP."""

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
    if update < 1 or not 0 <= rank < world_size or not 0 <= micro < accumulation:
        raise ValueError("Invalid batch coordinates")
    start = ((update - 1) * accumulation + micro) * world_size * micro_batch
    start += rank * micro_batch
    return list(range(start, start + micro_batch))


def validate(config):
    training = config["training"]
    expected = {
        "updates_per_arm": 32, "global_train_exposures_per_arm": 4096,
        "world_size": 2, "per_rank_micro_batch": 2,
        "gradient_accumulation": 32, "global_effective_batch": 128,
        "max_grad_norm": 1.0, "top_decoder_unfrozen": False,
        "architecture": "canonical_token_moe",
    }
    if any(training.get(key) != value for key, value in expected.items()):
        raise ValueError("Registered training budget or architecture drift")
    if tuple(config["arms"]) != ARMS:
        raise ValueError("Unknown arms")
    for arm in ARMS:
        if sum(config["mixtures"][arm].values()) != 4096:
            raise ValueError("Mixture exposure drift")
    boundary = config["data_boundary"]
    if boundary["parameter_updates_from"] != ["train"] or any(
        boundary[key] != 0 for key in (
            "retained_or_test_forwards", "formal_test_forwards", "plantdoc_confirmation_forwards"
        )
    ):
        raise ValueError("Train-only boundary violated")


def checked(spec):
    path = ROOT / spec["path"]
    if path.is_symlink() or digest(path) != spec["sha256"]:
        raise ValueError(f"Artifact identity mismatch: {path}")
    return path


def resource_check(config):
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"
    ], text=True)
    free = {row.split(",")[0].strip(): int(row.split(",")[1]) for row in output.splitlines()}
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
    parser.add_argument("--resume-amendment", type=Path)
    parser.add_argument("--amendment-sha256")
    args = parser.parse_args()
    if digest(args.config) != args.config_sha256:
        raise ValueError("Registration changed")
    config = json.loads(args.config.read_text())
    validate(config)
    amendment = None
    if args.resume_amendment:
        if digest(args.resume_amendment) != args.amendment_sha256:
            raise ValueError("Resume amendment changed")
        amendment = json.loads(args.resume_amendment.read_text())
        if (amendment["config_sha256"] != args.config_sha256
                or amendment["task_id_policy"] != "unsupported_as_missing_no_alias"
                or amendment["resume_arm"] != ARMS[1]):
            raise ValueError("Unknown resume contract")
    if args.mode == "validate":
        resources = resource_check(config)
        checked(config["parent"]["checkpoint"])
        print(json.dumps({"status": "DDP_CONFIGURATION_PASS", "free_memory": resources}), flush=True)
        return

    import torch
    import torch.distributed as distributed
    from torch.nn.parallel import DistributedDataParallel

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2:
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
    torch.cuda.set_per_process_memory_fraction(0.65, local_rank)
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
    if (audit.get("passed") is not True or audit["pack_sha256"] != digest(pack_path)
            or audit["config_sha256"] != args.config_sha256):
        raise ValueError("Data pack registration binding mismatch")
    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    if set(pack) != set(ARMS) or any(len(pack[arm]) != 4096 for arm in ARMS):
        raise ValueError("Data pack arm/count mismatch")
    output = ROOT / config["outputs"]["run_dir"]
    if rank == 0:
        if amendment:
            checked(amendment["completed_control_checkpoint"])
            if (output / ARMS[1]).exists():
                raise FileExistsError("Archive failed expanded startup before resume")
        else:
            output.mkdir(exist_ok=False)
        write_json(output / ("resume_execution.json" if amendment else "execution.json"), {
            "config_sha256": args.config_sha256, "pack_sha256": audit["pack_sha256"],
            "world_size": 2, "gpu_uuids": config["resources"]["gpu_uuids"],
            "pid": os.getpid(), "status": "TRAIN_STARTING", "formal_test_forwards": 0,
            "started_at": datetime.now().astimezone().isoformat(),
            "runner_sha256": digest(Path(__file__)),
            "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
            "nccl_ib_disable": os.environ.get("NCCL_IB_DISABLE"),
            "amendment_sha256": args.amendment_sha256,
        })
    distributed.barrier()
    parent = torch.load(checked(config["parent"]["checkpoint"]), map_location="cpu", weights_only=False)
    vocabulary = ConceptVocabulary.load(ROOT / routes.FILES["concept_vocabulary"])
    collator = VisionLanguageCollator(vocabulary)
    for arm in ARMS:
        if amendment and arm == ARMS[0]:
            continue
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
        groups, active_names = routes.parameter_groups(model, names, "token_moe")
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
        if unsupported_count and not amendment:
            raise ValueError("Unsupported task IDs require registered compatibility amendment")
        if amendment:
            train = [compatible_task_sample(sample) for sample in train]
        folder = output / arm
        if rank == 0:
            folder.mkdir(exist_ok=False)
            write_json(folder / "optimizer_start_audit.json", {
                "moment_entries_at_start": len(optimizer.state),
                "trainable_roles": active_names,
                "parent_sha256": config["parent"]["checkpoint"]["sha256"],
                "unsupported_task_ids_masked": unsupported_count,
            })
        distributed.barrier()
        ddp.train()
        optimizer.zero_grad(set_to_none=True)
        history = []
        for update in range(1, 33):
            update_started = time.monotonic()
            model.moe_controller.set_training_progress((188 + update - 1) / 751)
            for layer in model.moe_controller.layers:
                layer.router.active_noise = 0.0
                layer.router.set_semantic_progress(0.0)
            loss_sum = torch.zeros((), device=device)
            for micro in range(32):
                indices = micro_indices(update, micro, rank)
                batch = collator([train[index] for index in indices]).to(device)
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
            step_audit = routes.audited_step(model, optimizer, active_names)
            distributed.all_reduce(loss_sum)
            summary = {
                "arm": arm, "update": update, "global_exposures": update * 128,
                "mean_loss": float(loss_sum / 64), "rank": rank,
                "max_memory_allocated_mib": torch.cuda.max_memory_allocated(device) / (1 << 20),
                "elapsed_seconds": time.monotonic() - update_started,
                **step_audit,
            }
            if update in (1, 32):
                parameters = dict(model.named_parameters())
                checksum = hashlib.sha256()
                for name in sorted(trainable):
                    checksum.update(name.encode())
                    checksum.update(tensor_bytes(parameters[name]))
                fingerprints = [None, None]
                distributed.all_gather_object(fingerprints, checksum.hexdigest())
                if fingerprints[0] != fingerprints[1]:
                    raise RuntimeError("DDP trainable parameters diverged between ranks")
                summary["synchronized_parameter_sha256"] = fingerprints[0]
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
                "arm": arm, "pilot_updates": 32, "seed": config["seed"],
                "config_sha256": args.config_sha256,
            }, temporary)
            temporary.replace(folder / "checkpoint_pilot.pt")
            write_json(folder / "summary.json", {
                "status": "TRAIN_COMPLETE_AWAITING_DEVELOPMENT", "updates": 32,
                "global_exposures": 4096, "formal_test_forwards": 0,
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
