"""Run two independent paired v9 LoRA comparisons on agricultural Development data."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from scripts import compare_agrimoe_short_decode_v1 as d

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("agriculture_vision", "sickle")
ARMS = ("rgb", "spectral")
MISMATCH = "spectral_mismatch"


def training_budget(config, dataset):
    if config.get("full_epoch"):
        return config["full_epoch_steps"][dataset], config["manifests"][dataset]["train"]["count"]
    return config["steps"], config["steps"] * config["batch"]


def training_batches(out, packet, arm, schedule, first_step):
    from agrimoe.data.mmap_cache import load_private_mmap_cache

    shards = iter(packet.get("train_shards", []))
    if "train_shards" not in packet:
        for step, indices in enumerate(schedule[first_step:], first_step + 1):
            yield step, [packet["train"][arm][index] for index in indices]
        return
    shard = next(shards)
    samples = None
    for step, indices in enumerate(schedule[first_step:], first_step + 1):
        while indices[0] >= shard["start"] + shard["count"]:
            shard, samples = next(shards), None
        if samples is None:
            path = d.checked(out, shard)
            samples = load_private_mmap_cache(path)[arm]
            d.require(
                len(samples) == shard["count"]
                and d.prompt_hash(json.dumps([sample.stage2.sample_id for sample in samples]))
                == shard["identities_sha256"],
                "Pinned shard sample identities",
            )
        d.require(
            shard["start"] <= indices[0] <= indices[-1] < shard["start"] + shard["count"],
            "Full update stays within one prepared shard",
        )
        yield step, [samples[index - shard["start"]] for index in indices]


def minimum_free(config, phase):
    if phase == "prepare":
        return config.get("prepare_minimum_free_mib", config["minimum_free_mib"])
    return config["minimum_free_mib"]


def train(c, out, arm):
    import torch

    from agrimoe.data.mmap_cache import load_private_mmap_cache
    from agrimoe.data.stage4_cache import atomic_write_json
    from scripts import agrimoe_lora_scale_data_v1 as data
    from scripts.agrimoe_arm_integrity_v1 import assert_arm_integrity, capture_arm_integrity
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_paper_campaign_v1 import plain_controls
    from scripts.agrimoe_training_targets_v1 import training_batch
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint
    from scripts.train_agrimoe_direct_residual_formal_v1 import _ce_loss
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory

    destination = out / arm
    resumable = c.get("full_epoch", False)
    destination.mkdir(exist_ok=resumable)
    if resumable and (destination / "measurement_seal.json").is_file():
        from scripts.train_agrimoe_lora_scale_v1 import verify_seal

        verify_seal(destination, "measurement_seal.json")
        return

    def progress(phase, **extra):
        atomic_write_json(destination / "progress.json", dict(phase=phase, **extra))

    progress("loading")
    ready = d.read(out / "prepared.json")
    cache = d.checked(out, {"path": "private_cache.pt", "sha256": ready["cache_sha256"]})
    packet = load_private_mmap_cache(cache)
    schedule = packet["schedule"]
    expected_steps, expected_exposures = training_budget(c, out.name)
    d.require(
        len(schedule) == expected_steps
        and sum(map(len, schedule)) == expected_exposures
        and all(len(step) == c["batch"] for step in schedule[:-1])
        and 1 <= len(schedule[-1]) <= c["batch"],
        "Locked updates and exposures",
    )
    if resumable:
        d.require(
            [i for step in schedule for i in step] == list(range(expected_exposures))
            and ready["train_questions"] == expected_exposures,
            "One exposure per full epoch record",
        )
    d.require(
        d.prompt_hash(json.dumps(schedule)) == ready["schedule_sha256"], "Identical training order"
    )
    frozen = d.read(d.checked(ROOT, c["model_freeze"]))
    balance = d.read(d.checked(ROOT, frozen["source_registration"]))
    source, record, original, _, _, _ = data.base_inputs(balance)
    assets = Path(balance["asset_root"])
    model, collator, crop, blind = d.load_model(source, record, assets)
    bank = torch.load(
        d.checked(ROOT, frozen["checkpoint"]), map_location="cpu", weights_only=False
    )["trainable_model"]
    d.restore_bank(model, bank)
    model.requires_grad_(False).eval()
    before = fingerprint(model.state_dict())
    expected = d.read(Path(frozen["completed_run"]) / "candidate/final_runtime.json")
    d.require(
        before == expected["after_model"]
        and plain_controls(model)["runtime"] == expected["after_controls"],
        "Exact v9 parent and controls",
    )
    parent = d.read(d.checked(assets, original["parent_registration"]))
    names = d.read(d.checked(assets, parent["bindings"]["optimizer_audit"]))["trainable_names"][
        "lora"
    ]
    parameters = dict(model.named_parameters())
    active = [parameters[name] for name in names]
    d.require(
        set(names) <= set(bank) and sum(p.numel() for p in active) == 3686400,
        "Original LoRA whitelist",
    )
    for parameter in active:
        parameter.requires_grad_(True)
    integrity = capture_arm_integrity(model, names)
    optimizer = torch.optim.AdamW(active, lr=c["learning_rate"], weight_decay=0.01)

    checkpoint = destination / "resume.pt"
    losses = []
    identity = (before, ready["cache_sha256"], ready["schedule_sha256"], arm)
    if resumable and checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        d.require(
            saved["identity"] == identity and set(saved["lora"]) == set(names),
            "Resume the same arm and schedule",
        )
        d.restore_bank(model, saved["lora"])
        for parameter in active:
            parameter.requires_grad_(True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        losses = saved["losses"]
        d.require(len(losses) == saved["steps"] <= len(schedule), "Committed training progress")
        del saved

    def save_progress():
        if not resumable:
            return
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(
            dict(
                identity=identity,
                lora={n: parameters[n].detach().cpu() for n in names},
                optimizer=optimizer.state_dict(),
                losses=losses,
                steps=len(losses),
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
            ),
            temporary,
        )
        temporary.replace(checkpoint)

    first = len(losses)
    micro_batch = c.get("micro_batch", 1)
    with (destination / "loss.jsonl").open("w" if resumable else "x", buffering=1) as stream:
        for step, value in enumerate(losses, 1):
            stream.write(json.dumps({"step": step, "loss": value}) + "\n")
        for step, samples in training_batches(out, packet, arm, schedule, first):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for start in range(0, len(samples), micro_batch):
                micro = samples[start : start + micro_batch]
                batch = training_batch(micro, collator).to("cuda:0")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = _ce_loss(model, batch, tuple(sample.answer for sample in micro))
                d.require(bool(torch.isfinite(loss)), "Finite LoRA loss")
                (loss * (len(micro) / len(samples))).backward()
                loss_sum += float(loss.detach()) * len(micro)
            torch.nn.utils.clip_grad_norm_(active, 1.0, error_if_nonfinite=True)
            optimizer.step()
            value = loss_sum / len(samples)
            losses.append(value)
            stream.write(json.dumps({"step": step, "loss": value}) + "\n")
            if resumable and (step % c["checkpoint_interval"] == 0 or step == len(schedule)):
                save_progress()
            progress("training", completed=step, total=len(schedule), loss=value)
    assert_arm_integrity(model, integrity)
    optimizer.zero_grad(set_to_none=True)
    model.requires_grad_(False).eval()
    torch.save(
        {"trainable_model": {n: model.state_dict()[n].cpu() for n in bank}},
        destination / "final.pt",
    )
    predictions = {}
    for condition in (arm,) if arm == "rgb" else (arm, MISMATCH):
        values = []
        sample_list = packet["development"][condition]
        for i, sample in enumerate(sample_list, 1):
            clean = replace(sanitize_sample(sample), answer="__INFERENCE_ONLY__")
            batch = collator([clean]).to("cuda:0")
            blind.assert_label_blind(batch)
            crop.mode_guard(model)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                (answer,) = model.generate(batch, max_new_tokens=8, min_new_tokens=1)
            values.append(answer)
            if i % 8 == 0 or i == len(sample_list):
                progress("evaluating", condition=condition, completed=i, total=len(sample_list))
        predictions[condition] = values
    publish = atomic_write_json if resumable else d.write
    publish(destination / "private_predictions.json", predictions)
    publish(
        destination / "run_summary.json",
        dict(
            updates=len(schedule),
            exposures=sum(map(len, schedule)),
            model_before_sha256=before,
            model_after_sha256=fingerprint(model.state_dict()),
            cache_sha256=ready["cache_sha256"],
            schedule_sha256=ready["schedule_sha256"],
            initial_loss=losses[0],
            final_loss=losses[-1],
            min_loss=min(losses),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        ),
    )
    seal_directory(
        destination,
        "measurement_seal.json",
        ["loss.jsonl", "final.pt", "run_summary.json", "private_predictions.json"],
    )
    progress("complete", completed=len(schedule), total=len(schedule))


def evaluate(c, out):
    from agrimoe.data.mmap_cache import load_private_mmap_cache
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer, parse_choice_answer
    from scripts.aggregate_agrimoe_paper_campaign_v1 import cluster_interval
    from scripts.audit_sickle_spectral_holdout_v1 import parse_day, score_transplant_days
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory, verify_seal

    ready = d.read(out / "prepared.json")
    cache = d.checked(out, {"path": "private_cache.pt", "sha256": ready["cache_sha256"]})
    packet = load_private_mmap_cache(cache)
    expected_steps, expected_exposures = training_budget(c, out.name)
    predictions, arm_results = {}, {}
    for arm in ARMS:
        location = out / arm
        verify_seal(location, "measurement_seal.json")
        metrics = d.read(location / "run_summary.json")
        d.require(
            metrics["cache_sha256"] == ready["cache_sha256"]
            and metrics["schedule_sha256"] == ready["schedule_sha256"]
            and metrics["updates"] == expected_steps
            and metrics["exposures"] == expected_exposures,
            "Same registered data order and budgets in both arms",
        )
        predictions.update(d.read(location / "private_predictions.json"))
        arm_results[arm] = metrics
    d.require(len({x["model_before_sha256"] for x in arm_results.values()}) == 1, "Shared v9 start")
    rows = packet["metadata"]
    d.require(
        set(predictions) == {*ARMS, MISMATCH}
        and all(len(x) == len(rows) for x in predictions.values()),
        "Complete paired validation predictions",
    )

    def metrics(task, condition, indices):
        references = [rows[i]["answer"] for i in indices]
        raw = [predictions[condition][i] for i in indices]
        if task == "paddy_transplant_day":
            result = score_transplant_days(raw, references)
            outcomes = [
                (day := parse_day(p)) is not None and abs(day - ref) <= 7
                for p, ref in zip(raw, references)
            ]
            return result, outcomes
        if task == "crop_identification":
            classes = ("paddy", "banana", "coconut")
            decoder = dict(zip("ABC", classes))
            parsed = [
                decoder.get(parse_choice_answer(p, valid_letters="ABC", options=classes), "")
                for p in raw
            ]
        else:
            parsed = [v if (v := normalize_vqa_answer(p)) in ("yes", "no") else "" for p in raw]
        outcomes = [p == r for p, r in zip(parsed, references)]
        result = dict(
            samples=len(indices),
            accuracy=sum(outcomes) / len(indices),
            parse_failures=sum(not p for p in parsed),
        )
        if task == "weed_cluster_presence":
            recalls = {
                label: sum(p == ref for p, ref in zip(parsed, references) if ref == label)
                / references.count(label)
                for label in sorted(set(references))
            }
            result.update(
                per_label_recall=recalls, balanced_accuracy=sum(recalls.values()) / len(recalls)
            )
        return result, outcomes

    def difference(task, left, right, indices):
        balance = task == "weed_cluster_presence"
        groups = [
            (str(rows[i]["answer"]) if balance else task, rows[i]["group_id"]) for i in indices
        ]
        return cluster_interval(left, right, groups, macro=balance, seed=c["seed"])

    tasks = {}
    for task in sorted({row["task"] for row in rows}):
        ids = [i for i, row in enumerate(rows) if row["task"] == task]
        base, baseline = metrics(task, "rgb", ids)
        full, added = metrics(task, "spectral", ids)
        comparable = [i for i in ids if rows[i]["replaced_slots"] > 0]
        mismatch = dict(
            compared_questions=len(comparable),
            total_questions=len(ids),
            replaced_slots=sum(rows[i]["replaced_slots"] for i in ids),
            total_slots=sum(rows[i]["slots"] for i in ids),
        )
        if comparable:
            wrong, wrong_values = metrics(task, MISMATCH, comparable)
            paired, paired_values = metrics(task, "spectral", comparable)
            mismatch.update(
                mismatched=wrong,
                correctly_paired=paired,
                correctly_paired_minus_mismatched=difference(
                    task, paired_values, wrong_values, comparable
                ),
            )
        tasks[task] = dict(
            rgb=base,
            spectral=full,
            spectral_minus_rgb=difference(task, added, baseline, ids),
            mismatch=mismatch,
        )
    d.write(
        out / "summary.json",
        dict(
            status="COMPLETE_DEVELOPMENT_PILOT",
            independent_confirmation=False,
            metrics=tasks,
            arms=arm_results,
        ),
    )
    seal_directory(
        out,
        "measurement_seal.json",
        [
            "prepared.json",
            "summary.json",
            "rgb/measurement_seal.json",
            "spectral/measurement_seal.json",
        ],
    )


def gpu_inventory():
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return [
        (int(i), uuid, int(free), int(util))
        for line in raw.splitlines()
        for i, uuid, free, util in ([part.strip() for part in line.split(",")],)
    ]


def queue(config, root, config_path, config_hash, resume=False):
    from agrimoe.data.stage4_cache import atomic_write_json

    datasets = tuple(config.get("datasets", DATASETS))
    running, failed = {}, []
    attempts = Counter()
    if resume:
        previous = d.read(root / "queue_progress.json")
        done = {tuple(item) for item in previous["complete"]}
        attempts.update(
            {tuple(key.split("/", 1)): count for key, count in previous.get("attempts", {}).items()}
        )
        from scripts.train_agrimoe_lora_scale_v1 import verify_seal

        for dataset, phase in done:
            if phase == "prepare":
                d.require((root / dataset / "prepared.json").is_file(), "Prepared cache exists")
            else:
                directory = root / dataset / phase
                verify_seal(directory, "measurement_seal.json")
                d.require(d.read(directory / "progress.json")["phase"] == "complete", "Completed arm")
    else:
        done = set()
    pending = set()
    for dataset in datasets:
        if (dataset, "prepare") not in done:
            pending.add((dataset, "prepare"))
        else:
            pending.update(
                (dataset, arm) for arm in ARMS if (dataset, arm) not in done
            )
    inherited = dict(config.get("inherited_rgb", {}))
    for dataset, previous in inherited.items():
        source = ROOT / previous
        ready = d.read(source / "prepared.json")
        d.require(
            ready["updates"] == config["steps"]
            and ready["exposures"] == config["steps"] * config["batch"],
            "Reusable matched cache",
        )
        cache = d.checked(source, {"path": "private_cache.pt", "sha256": ready["cache_sha256"]})
        os.link(cache, root / dataset / "private_cache.pt")
        os.link(source / "prepared.json", root / dataset / "prepared.json")
        pending.remove((dataset, "prepare"))
        pending.add((dataset, "spectral"))
        done.add((dataset, "prepare"))
    cooldown = {}
    while pending or running or inherited:
        for dataset, previous in list(inherited.items()):
            source = ROOT / previous
            receipt_path = source.parent / f"{dataset}_rgb_receipt.json"
            if not receipt_path.is_file():
                continue
            if d.read(receipt_path)["exit_code"] == 0:
                from scripts.train_agrimoe_lora_scale_v1 import verify_seal

                verify_seal(source / "rgb", "measurement_seal.json")
                shutil.copytree(source / "rgb", root / dataset / "rgb", copy_function=os.link)
                done.add((dataset, "rgb"))
                if (dataset, "spectral") in done:
                    evaluate(config, root / dataset)
            else:
                pending.add((dataset, "rgb"))
            del inherited[dataset]
        for key, (gpu, process, stream) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            del running[key]
            stream.close()
            dataset, phase = key
            attempt = attempts[key]
            stem = f"{dataset}_{phase}_attempt_{attempt}"
            d.write(root / f"{stem}_receipt.json", {"exit_code": code, "gpu": gpu})
            if code:
                log = (root / f"{stem}.log").read_text()
                memory_contention = "CUDA out of memory" in log
                recover = memory_contention and (phase == "prepare" or config.get("full_epoch"))
                if code == 75 or recover:
                    cooldown[gpu] = time.monotonic() + 90
                    pending.add(key)
                    continue
                failed.append({"dataset": dataset, "phase": phase, "exit_code": code})
                continue
            done.add(key)
            if phase == "prepare":
                pending.update((dataset, arm) for arm in ARMS)
            elif all((dataset, arm) in done for arm in ARMS):
                evaluate(config, root / dataset)
        occupied = {job[0] for job in running.values()}
        companions = config.get("companion_queues", [])
        if companion := config.get("companion_queue"):
            companions = [*companions, companion]
        for companion in companions:
            occupied.update(job["gpu"] for job in d.read(ROOT / companion)["running"])
        devices = sorted(
            (
                x
                for x in gpu_inventory()
                if x[1] not in occupied and time.monotonic() >= cooldown.get(x[1], 0)
            ),
            key=lambda x: (x[3], -x[2], x[0]),
        )
        priority = {"prepare": 0, "rgb": 1, "spectral": 1}
        for key in sorted(pending, key=lambda x: (priority[x[1]], x[0], x[1])):
            dataset, phase = key
            suitable = next(
                (device for device in devices if device[2] >= minimum_free(config, phase)), None
            )
            if suitable is None:
                continue
            devices.remove(suitable)
            _, uuid, _, _ = suitable
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=uuid,
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
                PYTHONUNBUFFERED="1",
            )
            attempts[key] += 1
            stream = (root / f"{dataset}_{phase}_attempt_{attempts[key]}.log").open("x")
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "scripts.run_paired_agriculture_spectral_v1",
                    "--config",
                    str(config_path),
                    "--config-sha256",
                    config_hash,
                    "--phase",
                    phase,
                    "--dataset",
                    dataset,
                ],
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            pending.remove(key)
            running[key] = (uuid, process, stream)
        atomic_write_json(
            root / "queue_progress.json",
            dict(
                pending=sorted(pending),
                running=[
                    dict(dataset=k[0], phase=k[1], gpu=v[0], pid=v[1].pid)
                    for k, v in running.items()
                ],
                complete=sorted(done),
                failed=failed,
                attempts={f"{k[0]}/{k[1]}": n for k, n in attempts.items()},
                awaiting_inherited_rgb=sorted(inherited),
            ),
        )
        if pending or running or inherited:
            time.sleep(15)
    if failed:
        raise SystemExit(1)
    d.write(
        root / "summary.json",
        {dataset: d.read(root / dataset / "summary.json") for dataset in datasets},
    )


def main():
    import torch

    from scripts.agrimoe_deterministic_update_v1 import strict_determinism
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.prepare_paired_spectral_training_v1 import prepare
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("queue", "prepare", *ARMS), required=True)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    path = d.checked(ROOT, {"path": str(args.config.resolve()), "sha256": args.config_sha256})
    c = d.read(path)
    _clean_git(ROOT, ["scripts", "agrimoe", "configs", "tests"])
    root = ROOT / c["output_dir"]
    if args.phase == "queue":
        if args.resume:
            d.require(d.digest(root / "registration.json") == args.config_sha256, "Resume registration")
        else:
            root.mkdir(exist_ok=False)
            (root / "registration.json").write_bytes(path.read_bytes())
            for dataset in c.get("datasets", DATASETS):
                (root / dataset).mkdir()
            for dataset, previous in c.get("cache_shards_from", {}).items():
                source = ROOT / previous
                destination = root / dataset
                for receipt_path in sorted(source.glob("private_train_*.json")):
                    receipt = d.read(receipt_path)
                    for filename, digest in (
                        (receipt_path.name, d.digest(receipt_path)),
                        (receipt["path"], receipt["sha256"]),
                    ):
                        source_path = d.checked(source, {"path": filename, "sha256": digest})
                        target_path = destination / filename
                        if target_path.exists():
                            d.require(d.digest(target_path) == digest, "Inherited cache shard")
                        else:
                            os.link(source_path, target_path)
        queue(c, root, path, args.config_sha256, resume=args.resume)
        return
    d.require(
        args.dataset is not None and d.digest(root / "registration.json") == args.config_sha256,
        "Worker matches controller registration",
    )
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        check_gpu_resource(
            dict(
                gpu_uuid=gpu,
                min_free_bytes=minimum_free(c, args.phase) * 1024**2,
                require_no_compute_apps=False,
            )
        )
    except RuntimeError as error:
        if str(error) != "GPU free memory below floor":
            raise
        print("GPU allocation changed before worker initialization; defer admission.", flush=True)
        raise SystemExit(75) from error
    props = torch.cuda.get_device_properties(0)
    d.require(torch.cuda.device_count() == 1 and normalized_uuid(props.uuid) == gpu, "Bound GPU")
    torch.cuda.set_per_process_memory_fraction(c["allocator_gib"] * 1024**3 / props.total_memory)
    torch.set_num_threads(1)
    seed_everything(c["seed"])
    with strict_determinism():
        if args.phase == "prepare":
            prepare(c, root / args.dataset, args.dataset)
        else:
            train(c, root / args.dataset, args.phase)


if __name__ == "__main__":
    main()
