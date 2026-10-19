"""Resume frozen Qwen Test in an isolated output after a public-input layout audit."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from scripts import external_qwen_channel_recovery as core
from scripts import run_external_track_b_test as original

MODEL_ID = "qwen2_5_vl_3b_instruct"
AUDIT_SHA = "634fe3ab5d826179d1bf46f62f8b1786c6e34cb9026fb0685e193340a7c67ef6"
LANES = {
    20260911: (2, "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0"),
    20260912: (3, "GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75"),
    20260913: (4, "GPU-a680361b-b871-e0f3-0e03-2e317749d1b6"),
}
RESOURCE_POLICY = {
    "start_min_free_mib": 40000,
    "runtime_min_free_mib": 3072,
    "qwen_cuda_memory_fraction": 0.8,
    "require_exclusive_gpu": True,
    "check_every_predictions": 25,
    "lane_wait_seconds": 60,
    "llava_runtime": "unchanged_original_runner",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_audit(c: dict, registration: dict, audit: dict) -> None:
    core.require_fields(
        audit,
        {
            "status": "EXTERNAL_QWEN_CHANNEL_INPUT_AUDIT_COMPLETED",
            "config_sha256": AUDIT_SHA,
            "sample_count": core.TOTAL,
            "prefix_count": core.PREFIX_COUNT,
            "prefix_reuse_compatible": True,
            "prefix_changed_records": [],
            "fixed_geometry_errors": [],
            "model_forwards": 0,
            "parameter_updates": 0,
            "source_lock": c["source_lock"],
            "image_inventory_sha256": c["image_inventory"]["sha256"],
        },
        "Required whole-prefix compatibility",
    )
    if c["prefixes"] != registration["prefixes"]:
        raise ValueError("Recovery prefixes differ from the CPU audit registration")
    for job, entry in c["prefixes"].items():
        core.require_fields(
            audit["prefix_checks"][job],
            {
                "public_identity_order_verified": core.PREFIX_COUNT,
                "prediction_sha256": entry["sha256"],
            },
            "Audited source prefix",
        )


def load_recovery(path: Path, expected: str) -> tuple[dict, dict, dict]:
    c = core.read_bound({"path": str(path), "sha256": expected})
    core.require_fields(
        c,
        {
            "state": "EXTERNAL_QWEN_CHANNEL_RECOVERY_AUTHORIZED",
            "test_allowed": True,
            "holdout_allowed": False,
            "parameter_updates": 0,
            "sample_count": core.TOTAL,
            "prefix_count": core.PREFIX_COUNT,
            "new_prediction_requests_per_seed": core.TOTAL - core.PREFIX_COUNT,
            "batch_size": 1,
            "input_data_format": "channels_last",
            "resource_policy": RESOURCE_POLICY,
        },
        "Recovery lock",
    )
    if (
        core.checked(c["source_lock"]) != core.SOURCE_LOCK
        or c["source_lock"]["sha256"] != core.SOURCE_SHA
        or c["audit_registration"]["sha256"] != AUDIT_SHA
    ):
        raise ValueError("Only the frozen r2 source and registered CPU audit are permitted")
    required = {
        "scripts/run_external_qwen_channel_recovery.py",
        "scripts/run_external_qwen_channel_recovery_lane.py",
        "tests/test_external_qwen_channel_recovery_runner.py",
    }
    if not required.issubset({entry["path"] for entry in c["implementation"]}):
        raise ValueError("Recovery implementation not bound")
    registration = core.read_bound(c["audit_registration"])
    for entry in (
        c["implementation"] + registration["implementation"] + registration["runtime_sources"]
    ):
        core.checked(entry)
    audit = core.read_bound(c["audit"])
    core.checked(c["image_inventory"])
    validate_audit(c, registration, audit)
    source = original.load_lock(core.SOURCE_LOCK, core.SOURCE_SHA)
    expected_jobs = {f"qwen_{seed}" for seed in core.SEEDS}
    if set(c["jobs"]) != expected_jobs or set(c["prefixes"]) != expected_jobs:
        raise ValueError("Recovery must bind exactly the three Qwen jobs")
    for seed, (gpu, uuid) in LANES.items():
        job = f"qwen_{seed}"
        core.require_fields(
            c["jobs"][job],
            {
                "seed": seed,
                "gpu_index": gpu,
                "gpu_uuid": uuid,
                "output": f"outputs/external_track_b_formal_test_r3/qwen/seed_{seed}",
            },
            "GPU/seed/output lane",
        )
        core.require_fields(source["jobs"][job], {"seed": seed, "model_id": MODEL_ID}, job)
        output = core.local_output(c["jobs"][job]["output"])
        if output != core.ROOT / c["jobs"][job]["output"]:
            raise ValueError("Recovery output must not be redirected by symlinks")
        prefix = core.checked(c["prefixes"][job])
        if prefix != core.ROOT / source["jobs"][job]["output"] / "predictions.jsonl":
            raise ValueError("Prefix is not the frozen source output")
        if prefix.stat().st_size != c["prefix_bytes"][job]:
            raise ValueError("Source prefix byte count changed")
        old_identity = core.read_bound(registration["prefix_identities"][job])
        core.require_fields(
            old_identity,
            {
                "lock_sha256": core.SOURCE_SHA,
                "job": job,
                "training_summary_sha256": source["jobs"][job]["training_summary"]["sha256"],
            },
            "Source execution identity",
        )
    return c, source, audit


def verify_training(source: dict, job: str) -> tuple[dict, dict]:
    from scripts import run_track_b_qwen_unified as base
    from scripts.run_track_b_external_formal_train import (
        load_training_lock,
        validate_completion_summary,
    )

    frozen = source["jobs"][job]
    summary = core.read_bound(frozen["training_summary"])
    for name, identity in summary["checkpoint"]["files"].items():
        core.checked({"path": str(Path(summary["checkpoint"]["path"]) / name), **identity})
    training_path = core.checked(source["training_lock"])
    training, training_sha = load_training_lock(training_path, source["training_lock"]["sha256"])
    validate_completion_summary(
        lock=training,
        lock_sha=training_sha,
        lock_path=training_path,
        recipe=training["recipes"][MODEL_ID],
        model_id=MODEL_ID,
        seed=frozen["seed"],
        output_dir=Path(summary["trainer_state"]["path"]).parent,
    )
    config = core.read_bound(summary["base_config"])
    base.verify_implementation(config)
    base.verify_model_identity(config)
    return summary, config


def sample_public(sample, position: int) -> dict:
    return {
        "position": position,
        "dataset": sample.dataset,
        "split": sample.split,
        "question_id": sample.question_id,
        "sample_id": sample.sample_id,
        "task_category": sample.task_category,
        "image_paths": [str(p) for p in sample.image_paths],
    }


def make_prompt(sample):
    from agrimoe.evaluation.formal_runner import image_layout_text
    from agrimoe.evaluation.formal_vlm import build_formal_prompt

    return build_formal_prompt(
        sample.question,
        answer_mode=sample.answer_mode,
        options=sample.options,
        valid_letters=sample.valid_letters,
        image_layout=image_layout_text(sample),
    )


def load_samples(source: dict, audit: dict) -> list:
    from agrimoe.data.formal import RetainedEvaluationDataset
    from agrimoe.evaluation.formal_runner import from_retained_sample

    samples = []
    for entry in source["manifests"]:
        dataset = RetainedEvaluationDataset(
            core.checked(entry),
            expected_manifest_sha256=entry["sha256"],
            verify_image_hashes=True,
        )
        if len(dataset) != entry["records"]:
            raise ValueError("Manifest count mismatch")
        samples.extend(from_retained_sample(sample) for sample in dataset)
        print(f"{utc_now()} Verified {entry['name']}: {len(dataset)}", flush=True)
    original.validate_sample_identity(samples, core.TOTAL)
    public_digest = hashlib.sha256()
    for position, sample in enumerate(samples):
        public_digest.update(
            (json.dumps(sample_public(sample, position), sort_keys=True) + "\n").encode()
        )
        prompt = make_prompt(sample)
        if "<image>" in prompt.user or "<image>" in prompt.system:
            raise ValueError("Unexpected native image placeholder in the frozen shared prompt")
    if public_digest.hexdigest() != audit["public_identity_sha256"]:
        raise ValueError("Source-backed sample order differs from the public input audit")
    return samples


def validate_row(row: dict, sample, position: int) -> None:
    core.validate_prefix_row(row, sample_public(sample, position), model_id=MODEL_ID)
    core.require_fields(
        row,
        {
            "question": sample.question,
            "answer_mode": sample.answer_mode,
            "options": list(sample.options),
            "valid_letters": list(sample.valid_letters),
            "image_labels": list(sample.image_labels),
        },
        "Resume public prompt",
    )
    if type(row.get("prediction")) is not str or type(row.get("reference")) is not str:
        raise ValueError("Resume prediction/reference schema invalid")
    # Reference integrity is checked for scoring only, never to select the repair or decode.
    if row["reference"] != sample.reference:
        raise ValueError("Resume scoring reference differs from the frozen source")


def read_rows(path: Path, samples: list, minimum: int) -> list[dict]:
    rows = []
    with path.open() as stream:
        for position, line in enumerate(stream):
            if not line.endswith("\n") or not line.strip() or position >= len(samples):
                raise ValueError("Partial/blank/extra prediction row; refusing to truncate or skip")
            row = json.loads(line)
            validate_row(row, samples[position], position)
            rows.append(row)
    if len(rows) < minimum:
        raise ValueError("Prediction file is shorter than the registered prefix")
    return rows


def verify_prefix_bytes(path: Path, size: int, expected: str) -> None:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        remaining = size
        while remaining:
            block = stream.read(min(4 * 1024 * 1024, remaining))
            if not block:
                raise ValueError("Incomplete inherited prefix bytes")
            value.update(block)
            remaining -= len(block)
    if value.hexdigest() != expected:
        raise ValueError("Inherited prefix bytes changed")


def inherit_prefix(source: Path, target: Path, size: int, expected: str) -> None:
    if source.resolve() == target.resolve():
        raise ValueError("Recovery must not write the source prefix")
    if source.stat().st_size != size or core.digest(source) != expected:
        raise ValueError("Source prefix changed before copy")
    if not target.exists():
        temporary = target.with_suffix(".jsonl.inherit.tmp")
        # A leftover temporary is evidence of interrupted setup; never overwrite it silently.
        with source.open("rb") as old, temporary.open("xb") as new:
            shutil.copyfileobj(old, new, length=4 * 1024 * 1024)
            new.flush()
            os.fsync(new.fileno())
        verify_prefix_bytes(temporary, size, expected)
        if temporary.stat().st_size != size:
            raise ValueError("Source grew during prefix copy")
        temporary.replace(target)
    verify_prefix_bytes(target, size, expected)


def gpu_snapshot(uuid: str) -> dict:
    result = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-gpu=uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )
    if len(result) != 1:
        raise RuntimeError("Expected exactly one physical GPU")
    actual, free = [part.strip() for part in result[0].split(",")]
    if actual != uuid:
        raise RuntimeError("Physical GPU UUID mismatch")
    apps = (
        subprocess.check_output(
            ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
        )
        .strip()
        .splitlines()
    )
    if any(not line.strip().isdigit() for line in apps):
        raise RuntimeError("Cannot verify GPU compute-process ownership")
    return {"gpu_uuid": actual, "free_mib": int(free), "pids": [int(p) for p in apps]}


def check_gpu(snapshot: dict, uuid: str, *, starting: bool, own_pid: int) -> None:
    if snapshot["gpu_uuid"] != uuid:
        raise PermissionError("GPU UUID mismatch")
    others = set(snapshot["pids"]) - ({own_pid} if not starting else set())
    minimum = RESOURCE_POLICY["start_min_free_mib" if starting else "runtime_min_free_mib"]
    if others or snapshot["free_mib"] < minimum:
        raise RuntimeError(f"GPU not safely available: {snapshot}")


def identity_for(c: dict, source: dict, job: str, sha: str) -> dict:
    return {
        "lock_sha256": sha,
        "source_lock_sha256": core.SOURCE_SHA,
        "job": job,
        "training_summary_sha256": source["jobs"][job]["training_summary"]["sha256"],
        "input_audit_sha256": c["audit"]["sha256"],
        "inherited_prefix_sha256": c["prefixes"][job]["sha256"],
        "inherited_prefix_bytes": c["prefix_bytes"][job],
        "inherited_predictions": core.PREFIX_COUNT,
        "input_data_format": "channels_last",
    }


def verify_preflight(c: dict, source: dict, sha: str) -> None:
    path = core.local_output(c["evidence_output"]) / "preflight_qwen_20260911.json"
    core.require_fields(
        json.loads(path.read_text()),
        {
            "status": "QWEN_RECOVERY_PREFLIGHT_PASSED",
            "identity": identity_for(c, source, "qwen_20260911", sha),
            "sample_count": core.TOTAL,
            "prefix_count": core.PREFIX_COUNT,
            "shared_prompts_without_native_image_marker": core.TOTAL,
            "model_forwards": 0,
            "parameter_updates": 0,
        },
        "Required CPU source/prompt preflight",
    )


def prepare_output(output: Path, identity: dict) -> None:
    from agrimoe.evaluation.formal_runner import _atomic_json

    path = output / "execution_identity.json"
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError("Recovery resume execution identity mismatch")
    elif any(output.glob("*.json*")):
        raise ValueError("Existing output artifacts without execution identity")
    else:
        _atomic_json(path, identity)


def verify_completed(output: Path, identity: dict) -> dict:
    report = json.loads((output / "formal_test_summary.json").read_text())
    core.require_fields(
        report,
        {
            "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
            "identity": identity,
            "model_id": MODEL_ID,
            "seed": int(identity["job"].removeprefix("qwen_")),
            "sample_count": core.TOTAL,
            "predictions_sha256": core.digest(output / "predictions.jsonl"),
        },
        "Completed Qwen recovery",
    )
    core.require_fields(
        report["policy_audit"],
        {
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "test_based_selection": False,
            "holdout_used": False,
        },
        "Completion policy",
    )
    return report


def generate_row(adapter, sample) -> dict:
    from agrimoe.evaluation.formal_runner import _prediction_row, inference_view

    prediction = adapter.generate(inference_view(sample), make_prompt(sample))
    row = _prediction_row(sample, prediction, model_id=MODEL_ID)
    row["grid_sha256"] = None
    return row


def run_predictions(
    adapter, samples: list, rows: list, raw: Path, output: Path, identity: dict, gpu_check
) -> None:
    from agrimoe.evaluation.formal_runner import _append_jsonl, _atomic_json

    for position in range(len(rows), len(samples)):
        if (position - core.PREFIX_COUNT) % RESOURCE_POLICY["check_every_predictions"] == 0:
            gpu_check()
        row = generate_row(adapter, samples[position])
        _append_jsonl(raw, row)
        rows.append(row)
        if position == core.PREFIX_COUNT or len(rows) % 25 == 0 or len(rows) == len(samples):
            _atomic_json(
                output / "status.json",
                {
                    "status": "QWEN_RECOVERY_RUNNING",
                    "updated_at": utc_now(),
                    "identity": identity,
                    "completed_predictions": len(rows),
                    "total_predictions": len(samples),
                    "inherited_predictions": core.PREFIX_COUNT,
                    "new_predictions_saved": len(rows) - core.PREFIX_COUNT,
                    "last_public_identity": sample_public(samples[position], position),
                    "parameter_updates": 0,
                },
            )
            print(f"{utc_now()} {identity['job']} evaluated={len(rows)}/{len(samples)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--job", choices=[f"qwen_{s}" for s in core.SEEDS], required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    c, source, audit = load_recovery(args.lock, args.sha256)
    job = c["jobs"][args.job]
    if args.validate_only:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise PermissionError("Validate-only requires CPU-only visibility")
    elif os.environ.get("CUDA_VISIBLE_DEVICES") != job["gpu_uuid"]:
        raise PermissionError("Recovery requires exactly the registered physical GPU UUID")
    summary, config = verify_training(source, args.job)
    identity = identity_for(c, source, args.job, args.sha256)
    from agrimoe.evaluation.formal_runner import _atomic_json

    if args.validate_only:
        samples = load_samples(source, audit)
        rows = read_rows(core.checked(c["prefixes"][args.job]), samples, core.PREFIX_COUNT)
        if len(rows) != core.PREFIX_COUNT:
            raise ValueError("Source prefix count changed")
        _atomic_json(
            core.local_output(c["evidence_output"]) / f"preflight_{args.job}.json",
            {
                "status": "QWEN_RECOVERY_PREFLIGHT_PASSED",
                "identity": identity,
                "sample_count": len(samples),
                "prefix_count": len(rows),
                "shared_prompts_without_native_image_marker": len(samples),
                "model_forwards": 0,
                "parameter_updates": 0,
                "updated_at": utc_now(),
            },
        )
        print(
            f"PASS {args.job}: full source/prefix/prompt validation; zero model forwards",
            flush=True,
        )
        return
    verify_preflight(c, source, args.sha256)
    output = core.local_output(job["output"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_output(output, identity)
        raw = output / "predictions.jsonl"
        inherit_prefix(
            core.checked(c["prefixes"][args.job]),
            raw,
            c["prefix_bytes"][args.job],
            c["prefixes"][args.job]["sha256"],
        )
        if (output / "formal_test_summary.json").exists():
            verify_completed(output, identity)
            print(f"Already complete: {args.job}", flush=True)
            return
        samples = load_samples(source, audit)
        rows = read_rows(raw, samples, core.PREFIX_COUNT)
        print(f"{utc_now()} Resume {args.job}: {len(rows)}/{len(samples)}", flush=True)
        if len(rows) < len(samples):
            check_gpu(
                gpu_snapshot(job["gpu_uuid"]), job["gpu_uuid"], starting=True, own_pid=os.getpid()
            )
            import torch

            if torch.cuda.device_count() != 1:
                raise PermissionError("Expected one visible CUDA device")
            torch.cuda.set_per_process_memory_fraction(
                RESOURCE_POLICY["qwen_cuda_memory_fraction"], device=0
            )
            from agrimoe.models.formal_vlm.qwen import Qwen25VLFormalAdapter

            model = config["model"]
            adapter = Qwen25VLFormalAdapter(
                core.ROOT / model["path"],
                adapter_path=Path(summary["checkpoint"]["path"]),
                min_pixels=model["min_pixels"],
                max_pixels=model["max_pixels"],
            )
            adapter.processor = core.ChannelsLastProcessor(adapter.processor)
            run_predictions(
                adapter,
                samples,
                rows,
                raw,
                output,
                identity,
                lambda: check_gpu(
                    gpu_snapshot(job["gpu_uuid"]),
                    job["gpu_uuid"],
                    starting=False,
                    own_pid=os.getpid(),
                ),
            )
            del adapter
            torch.cuda.empty_cache()
        if len(rows) != core.TOTAL:
            raise ValueError("Refusing an incomplete Test report")
        # Revalidate all bound source/implementation artifacts before sealing the result.
        load_recovery(args.lock, args.sha256)
        verify_prefix_bytes(raw, c["prefix_bytes"][args.job], c["prefixes"][args.job]["sha256"])
        from agrimoe.evaluation.formal_vlm import score_prediction_rows

        metrics = {k: v for k, v in score_prediction_rows(rows).items() if k != "per_sample"}
        metrics["by_dataset"] = {}
        for dataset in sorted({row["dataset"] for row in rows}):
            scored = score_prediction_rows([row for row in rows if row["dataset"] == dataset])
            metrics["by_dataset"][dataset] = {k: v for k, v in scored.items() if k != "per_sample"}
        _atomic_json(
            output / "formal_test_summary.json",
            {
                "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
                "identity": identity,
                "model_id": MODEL_ID,
                "seed": job["seed"],
                "sample_count": len(rows),
                "metrics": metrics,
                "predictions_sha256": core.digest(raw),
                "policy_audit": {
                    "optimizer_steps": 0,
                    "parameter_updates": 0,
                    "test_based_selection": False,
                    "holdout_used": False,
                },
                "recovery": {
                    "inherited_predictions": core.PREFIX_COUNT,
                    "new_predictions_saved": core.TOTAL - core.PREFIX_COUNT,
                    "internal_autoregressive_forward_calls": (
                        "not instrumented; counts above are prediction requests"
                    ),
                    "source_predictions_unchanged": True,
                    "only_inference_change": "Explicit channels_last for RGB-converted PIL inputs",
                },
            },
        )
        verify_completed(output, identity)
        _atomic_json(
            output / "status.json",
            {
                "status": "QWEN_RECOVERY_COMPLETED",
                "identity": identity,
                "completed_predictions": len(rows),
                "total_predictions": core.TOTAL,
                "updated_at": utc_now(),
                "parameter_updates": 0,
            },
        )
        print(f"{utc_now()} COMPLETED {args.job}", flush=True)


if __name__ == "__main__":
    main()
