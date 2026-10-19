"""Exclusive GPU lanes: audited Qwen recovery, then the unchanged frozen LLaVA Test."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from scripts import external_qwen_channel_recovery as core
from scripts import run_external_qwen_channel_recovery as recovery


def commands(lock_path: Path, sha: str, seed: int) -> list[tuple[str, list[str]]]:
    if seed not in core.SEEDS:
        raise ValueError("Unregistered seed")
    return [
        (
            f"qwen_{seed}",
            [
                sys.executable,
                "scripts/run_external_qwen_channel_recovery.py",
                "--lock",
                str(lock_path.resolve()),
                "--sha256",
                sha,
                "--job",
                f"qwen_{seed}",
            ],
        ),
        (
            f"llava_{seed}",
            [
                sys.executable,
                "scripts/run_external_track_b_test.py",
                "--lock",
                str(core.SOURCE_LOCK),
                "--sha256",
                core.SOURCE_SHA,
                "--job",
                f"llava_{seed}",
            ],
        ),
    ]


def execute_sequence(steps: list, run_step, verify_step, wait_gpu) -> None:
    for job, command in steps:
        wait_gpu()
        run_step(job, command)
        # A zero process exit code is necessary but not sufficient to start the next model.
        verify_step(job)


def verify_llava_completed(source: dict, job: str) -> None:
    frozen = source["jobs"][job]
    output = core.ROOT / frozen["output"]
    identity = {
        "lock_sha256": core.SOURCE_SHA,
        "job": job,
        "training_summary_sha256": frozen["training_summary"]["sha256"],
    }
    if json.loads((output / "execution_identity.json").read_text()) != identity:
        raise ValueError("LLaVA execution identity mismatch")
    report = json.loads((output / "formal_test_summary.json").read_text())
    core.require_fields(
        report,
        {
            "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
            "identity": identity,
            "model_id": frozen["model_id"],
            "seed": frozen["seed"],
            "sample_count": core.TOTAL,
            "predictions_sha256": core.digest(output / "predictions.jsonl"),
        },
        "Completed original LLaVA Test",
    )
    core.require_fields(
        report["policy_audit"],
        {
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "test_based_selection": False,
            "holdout_used": False,
        },
        "LLaVA completion policy",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--seed", type=int, choices=core.SEEDS, required=True)
    args = parser.parse_args()
    c, source, _ = recovery.load_recovery(args.lock, args.sha256)
    recovery.verify_preflight(c, source, args.sha256)
    job = c["jobs"][f"qwen_{args.seed}"]
    gpu, uuid = job["gpu_index"], job["gpu_uuid"]
    output = core.local_output(c["evidence_output"])
    output.mkdir(parents=True, exist_ok=True)
    from agrimoe.evaluation.formal_runner import _atomic_json

    with (output / f"lane_gpu{gpu}.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {
            "lock_sha256": args.sha256,
            "seed": args.seed,
            "gpu_index": gpu,
            "gpu_uuid": uuid,
            "lane_pid": os.getpid(),
        }

        def status(phase: str, **extra) -> None:
            _atomic_json(
                output / f"lane_gpu{gpu}_status.json",
                {**state, "phase": phase, "updated_at": recovery.utc_now(), **extra},
            )

        env = dict(os.environ)
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": uuid,
                "PYTHONPATH": ".",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "PYTHONUNBUFFERED": "1",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )

        def wait_gpu() -> None:
            while True:
                snapshot = recovery.gpu_snapshot(uuid)
                try:
                    recovery.check_gpu(snapshot, uuid, starting=True, own_pid=os.getpid())
                except RuntimeError:
                    status("WAITING_FOR_FREE_GPU", snapshot=snapshot)
                    print(f"{recovery.utc_now()} waiting GPU{gpu}: {snapshot}", flush=True)
                    time.sleep(recovery.RESOURCE_POLICY["lane_wait_seconds"])
                else:
                    return

        def run_step(name: str, command: list[str]) -> None:
            recovery.load_recovery(args.lock, args.sha256)
            status("RUNNING", job=name, command=command)
            print(f"{recovery.utc_now()} starting {name}: {shlex.join(command)}", flush=True)
            subprocess.run(command, cwd=core.ROOT, env=env, check=True)

        def verify_step(name: str) -> None:
            if name.startswith("qwen_"):
                identity = recovery.identity_for(c, source, name, args.sha256)
                recovery.verify_completed(core.local_output(c["jobs"][name]["output"]), identity)
            else:
                verify_llava_completed(source, name)
            status("JOB_COMPLETED", job=name)
            print(f"{recovery.utc_now()} completion verified {name}", flush=True)

        try:
            execute_sequence(
                commands(args.lock, args.sha256, args.seed), run_step, verify_step, wait_gpu
            )
        except Exception as error:
            status("FAILED_NO_AUTOMATIC_RETRY", error_type=type(error).__name__, error=str(error))
            raise
        status("LANE_COMPLETED", completed_jobs=[f"qwen_{args.seed}", f"llava_{args.seed}"])


if __name__ == "__main__":
    main()
