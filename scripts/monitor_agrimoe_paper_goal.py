#!/usr/bin/env python3
"""Read-only local heartbeat for the registered confirmation; never open references."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/native_dense_gpu3_confirmation_continuation_20261008_v1"
NATIVE_SHA = "9d569a58391ed10a845279da6952302e5099ed676ae622dd526cf209faa26a36"
ARMS = ("native", "adapted", "adapted_no_image", "adapted_wrong_image")


def snapshot(output, pid):
    progress = json.loads((output / "progress.json").read_text())
    counts = {}
    for arm in ARMS:
        for kind in ("predictions", "checkpoint"):
            path = output / f"{arm}_{kind}.json"
            if path.exists():
                count = len(json.loads(path.read_text())["records"])
                if count > 400 or kind == "predictions" and count != 400:
                    raise ValueError("Prediction count violates registered cohort")
                counts[f"{arm}_{kind}"] = count
    native = output / "native_predictions.json"
    if hashlib.sha256(native.read_bytes()).hexdigest() != NATIVE_SHA:
        raise ValueError("Immutable native predictions changed")
    seal = output / "prediction_seal.json"
    scoring = output / "scoring_started.json"
    report = output / "confirmation_report.json"
    if (
        scoring.exists() or report.exists() or progress.get("references_read") is True
    ) and not seal.exists():
        raise PermissionError("Reference/scoring activity before prediction seal")
    if seal.exists():
        stored = json.loads(seal.read_text())
        expected = {f"{arm}_predictions.json" for arm in ARMS}
        if set(stored["sha256"]) != expected:
            raise ValueError("Seal does not cover exactly four arms")
        for name, value in stored["sha256"].items():
            if hashlib.sha256((output / name).read_bytes()).hexdigest() != value:
                raise ValueError("Sealed prediction hash differs")
    return {
        "timestamp": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "phase": progress.get("phase"),
        "arm": progress.get("arm"),
        "references_read_by_inference_process": progress.get("references_read", False),
        "monitor_references_opened": False,
        "counts": counts,
        "seal_exists": seal.exists(),
        "report_exists": report.exists(),
        "worker_pid": pid,
        "worker_alive": Path(f"/proc/{pid}").exists(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--journal", type=Path, required=True)
    args = parser.parse_args()
    previous = {}
    with args.journal.open("x") as journal:
        while True:
            status = snapshot(OUTPUT, args.pid)
            for name, count in status["counts"].items():
                if name in previous and count < previous[name]:
                    raise ValueError("Durable prediction count moved backwards")
            previous.update(status["counts"])
            journal.write(json.dumps(status, ensure_ascii=False) + "\n")
            journal.flush()
            if status["report_exists"] or not status["worker_alive"]:
                print(json.dumps(status), flush=True)
                return 0 if status["report_exists"] else 1
            time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
