#!/usr/bin/env python3
"""Create preregistered RSGPT prompt-repair jobs from one frozen Calibration subset."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    return parser.parse_args()


def split_question(record: dict[str, Any]) -> tuple[str, str]:
    """Recover the frozen question and answer-format instruction without references."""

    parts = record["prompt"]["user"].rsplit("\n\n", 1)
    if len(parts) != 2:
        raise ValueError(f"Cannot split frozen prompt: {record['sample_id']}")
    return parts[0].strip(), parts[1].strip()


def main() -> None:
    args = parse_args()
    if file_sha256(args.config.resolve()) != args.config_sha256:
        raise ValueError("RSGPT prompt-repair config SHA-256 mismatch")
    config = json.loads(args.config.read_text())
    if config.get("state") != "PREREGISTERED_CALIBRATION_ONLY":
        raise PermissionError("RSGPT prompt repair is not Calibration-only")

    source_path = Path(config["source_job"]["path"])
    if file_sha256(source_path) != config["source_job"]["sha256"]:
        raise ValueError("RSGPT source diagnostic job drifted")
    source = json.loads(source_path.read_text())
    if source.get("split") != "calibration" or source.get("sealed_test_forward_count") != 0:
        raise PermissionError("RSGPT prompt repair accepts only sealed Calibration jobs")

    summaries = []
    for candidate in config["candidates"]:
        job = deepcopy(source)
        job["scope"] = config["scope"]
        job["candidate_id"] = candidate["candidate_id"]
        for record in job["records"]:
            question, format_instruction = split_question(record)
            model_prompt = candidate["template"].format(
                question=question,
                format_instruction=format_instruction,
            )
            # Keep the frozen suffix so the registered worker can verify the answer mode,
            # while its official_direct mode forwards only model_prompt to RSGPT.
            record["prompt"]["user"] = f"{model_prompt}\n\n{format_instruction}"
        output_path = Path(candidate["job"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(job, indent=2, ensure_ascii=False) + "\n")
        summaries.append(
            {
                "candidate_id": candidate["candidate_id"],
                "records": len(job["records"]),
                "job": str(output_path),
                "sha256": file_sha256(output_path),
            }
        )
    print(json.dumps({"status": "PASS", "jobs": summaries}, indent=2))


if __name__ == "__main__":
    main()
