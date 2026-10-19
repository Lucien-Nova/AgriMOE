#!/usr/bin/env python3
"""Engineering retry for the frozen W24 v7 raw-image efficiency benchmark."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from agrimoe.data import ConceptVocabulary, OnlineVisionLanguageCollator, Stage2BOnlineDataset
from agrimoe.data.stage4_cache import sha256_file
from scripts import benchmark_uft_r2s_w24_v7_efficiency as v1
from scripts import run_uft_r2s_w22r_composite_smoke as smoke
from scripts import train_uft_r2s_w24_progressive_unfreeze as workspace


EXPECTED_STATUS = "W24_V7_CONTROLLED_EFFICIENCY_ENGINEERING_RETRY_PREREGISTERED"
_load_v1_protocol = v1.load_protocol


def online_record(record: dict[str, Any], *, question: str, answer: str) -> dict[str, Any]:
    """Adapt one immutable cache record to the online dataset's metadata schema."""
    adapted = dict(record)
    if "split" in adapted or not adapted.get("partition"):
        raise ValueError("efficiency source partition schema changed")
    adapted["split"] = str(adapted["partition"])
    adapted["question"] = question
    adapted["answer"] = answer
    return adapted


def matched_online_batch(
    payload: dict[str, Any], index: int, vocabulary: ConceptVocabulary, batch_size: int
) -> Any:
    frozen_sample = smoke.StrongBaselineDataset(payload, [index], condition="matched")[0]
    record = online_record(
        payload["records"][index],
        question=frozen_sample.question,
        answer=frozen_sample.answer,
    )
    dataset = Stage2BOnlineDataset(
        [record] * batch_size,
        verify_image_sha256=True,
    )
    return OnlineVisionLanguageCollator(vocabulary)(
        [dataset[position] for position in range(len(dataset))]
    )


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    retry_path = args.protocol.resolve()
    observed_retry_sha = sha256_file(retry_path)
    if observed_retry_sha != args.protocol_sha256:
        raise ValueError("W24 v7 efficiency retry protocol SHA-256 mismatch")
    retry = json.loads(retry_path.read_text())
    if retry.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize the efficiency engineering retry")

    base_spec = retry.get("base_protocol", {})
    base_path = workspace.resolve_workspace_path(base_spec.get("path", ""))
    if sha256_file(base_path) != base_spec.get("sha256"):
        raise ValueError("frozen v1 efficiency protocol changed")
    base = json.loads(base_path.read_text())
    base_output = workspace.resolve_workspace_path(base["execution"]["output"])
    base_args = argparse.Namespace(
        protocol=base_path,
        protocol_sha256=base_spec["sha256"],
        output=base_output,
        physical_gpu_index=args.physical_gpu_index,
    )
    protocol, audit, training_protocol = _load_v1_protocol(base_args)

    output = workspace.resolve_workspace_path(retry["execution"]["output"])
    if args.output.resolve() != output.resolve():
        raise ValueError("efficiency retry output differs from protocol")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite efficiency retry result: {output}")
    if retry.get("data_boundary") != protocol.get("data_boundary"):
        raise ValueError("efficiency retry data boundary differs from frozen v1")
    if retry.get("hardware") != protocol.get("hardware"):
        raise ValueError("efficiency retry hardware gate differs from frozen v1")
    if retry.get("execution", {}).get("inherited_except_output") is not True:
        raise ValueError("efficiency retry execution inheritance is not explicit")
    for relative, expected in retry.get("retry_implementation_sha256", {}).items():
        path = workspace.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"efficiency retry implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    protocol = deepcopy(protocol)
    protocol["scope"] = retry["scope"]
    protocol["execution"]["output"] = retry["execution"]["output"]
    audit["base_protocol"] = audit["protocol"]
    audit["protocol"] = {"path": str(retry_path), "sha256": observed_retry_sha}
    audit["output"] = str(output)
    audit["engineering_retry"] = {
        "reason": retry["reason"],
        "schema_adapter": "record.split = record.partition on an in-memory copy",
        "sample_selection_changed": False,
        "cache_mutated": False,
    }
    return protocol, audit, training_protocol


def main() -> None:
    v1.load_protocol = load_protocol
    v1.matched_online_batch = matched_online_batch
    v1.main()


if __name__ == "__main__":
    main()
