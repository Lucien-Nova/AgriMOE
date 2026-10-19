#!/usr/bin/env python3
"""Apply the preregistered W19-A8I feasibility-only identity-build retry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import sha256_file
from scripts import build_uft_r2s_w19a8i_confirmation_manifest as base
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    resolve_workspace_path,
    verify_file,
)


RETRY_STATUS = "W19A8I_REPLACEMENT_CONFIRMATION_IDENTITY_BUILD_V2_PREREGISTERED"
PARENT_LOAD_PROTOCOL = base.load_protocol


def load_retry_protocol(args: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge only the registered prefilter count and retry output into the parent."""

    retry_path = args.protocol.resolve()
    retry_audit = verify_file(retry_path, args.protocol_sha256, "retry protocol")
    retry = json.loads(retry_path.read_text())
    if retry.get("status") != RETRY_STATUS:
        raise ValueError("protocol does not authorize W19-A8I v2")
    retry_implementation = retry["retry_implementation"]
    retry_implementation_path = resolve_workspace_path(retry_implementation["path"])
    if retry_implementation_path.resolve() != Path(__file__).resolve():
        raise ValueError("W19-A8I v2 implementation path differs")
    retry_implementation_audit = verify_file(
        retry_implementation_path,
        retry_implementation["sha256"],
        "W19-A8I v2 implementation",
    )
    parent_specification = retry["parent_protocol"]
    parent_path = resolve_workspace_path(parent_specification["path"])
    parent_audit = verify_file(
        parent_path, parent_specification["sha256"], "W19-A8I parent protocol"
    )
    protocol = json.loads(parent_path.read_text())
    if protocol.get("status") != parent_specification["required_status"]:
        raise ValueError("W19-A8I v2 parent status differs")
    failed = retry["failed_attempt"]
    failed_log = verify_file(
        resolve_workspace_path(failed["log"]),
        failed["log_sha256"],
        "W19-A8I failed log",
    )
    failed_implementation = verify_file(
        resolve_workspace_path(failed["implementation"]),
        failed["implementation_sha256"],
        "W19-A8I failed implementation",
    )
    correction = retry["authorized_correction"]
    if correction["field"] != "selection.prefilter_image_count":
        raise ValueError("W19-A8I v2 correction field differs")
    unchanged_flags = (
        "seed_change",
        "rank_change",
        "domain_rule_change",
        "category_or_quota_change",
        "exclusion_change",
        "model_output_use",
        "answer_text_use",
    )
    if any(bool(correction[name]) for name in unchanged_flags):
        raise ValueError("W19-A8I v2 authorizes an unregistered selection change")
    if protocol["selection"]["prefilter_image_count"] != correction["parent_value"]:
        raise ValueError("W19-A8I parent prefilter differs from the registered value")
    if retry["acceptance_override"]["prefilter_image_count"] != correction[
        "corrected_value"
    ]:
        raise ValueError("W19-A8I v2 acceptance override differs")
    protocol["selection"]["prefilter_image_count"] = correction["corrected_value"]
    protocol["acceptance"]["prefilter_image_count"] = retry["acceptance_override"][
        "prefilter_image_count"
    ]
    protocol["output"] = retry["retry_execution"]["output"]
    if args.output.resolve() != resolve_workspace_path(protocol["output"]).resolve():
        raise ValueError("W19-A8I v2 output differs from preregistration")
    if args.output.exists():
        raise FileExistsError(args.output)

    # Verify the unchanged parent against its own preregistered output path. Passing
    # the retry output here would fail the parent's output-integrity check.
    parent_output = resolve_workspace_path(json.loads(parent_path.read_text())["output"])
    parent_args = type(args)(
        protocol=parent_path,
        protocol_sha256=parent_specification["sha256"],
        output=parent_output,
    )
    # Keep the original callable because main() temporarily replaces base.load_protocol
    # with this retry loader.
    parent_protocol, artifact_audit = PARENT_LOAD_PROTOCOL(parent_args)
    parent_protocol["selection"]["prefilter_image_count"] = correction[
        "corrected_value"
    ]
    parent_protocol["acceptance"]["prefilter_image_count"] = retry[
        "acceptance_override"
    ]["prefilter_image_count"]
    parent_protocol["output"] = retry["retry_execution"]["output"]
    artifact_audit["retry"] = {
        "protocol": retry_audit,
        "parent_protocol": parent_audit,
        "failed_log": failed_log,
        "failed_implementation": failed_implementation,
        "correction": correction,
        "retry_implementation": retry_implementation_audit,
        "retry_runner_sha256": sha256_file(Path(__file__)),
    }
    return parent_protocol, artifact_audit


def main() -> None:
    base.load_protocol = load_retry_protocol
    base.main()


if __name__ == "__main__":
    main()
