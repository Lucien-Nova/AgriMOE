"""Serialization-only repair of the role-clip output terminal audit.

V1 completed every substantive replay check, then compared an in-memory mapping
with integer exposure keys to its JSON representation with string keys. This
wrapper canonicalizes only those three keys before invoking the unchanged V1
audit and publishing logic.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

from scripts import audit_w35_role_clip_outputs as v1

ROOT = v1.ROOT
OUTPUT = ROOT / "outputs/w35_role_clip_output_terminal_audit_20260911_v2"
V1_REGISTRATION = {
    "path": str(
        ROOT / "configs/formal_comparisons/stage3/w35_role_clip_output_terminal_audit_v1.json"
    ),
    "sha256": "cb704f11d2fe3ec418663d89f536356fef0a912fae934a5c178e26cfe47c792d",
}
FAILURE_LOG = ROOT / v1.runner.LOGDIR / "terminal_audit.log"
IMPLEMENTATION = (Path(__file__).resolve(), ROOT / "tests/test_w35_role_clip_output_terminal_v2.py")


def binding(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": v1.runner.sha256(path)}


def registration_template():
    return {
        "status": "ROLE_CLIP_OUTPUT_TERMINAL_AUDIT_V2_REGISTERED",
        "repair": "json_integer_exposure_keys_only",
        "source_registration": V1_REGISTRATION,
        "source_failure_log": binding(FAILURE_LOG),
        "implementation": [binding(path) for path in IMPLEMENTATION],
        "output": str(OUTPUT),
        "automatic_promotion": False,
        "automatic_training": False,
        **v1.ZERO,
    }


def canonical_analysis_json(value, path):
    if Path(path).resolve() != (ROOT / v1.runner.OUTPUT / "analysis.json").resolve():
        return value
    result = dict(value)
    pairs = result.get("pairs")
    if not isinstance(pairs, dict) or set(pairs) != {"64", "128", "192"}:
        raise ValueError("Unexpected serialized common-exposure keys")
    result["pairs"] = {int(key): item for key, item in pairs.items()}
    return result


class Inputs(v1.evidence.Inputs):
    def json(self, path, expected=None):
        return canonical_analysis_json(super().json(path, expected), path)


def load_registration(path, digest, inputs):
    v1.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "V2 audit is CPU-only")
    config = inputs.bound_json({"path": str(path), "sha256": digest})
    v1.require(config == registration_template(), "V2 registration differs")
    inputs.bind(config["source_registration"])
    inputs.bind(config["source_failure_log"])
    for entry in config["implementation"]:
        inputs.bind(entry)
    failure = Path(config["source_failure_log"]["path"]).read_text()
    v1.require(
        "ValueError: Candidate/paired analysis differs" in failure,
        "V1 did not fail at the registered serialization comparison",
    )
    return config


def publish(inputs, config, result, digest):
    v1.require(not OUTPUT.exists(), "Never replace V2 terminal audit")
    result = {
        **result,
        "status": "ROLE_CLIP_COMPLETE_OUTPUT_TERMINAL_AUDIT_V2_PASS",
        "repair": config["repair"],
        "registration_sha256": digest,
        "source_failure_log": config["source_failure_log"],
    }
    inputs.recheck()
    OUTPUT.mkdir(exist_ok=False)
    v1.runner.write_json(OUTPUT / "audit.json", result)
    v1.runner.write_json(
        OUTPUT / "input_artifacts.json", {"artifacts": list(inputs.artifacts.values())}
    )
    with (OUTPUT / "report.md").open("x") as handle:
        handle.write(
            "# AgriMoE裁剪输出终态复核v2\n\n"
            "v1已通过全部实质检查，仅因JSON将64/128/192整数键转成字符串而终止。"
            "v2只规范化这些键，未改评分、候选资格或输入。\n\n"
            "8组×332条输出、统一评分、报告及候选资格复算一致。"
            "历史Train-monitor不是完整Development/Test。\n\n"
            "待登记Development候选："
            + json.dumps(result["candidates_for_development_registration"], ensure_ascii=False)
            + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    inputs = Inputs()
    config = load_registration(args.registration, args.sha256, inputs)
    with (ROOT / v1.runner.LOGDIR / "terminal_audit_v2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        v1.require(not v1.evidence.process_running(v1.PID, v1.START), "Source output is active")
        result = v1.audit(inputs, config)
        publish(inputs, config, result, args.sha256)
        print("ROLE_CLIP_COMPLETE_OUTPUT_TERMINAL_AUDIT_V2_PASS", flush=True)


if __name__ == "__main__":
    main()
