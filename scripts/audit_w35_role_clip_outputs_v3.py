"""Registration-plumbing repair over the serialization-only V2 audit."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

from scripts import audit_w35_role_clip_outputs_v2 as v2

v1 = v2.v1
ROOT = v2.ROOT
OUTPUT = ROOT / "outputs/w35_role_clip_output_terminal_audit_20260911_v3"
V2_REGISTRATION = {
    "path": str(
        ROOT / "configs/formal_comparisons/stage3/w35_role_clip_output_terminal_audit_v2.json"
    ),
    "sha256": "e8cef9bd248a93ea9345da04e96c8e5bb6e87946284c5eb61ccf8328752dacc3",
}
V2_FAILURE_LOG = ROOT / v1.runner.LOGDIR / "terminal_audit_v2.log"
IMPLEMENTATION = (Path(__file__).resolve(), ROOT / "tests/test_w35_role_clip_output_terminal_v3.py")


def registration_template():
    return {
        "status": "ROLE_CLIP_OUTPUT_TERMINAL_AUDIT_V3_REGISTERED",
        "repairs": ["json_integer_exposure_keys_only", "pass_original_full_config_to_v1_audit"],
        "source_registration": v2.V1_REGISTRATION,
        "v2_registration": V2_REGISTRATION,
        "v2_failure_log": v2.binding(V2_FAILURE_LOG),
        "implementation": [v2.binding(path) for path in IMPLEMENTATION],
        "output": str(OUTPUT),
        "automatic_promotion": False,
        "automatic_training": False,
        **v1.ZERO,
    }


def load_registration(path, digest, inputs):
    v1.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "V3 audit is CPU-only")
    config = inputs.bound_json({"path": str(path), "sha256": digest})
    v1.require(config == registration_template(), "V3 registration differs")
    for key in ("source_registration", "v2_registration", "v2_failure_log"):
        inputs.bind(config[key])
    for entry in config["implementation"]:
        inputs.bind(entry)
    failure = Path(config["v2_failure_log"]["path"]).read_text()
    v1.require("KeyError: 'cpu_audit'" in failure, "V2 registered failure differs")
    source = v1.load_registration(
        Path(config["source_registration"]["path"]),
        config["source_registration"]["sha256"],
        inputs,
    )
    v1.require(
        "cpu_audit" in source and source["output_config"]["sha256"] == v1.CONFIG_SHA,
        "Original full audit configuration required",
    )
    return config, source


def publish(inputs, config, result, digest):
    v1.require(not OUTPUT.exists(), "Never replace V3 terminal audit")
    result = {
        **result,
        "status": "ROLE_CLIP_COMPLETE_OUTPUT_TERMINAL_AUDIT_V3_PASS",
        "repairs": config["repairs"],
        "registration_sha256": digest,
        "v2_failure_log": config["v2_failure_log"],
    }
    inputs.recheck()
    OUTPUT.mkdir(exist_ok=False)
    v1.runner.write_json(OUTPUT / "audit.json", result)
    v1.runner.write_json(
        OUTPUT / "input_artifacts.json", {"artifacts": list(inputs.artifacts.values())}
    )
    with (OUTPUT / "report.md").open("x") as handle:
        handle.write(
            "# AgriMoE裁剪输出终态复核v3\n\n"
            "v1仅因JSON整数键回读而失败；v2正确修复该问题，但错误地将精简修复注册"
            "传给v1实质复核。v3同时验证精简修复注册和原始完整注册，并将后者传给v1。\n\n"
            "8组×332条输出、统一评分、报告和候选资格复算一致。"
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
    inputs = v2.Inputs()
    config, source = load_registration(args.registration, args.sha256, inputs)
    with (ROOT / v1.runner.LOGDIR / "terminal_audit_v3.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        v1.require(not v1.evidence.process_running(v1.PID, v1.START), "Source output is active")
        result = v1.audit(inputs, source)
        publish(inputs, config, result, args.sha256)
        print("ROLE_CLIP_COMPLETE_OUTPUT_TERMINAL_AUDIT_V3_PASS", flush=True)


if __name__ == "__main__":
    main()
