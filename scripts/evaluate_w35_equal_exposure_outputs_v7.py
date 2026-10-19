"""Explicit v6 prefix continuation: 3440 inherited rows, 212 new monitor requests."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import evaluate_w35_equal_exposure_outputs as v1
from scripts import evaluate_w35_equal_exposure_outputs_v2 as v2
from scripts.w35_recovery_terminal import require_process_exited

ROOT = v1.ROOT
OUT = ROOT / "outputs/w35_equal_exposure_monitor_outputs_20260910_v7"
LOG = ROOT / "logs/w35_equal_exposure_monitor_outputs_20260910_v7"
PREFIX = {
    "path": str(ROOT / "configs/formal_comparisons/stage3/w35_equal_exposure_prefixes_v7.json"),
    "sha256": "1764b9aed3d71162b7507278d37a1cdaf48dcf5802486dd70b85b637a65ad651",
}
MAPPING = {
    "output": {"from": v2.OLD_OUTPUT, "to": str(OUT.relative_to(ROOT))},
    "logdir": {"from": v2.OLD_LOGDIR, "to": str(LOG.relative_to(ROOT))},
    "gpu_lock": {
        "from": v2.OLD_LOGDIR + "/run.lock",
        "to": str((LOG / "run.lock").relative_to(ROOT)),
    },
}


def configure():
    v2.PATH_MAPPING = MAPPING
    v2.IMPLEMENTATION = (Path(__file__).resolve(), ROOT / "tests/test_w35_prefix_resume.py")


def validate_prefix(rows, plans, count):
    if len(rows) != count or not 0 < count <= len(plans):
        raise ValueError("Exact registered prefix length required")
    for row, plan in zip(rows, plans):
        identity = {k: v for k, v in plan.items() if k not in {"question", "candidates"}}
        keys = {"prediction", "candidates", "candidate_scores", "decoder_variant"}
        if set(row) != set(identity) | keys or any(row[k] != v for k, v in identity.items()):
            raise ValueError("Public prefix identity/schema/order changed")
        v1.source.validate_prediction({k: row[k] for k in keys}, plan)


def load_prefixes(reg, prepared):
    manifest = v1.source.read_bound(PREFIX)
    require_process_exited(manifest["old_pid"], manifest["old_start_ticks"])
    for key in ("source_config", "source_cpu", "source_failure", "source_model"):
        v1.checked(manifest[key])
    if manifest["source_config"]["sha256"] != (
        "8dad06e658e7abb724d00cbeedfaed45c8d12bf1fbefb81223ad1bc5cf12c011"
    ):
        raise ValueError("Wrong v6 source registration")
    if v1.source.read_bound(manifest["source_cpu"]) != prepared["cpu"]:
        raise ValueError("Original full CPU audit differs")
    failure = v1.source.read_bound(manifest["source_failure"])
    if failure["phase"] != "FAILED_NO_AUTOMATIC_RESTART" or not failure["error"].startswith(
        "GPU2 no longer safely available"
    ):
        raise ValueError("Only the bound resource failure can be continued")
    model = v1.source.read_bound(manifest["source_model"])
    if model["parent"] != prepared["parent"] or not model["step0_exact"]:
        raise ValueError("Original parent identity differs")
    if set(manifest["prefixes"]) != {c["name"] for c in reg.cases}:
        raise ValueError("All eleven cases required")
    result = {}
    for name, entry in manifest["prefixes"].items():
        path = v1.checked(entry)
        lines = path.read_text().splitlines(keepends=True)
        if any(not line.endswith("\n") for line in lines):
            raise ValueError("Incomplete source line; never truncate")
        rows = [json.loads(line) for line in lines]
        expected = 120 if name == "accumulation_32_exposure_0320" else 332
        if entry["count"] != expected:
            raise ValueError("Fixed v6 prefix accounting changed")
        validate_prefix(rows, prepared["plans"], expected)
        result[name] = rows
    if sum(map(len, result.values())) != 3440:
        raise ValueError("Expected exactly 3440 inherited rows")
    return manifest, result


def predictor(prefixes):
    from scripts import evaluate_w35_lora_rollback as legacy

    def predict(model, name, prepared, run, device, torch, visual, status, *, replay=None):
        rows = list(prefixes[name])
        inherited = len(rows)
        before = legacy.frozen_guard(model)
        for index, row in enumerate(rows):
            if replay is not None:
                prediction = {
                    k: row[k]
                    for k in ("prediction", "candidates", "candidate_scores", "decoder_variant")
                }
                v1.source.assert_baseline_prediction(
                    prediction, replay[index], prepared["plans"][index]
                )
            v1.append_row(run / f"{name}_raw.jsonl", row)
        calls = Counter(generation_calls=0, candidate_score_calls=0)
        for index in range(inherited, 332):
            status("PREFIX_RESUME", case=name, completed=index, target=332)
            plan = prepared["plans"][index]
            batch = legacy.blind_monitor_batch(
                prepared["records"][index]["sample"], prepared["collator"]
            )
            with torch.no_grad():
                prediction, counts = visual.predict_aligned_native(
                    model,
                    batch.to(device),
                    plan,
                    score_context=lambda: torch.autocast("cuda", dtype=torch.bfloat16),
                )
            v1.source.validate_prediction(prediction, plan)
            expected = {
                "generation_calls": int(not prediction["candidates"]),
                "candidate_score_calls": int(bool(prediction["candidates"])),
            }
            if counts != expected:
                raise ValueError("Aligned-only call accounting changed")
            row = {
                **{k: v for k, v in plan.items() if k not in {"question", "candidates"}},
                **prediction,
            }
            validate_prefix([row], [plan], 1)
            v1.append_row(run / f"{name}_raw.jsonl", row)
            rows.append(row)
            calls.update(counts)
        legacy.assert_frozen_guard(model, before)
        validate_prefix(rows, prepared["plans"], 332)
        if sum(calls.values()) != 332 - inherited:
            raise ValueError("New prediction request count differs")
        status("PREFIX_RESUME", case=name, completed=332, target=332)
        return rows, {
            "sample_count": 332,
            "inherited_predictions": inherited,
            "new_prediction_requests": 332 - inherited,
            "high_level_calls": dict(calls),
            "parameters_unchanged": True,
            "buffers_unchanged": True,
            "baseline_replayed_exactly": replay is not None,
        }

    return predict


def report(reg):
    from scripts import report_w35_equal_exposure_outputs as reporting
    from scripts.w35_equal_exposure_report import analyze_cases

    completion = json.loads((OUT / "completion.json").read_text())
    for name, sha in completion["artifacts_sha256"].items():
        path = (OUT / name).resolve()
        if OUT not in path.parents:
            raise ValueError("Artifact escaped output directory")
        v1.checked({"path": str(path), "sha256": sha})
    result = json.loads((OUT / "result.json").read_text())
    if sum(a["new_prediction_requests"] for a in result["case_audits"].values()) != 212:
        raise ValueError("Terminal new-work budget differs")
    analysis = analyze_cases(result["metrics"], reg.cases, reg.training)
    body = reporting.render_report(
        result["metrics"],
        reg.cases,
        reg.training,
        analysis,
        reg.digest,
        v1.sha256(OUT / "result.json"),
    )
    old = "每case239次generation API+93次candidate-score API；底层自回归forward未计量。"
    if body.count(old) != 1:
        raise ValueError("Original report accounting text changed")
    counts = Counter()
    for audit in result["case_audits"].values():
        counts.update(audit["high_level_calls"])
    body = body.replace(
        old,
        f"本轮复用3440条历史输出，仅新增212条预测请求；API调用：{dict(counts)}。"
        "底层自回归forward未计量。",
    )
    v1.write_json(OUT / "analysis.json", analysis)
    with (OUT / "report.md").open("x") as stream:
        stream.write(body)
    v1.write_json(
        LOG / "report_completion.json",
        {
            "status": "COMPLETED",
            "report_sha256": v1.sha256(OUT / "report.md"),
            "prefix_manifest": PREFIX,
            "new_prediction_requests": 212,
            "automatic_promotion": False,
            **v1.ZERO_WORK,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args()
    configure()
    reg = v2.load_registration(args.config, args.sha256, args.mode)
    v1.install_registered_bridge(v1.checked(reg.bound["frozen"]["runtime_snapshot"]))
    import torch

    from scripts import train_uft_r2s_w29_unified_batch1 as w29

    prepared, preflight = v2.prepare(reg, torch, w29)
    manifest, prefixes = load_prefixes(reg, prepared)
    with v2.stage_lock(reg, create=args.mode == "cpu"):
        if args.mode == "cpu":
            v2.write_cpu(reg, prepared, preflight)
            v1.write_json(
                LOG / "prefix_audit.json",
                {
                    "prefix_manifest": PREFIX,
                    "inherited_predictions": 3440,
                    "new_prediction_requests": 212,
                    "model_forwards": 0,
                },
            )
        else:
            import numpy as np

            from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
            from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
            from scripts import evaluate_w35_lora_rollback as legacy
            from scripts import w35_visual_dependence as visual

            original = legacy.predict_case
            legacy.predict_case = predictor(prefixes)
            try:
                v2.run_gpu(reg, prepared, preflight, torch, np, w29, w35, visual, common)
            finally:
                legacy.predict_case = original
            load_prefixes(reg, prepared)
            report(reg)
    print(f"{args.mode} completed; automatic training/promotion disabled", flush=True)


if __name__ == "__main__":
    main()
