"""Registered, frozen-W35 Development-only token/EOS/casing diagnosis."""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import os
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from scripts.evaluate_w35_label_blind_development import (
    append_row,
    checked,
    inference_batch,
    sha256,
    validate_config,
    write_json,
)
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge


def check_registration(path: Path, digest: str) -> dict:
    if sha256(path) != digest:
        raise ValueError("Token diagnosis config hash mismatch")
    config = json.loads(path.read_text())
    fixed = {
        "status": "DEVELOPMENT_TOKEN_EOS_CASE_DIAGNOSIS_REGISTERED",
        "test_allowed": False,
        "holdout_allowed": False,
        "w36_allowed": False,
        "parameter_updates": 0,
        "sample_count": 1018,
        "batch_size": 1,
        "seed": 20260830,
        "reference_passed_to_model": False,
        "casings": ["canonical", "initial_upper", "upper"],
        "scores": ["with_eos_mean", "content_mean", "content_sum", "first_token", "eos_only"],
        "replay_abs_tolerance": 0.0001,
        "input_concepts": "unavailable",
        "gpu_uuid": "GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25",
    }
    if any(config.get(k) != v for k, v in fixed.items()):
        raise ValueError("Token diagnosis fixed policy changed")
    for entry in config["implementation"] + config["tokenizer_artifacts"]:
        checked(entry)
    return config


def load_context(config: dict):
    """Reconstruct the same full Development cohort using the historical loader."""
    frozen = json.loads(checked(config["frozen_config"]).read_text())
    validate_config(frozen)
    snapshot = checked(frozen["runtime_snapshot"])
    install_registered_bridge(snapshot)
    from agrimoe.evaluation.formal_vlm import build_formal_prompt
    from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidates
    from scripts import evaluate_uft_r2s_w29_development_raw as raw
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35

    if Path(inspect.getfile(QwenVisionLanguageBridge)).resolve() != snapshot.resolve():
        raise RuntimeError("Wrong bridge imported")
    for entry in frozen["implementation"]:
        checked(entry)
    original = json.loads(checked(frozen["original_protocol"]).read_text())
    raw.validate_boundary(original)
    artifacts = {key: checked(entry) for key, entry in original["artifacts"].items()}
    for path, digest in original["implementation_sha256"].items():
        checked({"path": path, "sha256": digest})
    training = json.loads(artifacts["w35_training_result"].read_text())
    w35._validate_w35_training_result(
        training,
        original["artifacts"]["w35_checkpoint"],
        original["artifacts"]["w35_training_protocol"]["sha256"],
    )
    for entry in training["artifact_audit"]["implementation"].values():
        if Path(entry["path"]).name == "qwen_bridge.py":
            if sha256(snapshot) != entry["sha256"]:
                raise ValueError("Historical bridge differs")
        else:
            checked(entry)
    training_protocol = raw.w29.read_protocol(artifacts["parent_training_protocol"])
    raw.w29.validate_protocol_shape(training_protocol)
    training_audit = raw.verify_training_lineage(training_protocol)
    w24 = json.loads(Path(training_audit["parents"]["w24_protocol"]["path"]).read_text())
    spectral = common.verify_spectral_sources(
        Path(training_audit["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, loader = common.load_development_data(w24, spectral)
    contracts, sources = common.resolve_contracts(
        samples, metadata, Path(training_audit["training_inputs"]["resolved_records_index"]["path"])
    )
    dictionary = json.loads(
        Path(training_audit["parents"]["train_only_candidate_audit"]["path"]).read_text()
    )
    groups = candidates.eligible_candidate_groups(dictionary)
    frozen_rows = [
        json.loads(line) for line in checked(config["candidates"]).read_text().splitlines()
    ]
    if not len(samples) == len(metadata) == len(contracts) == 4867:
        raise ValueError("Full Development size differs")
    expected = []
    for sample, item, contract in zip(samples, metadata, contracts):
        key = candidates.group_key(item["dataset"], int(item["task_id"]), contract.answer_mode)
        if key not in groups:
            continue
        prompt = build_formal_prompt(
            contract.question,
            answer_mode=contract.answer_mode,
            options=contract.options,
            valid_letters=contract.valid_letters,
        )
        values = tuple(str(entry["answer"]) for entry in groups[key]["train_candidates"])
        expected.append((sample, prompt, key, values))
    if len(expected) != 1018 or len(frozen_rows) != 1018:
        raise ValueError("Must diagnose every registered candidate sample")
    if len({r["sample_id"] for r in frozen_rows}) != 1018:
        raise ValueError("Duplicate Development sample IDs")
    for (sample, prompt, key, values), row in zip(expected, frozen_rows):
        if (
            sample.stage2.sample_id != row["sample_id"]
            or key != row["candidate_group"]
            or list(values) != row["train_candidates"]
            or sample.answer != row["reference"]
            or hashlib.sha256(prompt.user.encode()).hexdigest() != row["prompt_sha256"]
        ):
            raise ValueError("Candidate cohort/order/prompt/dictionary drift")
    return (
        expected,
        frozen_rows,
        original,
        training_protocol,
        training_audit,
        {
            "loader": loader,
            "sources": sources,
            "candidate_groups": dict(Counter(key for _, _, key, _ in expected)),
            "sample_count": 1018,
            "runtime_sha256": sha256(snapshot),
            "checkpoint": original["artifacts"]["w35_checkpoint"],
        },
    )


def tokenizer_audit(config, expected):
    from transformers import AutoTokenizer

    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer
    from scripts.w35_candidate_token_diagnostics import CASINGS, case_variants

    tokenizer = AutoTokenizer.from_pretrained(
        str(ROOT / config["tokenizer_root"]), local_files_only=True
    )
    table = {}
    for _, _, key, values in expected:
        if key in table:
            continue
        table[key] = []
        for answer in values:
            variants = {}
            for casing, surface in case_variants(answer).items():
                ids = tokenizer.encode(surface, add_special_tokens=False)
                if not 0 < len(ids) <= 128 or tokenizer.eos_token_id in ids:
                    raise ValueError("Invalid/truncated candidate content")
                if normalize_vqa_answer(surface) != normalize_vqa_answer(answer):
                    raise ValueError("Casing changed the evaluation meaning")
                variants[casing] = {
                    "surface": surface,
                    "content_token_ids": ids,
                    "content_tokens": tokenizer.convert_ids_to_tokens(ids),
                    "content_token_count": len(ids),
                    "eos_token_weight": 1 / (len(ids) + 1),
                }
            table[key].append({"canonical": answer, "variants": variants})
    counts = {c: Counter() for c in CASINGS}
    lm_forwards = 0
    for _, _, key, values in expected:
        lm_forwards += len({surface for v in values for surface in case_variants(v).values()})
        for entry in table[key]:
            for casing, variant in entry["variants"].items():
                counts[casing][variant["content_token_count"]] += 1
    return {
        "status": "CPU_TOKENIZER_PREFLIGHT_PASS",
        "sample_count": 1018,
        "parameter_updates": 0,
        "model_forwards": 0,
        "test_forwards": 0,
        "eos_token_id": tokenizer.eos_token_id,
        "eos_token": tokenizer.eos_token,
        "groups": table,
        "sample_weighted_candidate_token_histograms": {
            c: dict(sorted(v.items())) for c, v in counts.items()
        },
        "planned_stage2_forwards": 1018,
        "planned_language_forwards": lm_forwards,
        "note": "EOS weight is loss averaging weight, not measured causal influence.",
    }


def summarize(config, diagnostics, frozen_rows, out):
    """Called only after destroying the model; gold is used for scoring, never routing."""
    from agrimoe.evaluation.formal_vlm import parse_prediction
    from scripts.evaluate_uft_r2s_w24_development_answer_modes import grouped_metrics
    from scripts.w35_candidate_token_diagnostics import CASINGS, SCORES, select_index

    baseline = json.loads(checked(config["baseline"]).read_text())
    rows = baseline["composite_predictions"]
    if len(rows) != 4867 or len(diagnostics) != 1018 or len(frozen_rows) != 1018:
        raise ValueError("Baseline size changed")
    by_id = {r["sample_id"]: r for r in rows}
    if len(by_id) != 4867 or len({r["sample_id"] for r in diagnostics}) != 1018:
        raise ValueError("Duplicate sample IDs")
    if any(d["sample_id"] != f["sample_id"] for d, f in zip(diagnostics, frozen_rows)):
        raise ValueError("Diagnostic/reference join order differs")
    reports = {}
    for casing in CASINGS:
        for score in SCORES:
            predictions = {}
            group_counts = defaultdict(Counter)
            first_token_ambiguous = 0
            for detail, frozen in zip(diagnostics, frozen_rows):
                sid = detail["sample_id"]
                entries = detail["variants"][casing]
                winner = select_index(entries, score)
                prediction = entries[winner]["canonical"]
                predictions[sid] = prediction
                mode = frozen["answer_mode"]
                ref = parse_prediction(frozen["reference"], answer_mode=mode)
                before = parse_prediction(frozen["prediction"], answer_mode=mode) == ref
                after = parse_prediction(prediction, answer_mode=mode) == ref
                stats = group_counts[frozen["candidate_group"]]
                stats.update(
                    {
                        "samples": 1,
                        "correct": int(after),
                        "baseline_correct": int(before),
                        "changed": int(prediction != frozen["prediction"]),
                        "wrong_to_correct": int(after and not before),
                        "correct_to_wrong": int(before and not after),
                    }
                )
                ids = [v["token_ids"][0] for v in entries]
                first_token_ambiguous += len(set(ids)) != len(ids)
            changed_rows = [
                {**row, "prediction": predictions.get(row["sample_id"], row["prediction"])}
                for row in rows
            ]
            reports[f"{casing}/{score}"] = {
                "metrics": grouped_metrics(changed_rows),
                "groups": {k: dict(v) for k, v in group_counts.items()},
                "first_token_collision_samples": first_token_ambiguous,
                "interpretation": (
                    "EOS-only negative control; not a proposed decoder"
                    if score == "eos_only"
                    else "First token is incomplete evidence for multi-token/colliding candidates"
                    if score == "first_token"
                    else "Development-informed diagnostic"
                ),
            }
            with (out / f"predictions_{casing}_{score}.jsonl").open("x") as stream:
                for row in changed_rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    attribution = defaultdict(list)
    for detail, frozen in zip(diagnostics, frozen_rows):
        entries = detail["variants"]["canonical"]
        original_i = select_index(entries, "with_eos_mean")
        content_i = select_index(entries, "content_mean")
        a, b = entries[original_i], entries[content_i]
        attribution[frozen["candidate_group"]].append(
            {
                "sample_id": detail["sample_id"],
                "original_winner": a["canonical"],
                "content_mean_winner": b["canonical"],
                "winner_flipped": original_i != content_i,
                "original_score_margin": a["with_eos_mean"] - b["with_eos_mean"],
                "weighted_content_margin": a["content_contribution"] - b["content_contribution"],
                "weighted_eos_margin": a["eos_contribution"] - b["eos_contribution"],
                "content_token_counts": [a["content_token_count"], b["content_token_count"]],
            }
        )
        if frozen["prediction"] != by_id[detail["sample_id"]]["prediction"]:
            raise ValueError("Frozen candidate/baseline prediction mismatch")
    result = {
        "status": "DEVELOPMENT_TOKEN_EOS_CASE_DIAGNOSIS_COMPLETED",
        "sample_count": 1018,
        "full_development_count": 4867,
        "parameter_updates": 0,
        "test_forwards": 0,
        "parameters_unchanged": True,
        "max_canonical_replay_error": max(r["canonical_replay_max_abs_error"] for r in diagnostics),
        "stage2_forwards": sum(r["stage2_forwards"] for r in diagnostics),
        "language_forwards": sum(r["language_forwards"] for r in diagnostics),
        "variants": reports,
        "eos_content_margin_attribution": dict(attribution),
        "baseline_primary": baseline["metrics"]["primary"],
        "limitation": (
            "Exploratory Development only; no best-of-case oracle, no Test, "
            "no replacement of frozen results."
        ),
    }
    write_json(out / "result.json", result)
    lines = [
        "# AgriMoE 候选内容 token / EOS / 大小写诊断",
        "",
        "冻结权重；完整 1,018 条候选样本。其余 Development 输出保持原样；不属于独立验证。",
        "EOS 仍保留在模型输入中，仅拆分其计分贡献；first-token 和 EOS-only 仅作诊断。",
        "",
        "| 写法 / 分数 | 全 Development macro dataset-task | 候选正确数 | 错→对 | 对→错 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, report in reports.items():
        total = Counter()
        for group in report["groups"].values():
            total.update(group)
        primary = report["metrics"]["primary"]
        # Preserve the native primary schema rather than inventing metric aliases.
        macro = primary["macro_dataset_task"]
        lines.append(
            f"| {name} | {macro:.6f} | {total['correct']}/1018 | "
            f"{total['wrong_to_correct']} | {total['correct_to_wrong']} |"
        )
    lines += [
        "",
        "各任务组、每 token 分数、EOS/内容边际贡献详见 result.json 和 token_scores.jsonl。",
        "此结果不自动触发微调或更新正式对比表，需结合各任务退化与历史训练格式作人工判断。",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    config = check_registration(args.config, args.sha256)
    out = ROOT / config["preflight_output" if args.preflight_only else "output"]
    out.mkdir(parents=True, exist_ok=False)

    def status(phase, **values):
        state = {
            "phase": phase,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "config_sha256": args.sha256,
            "parameter_updates": 0,
            "test_forwards": 0,
            **values,
        }
        write_json(out / "state.json", state)
        print(json.dumps(state), flush=True)

    try:
        status("CPU_LINEAGE_AND_DEVELOPMENT_PREFLIGHT")
        expected, frozen_rows, original, protocol, audit, input_audit = load_context(config)
        token_audit = tokenizer_audit(config, expected)
        write_json(out / "input_audit.json", input_audit)
        write_json(out / "tokenizer_audit.json", token_audit)
        write_json(
            out / "identity.json", {"config_sha256": args.sha256, **input_audit["checkpoint"]}
        )
        if args.preflight_only:
            status("CPU_PREFLIGHT_PASS", sample_count=len(expected), model_forwards=0)
            return
        if os.environ.get("CUDA_VISIBLE_DEVICES") != config["gpu_uuid"]:
            raise PermissionError("Only the registered physical GPU1 is authorized")
        import numpy as np
        import torch

        from agrimoe.data import ConceptVocabulary, Stage2Collator
        from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
        from scripts.w35_candidate_token_diagnostics import score_variants, validate_replay

        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        device = torch.device("cuda:0")
        status("LOADING_FROZEN_W35")
        model, model_audit = w35.build_frozen_w35(
            protocol,
            audit,
            original["artifacts"]["w35_checkpoint"],
            original["artifacts"]["w35_training_protocol"]["sha256"],
            device,
        )
        model.requires_grad_(False).eval()
        versions = {name: p._version for name, p in model.named_parameters()}
        write_json(out / "model_audit.json", model_audit)
        for group in token_audit["groups"].values():
            for entry in group:
                for variant in entry["variants"].values():
                    if (
                        model.tokenizer.encode(variant["surface"], add_special_tokens=False)
                        != variant["content_token_ids"]
                    ):
                        raise ValueError("Loaded model tokenizer differs from CPU audit")
        if model.tokenizer.eos_token_id != token_audit["eos_token_id"]:
            raise ValueError("Loaded EOS differs from CPU audit")
        collator = Stage2Collator(
            ConceptVocabulary.load(Path(audit["training_inputs"]["concept_vocabulary"]["path"]))
        )
        details = []
        status("SCORING_ALL_CANDIDATES", completed=0, total=1018)
        for (sample, prompt, key, values), frozen in zip(expected, frozen_rows):
            batch = inference_batch(sample, prompt, collator).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                detail = score_variants(model, batch, values)
            detail.update(sample_id=sample.stage2.sample_id, candidate_group=key)
            try:
                detail["canonical_replay_max_abs_error"] = validate_replay(
                    detail["variants"]["canonical"],
                    frozen["candidate_scores"],
                    config["replay_abs_tolerance"],
                )
            except ValueError:
                write_json(
                    out / "replay_failure.json",
                    {**detail, "frozen_scores": frozen["candidate_scores"]},
                )
                raise
            append_row(out / "token_scores.jsonl", detail)
            details.append(detail)
            if len(details) % 25 == 0 or len(details) == 1018:
                status(
                    "SCORING_ALL_CANDIDATES",
                    completed=len(details),
                    total=1018,
                    language_forwards=sum(r["language_forwards"] for r in details),
                )
        if versions != {name: p._version for name, p in model.named_parameters()}:
            raise RuntimeError("Frozen parameters changed")
        del model, batch
        gc.collect()
        torch.cuda.empty_cache()
        status("OFFLINE_SCORING_AFTER_MODEL_RELEASE")
        summarize(config, details, frozen_rows, out)
        for entry in (config["baseline"], config["candidates"], config["frozen_config"]):
            checked(entry)
        write_json(
            out / "completion.json",
            {
                "status": "DEVELOPMENT_TOKEN_EOS_CASE_DIAGNOSIS_COMPLETED",
                "config_sha256": args.sha256,
                "result_sha256": sha256(out / "result.json"),
                "token_scores_sha256": sha256(out / "token_scores.jsonl"),
                "sample_count": 1018,
                "parameter_updates": 0,
                "test_forwards": 0,
            },
        )
        status("COMPLETED", completed=1018)
    except Exception as error:
        status("FAILED_NO_AUTOMATIC_RESTART", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
