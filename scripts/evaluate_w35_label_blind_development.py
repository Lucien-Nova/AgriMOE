"""Frozen W35 full Development regression with no reference/concept labels at inference."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.w35_frozen_runtime import ROOT, W35_SHA256, install_registered_bridge


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(entry: dict[str, Any]) -> Path:
    path = Path(entry["path"])
    if not path.is_absolute():
        path = ROOT / path
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"Frozen W35 input drift: {path}")
    return path


def validate_config(config: dict[str, Any]) -> None:
    if config.get("status") != "W35_FROZEN_LABEL_BLIND_DEVELOPMENT_REGISTERED":
        raise PermissionError("Requires the independent W35 input-boundary protocol")
    forbidden = ("test_allowed", "holdout_allowed", "w36_allowed")
    if any(config.get(key) is not False for key in forbidden):
        raise PermissionError("W35 regression refuses Test, Holdout, and W36 selection")
    fixed = {
        "parameter_updates": 0, "sample_count": 4867, "candidate_sample_count": 1018,
        "replay_sample_count": 26, "batch_size": 1, "seed": 20260830,
        "input_concepts": "unavailable", "reference_passed_to_model": False,
        "decoder": "generation_plus_train_only_candidate_likelihood_no_prior",
    }
    for key, value in fixed.items():
        if config.get(key) != value:
            raise ValueError(f"W35 regression fixed contract differs: {key}")


def inference_batch(sample, prompt, collator, *, clear_concepts: bool = True):
    from agrimoe.data import AgriculturalSemantics, VisionLanguageBatch

    stage2 = sample.stage2
    if clear_concepts:
        semantics = AgriculturalSemantics(
            task_id=stage2.semantics.task_id,
            task_description=stage2.semantics.task_description,
        )
        stage2 = replace(stage2, semantics=semantics)
    # The supervised sample class requires an answer; inference must not create a fake label.
    return VisionLanguageBatch(
        stage2=collator([stage2]), questions=(prompt.user,), answers=("",),
        answer_modes=(prompt.answer_mode,), options=(prompt.options,),
        valid_letters=(prompt.valid_letters,),
    )


def replay_positions(rows: list[dict[str, Any]]) -> list[int]:
    selected = {}
    for index, row in enumerate(rows):
        key = (row["dataset"], row["task_category"], row["answer_mode"])
        previous = selected.get(key)
        if previous is None or row["sample_id"] < rows[previous]["sample_id"]:
            selected[key] = index
    return [selected[key] for key in sorted(selected)]


def load_progress(path: Path, expected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if len(rows) > len(expected):
        raise ValueError("Progress contains too many samples")
    for row, reference in zip(rows, expected):
        if any(row.get(key) != value for key, value in reference.items()):
            raise ValueError("Progress identity, reference or prompt contract mismatch")
        if not isinstance(row.get("prediction"), str):
            raise ValueError("Progress row lacks a generated prediction")
    return rows


def append_row(path: Path, row: dict[str, Any]) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if sha256(args.config) != args.sha256:
        raise ValueError("W35 input-boundary configuration hash mismatch")
    config = json.loads(args.config.read_text())
    validate_config(config)
    snapshot = checked(config["runtime_snapshot"])
    install_registered_bridge(snapshot)

    # Bridge-dependent imports must occur after the isolated historical source is installed.
    import random

    import numpy as np
    import torch

    from agrimoe.data import ConceptVocabulary, Stage2Collator
    from agrimoe.evaluation.formal_vlm import build_formal_prompt
    from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidates
    from scripts import evaluate_uft_r2s_w29_development_raw as raw
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35

    if Path(inspect.getfile(QwenVisionLanguageBridge)).resolve() != snapshot.resolve():
        raise RuntimeError("Model imports did not use the registered isolated bridge")
    if sha256(snapshot) != W35_SHA256:
        raise RuntimeError("Isolated source changed after import")
    for entry in config["implementation"]:
        checked(entry)
    original_protocol = json.loads(checked(config["original_protocol"]).read_text())
    raw.validate_boundary(original_protocol)
    artifacts = {
        key: checked(entry) for key, entry in original_protocol["artifacts"].items()
    }
    for path, digest in original_protocol["implementation_sha256"].items():
        checked({"path": path, "sha256": digest})
    historical = json.loads(checked(config["historical_result"]).read_text())
    training = json.loads(artifacts["w35_training_result"].read_text())
    w35._validate_w35_training_result(
        training, original_protocol["artifacts"]["w35_checkpoint"],
        original_protocol["artifacts"]["w35_training_protocol"]["sha256"],
    )
    for entry in training["artifact_audit"]["implementation"].values():
        if Path(entry["path"]).name == "qwen_bridge.py":
            if sha256(snapshot) != entry["sha256"]:
                raise ValueError("Historical bridge registration differs")
        else:
            checked(entry)
    training_protocol = raw.w29.read_protocol(artifacts["parent_training_protocol"])
    raw.w29.validate_protocol_shape(training_protocol)
    training_audit = raw.verify_training_lineage(training_protocol)
    w24_protocol = json.loads(Path(training_audit["parents"]["w24_protocol"]["path"]).read_text())
    spectral_audit = common.verify_spectral_sources(
        Path(training_audit["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, loader_audit = common.load_development_data(w24_protocol, spectral_audit)
    contracts, source_audit = common.resolve_contracts(
        samples, metadata,
        Path(training_audit["training_inputs"]["resolved_records_index"]["path"]),
    )
    candidate_audit = json.loads(
        Path(training_audit["parents"]["train_only_candidate_audit"]["path"]).read_text()
    )
    groups = candidates.eligible_candidate_groups(candidate_audit)
    prompts = [
        build_formal_prompt(c.question, answer_mode=c.answer_mode,
                            options=c.options, valid_letters=c.valid_letters)
        for c in contracts
    ]
    expected = []
    candidate_positions = []
    cohorts = (samples, metadata, contracts, prompts, historical["generation_predictions"])
    if any(len(cohort) != 4867 for cohort in cohorts):
        raise ValueError("Complete Development cohort count changed")
    for index, (sample, item, contract, prompt, old) in enumerate(zip(
        samples, metadata, contracts, prompts, historical["generation_predictions"]
    )):
        row = {
            "sample_id": sample.stage2.sample_id, "dataset": item["dataset"],
            "task_category": contract.task_category, "task_id": int(item["task_id"]),
            "answer_mode": contract.answer_mode, "reference": sample.answer,
            "options": list(contract.options), "valid_letters": list(contract.valid_letters),
            "prompt_sha256": hashlib.sha256(prompt.user.encode()).hexdigest(),
            "max_new_tokens": prompt.max_new_tokens,
        }
        if any(old.get(key) != value for key, value in row.items()):
            raise ValueError("Development identity/reference/prompt differs from frozen W35")
        expected.append(row)
        key = candidates.group_key(item["dataset"], int(item["task_id"]), contract.answer_mode)
        if key in groups:
            candidate_positions.append((index, key))
    replay = replay_positions(expected)
    if len(replay) != 26 or len(candidate_positions) != 1018:
        raise ValueError("Replay or Train-only candidate cohort count changed")
    audit = {
        "status": "W35_LABEL_BLIND_INPUT_PREFLIGHT_PASS", "sample_count": len(samples),
        "dataset_counts": dict(Counter(row["dataset"] for row in expected)),
        "candidate_sample_count": len(candidate_positions), "replay_sample_count": len(replay),
        "runtime_snapshot_sha256": sha256(snapshot), "parameter_updates": 0,
        "test_forwards": 0, "loader": loader_audit, "sources": source_audit,
    }
    brief_audit = {k: v for k, v in audit.items() if k not in {"loader", "sources"}}
    print(json.dumps(brief_audit), flush=True)
    if args.audit_only:
        return
    output = ROOT / config["output"]
    identity = {"config_sha256": args.sha256, "runtime_sha256": sha256(snapshot),
                "checkpoint": original_protocol["artifacts"]["w35_checkpoint"]}
    if args.resume:
        if json.loads((output / "identity.json").read_text()) != identity:
            raise ValueError("Resume identity mismatch")
        if (output / "completion.json").exists():
            raise FileExistsError("Completed regression cannot be resumed")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "identity.json", identity)
        write_json(output / "input_audit.json", audit)

    def status(phase: str, **values: Any) -> None:
        report = {"phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(),
                  "parameter_updates": 0, "test_forwards": 0, **values}
        write_json(output / "state.json", report)
        print(json.dumps(report), flush=True)

    try:
        status("LOADING_FROZEN_W35")
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        device = torch.device("cuda:0")
        vocabulary = ConceptVocabulary.load(
            Path(training_audit["training_inputs"]["concept_vocabulary"]["path"])
        )
        model, model_audit = w35.build_frozen_w35(
            training_protocol, training_audit, original_protocol["artifacts"]["w35_checkpoint"],
            original_protocol["artifacts"]["w35_training_protocol"]["sha256"], device,
        )
        model.requires_grad_(False).eval()
        versions = {name: p._version for name, p in model.named_parameters()}
        write_json(output / "model_audit.json", model_audit)
        collator = Stage2Collator(vocabulary)
        status("HISTORICAL_REPLAY", sample_count=len(replay))
        replay_rows = []
        for index in replay:
            batch = inference_batch(
                samples[index], prompts[index], collator, clear_concepts=False
            ).to(device)
            prediction = model.generate(batch, max_new_tokens=prompts[index].max_new_tokens)[0]
            replay_rows.append({
                "sample_id": expected[index]["sample_id"],
                "match": prediction == historical["generation_predictions"][index]["prediction"],
                "prediction": prediction,
            })
        replay_check = {"status": "PASS" if all(r["match"] for r in replay_rows) else "FAIL",
                        "sample_count": len(replay_rows), "rows": replay_rows,
                        "scope": "Historical-condition engineering replay, not deployment score"}
        write_json(output / "replay.json", replay_check)
        if replay_check["status"] != "PASS":
            raise RuntimeError("Historical W35 replay mismatch; no full regression was started")

        generation_path = output / "generation.jsonl"
        generated = load_progress(generation_path, expected)
        status("LABEL_BLIND_GENERATION", completed=len(generated), total=len(samples))
        for index in range(len(generated), len(samples)):
            batch = inference_batch(samples[index], prompts[index], collator).to(device)
            if any(batch.answers) or batch.stage2.concept_mask.any():
                raise RuntimeError("Reference/concept label crossed the generation boundary")
            prediction = model.generate(batch, max_new_tokens=prompts[index].max_new_tokens)[0]
            row = {**expected[index], "prediction": prediction}
            append_row(generation_path, row)
            generated.append(row)
            if len(generated) % 25 == 0 or len(generated) == len(samples):
                status("LABEL_BLIND_GENERATION", completed=len(generated), total=len(samples))
        candidate_path = output / "candidates.jsonl"
        candidate_expected = [expected[i] for i, _ in candidate_positions]
        scored_candidates = load_progress(candidate_path, candidate_expected)
        status("TRAIN_ONLY_CANDIDATES", completed=len(scored_candidates), total=1018)
        for index, key in candidate_positions[len(scored_candidates):]:
            values = tuple(str(entry["answer"]) for entry in groups[key]["train_candidates"])
            batch = inference_batch(samples[index], prompts[index], collator).to(device)
            if any(batch.answers) or batch.stage2.concept_mask.any():
                raise RuntimeError("Reference/concept label crossed the candidate boundary")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = model.score_candidate_answers(batch, (values,))[0]
            if len(scores) != len(values) or not all(np.isfinite(scores)):
                raise RuntimeError("Candidate likelihood scores are invalid")
            prediction = candidates.choice_v6.select_candidate(values, scores)
            row = {**expected[index], "prediction": prediction, "candidate_group": key,
                   "train_candidates": list(values), "candidate_scores": [float(s) for s in scores]}
            append_row(candidate_path, row)
            scored_candidates.append(row)
            if len(scored_candidates) % 25 == 0 or len(scored_candidates) == 1018:
                status("TRAIN_ONLY_CANDIDATES", completed=len(scored_candidates), total=1018)
        if versions != {name: p._version for name, p in model.named_parameters()}:
            raise RuntimeError("Frozen model parameters changed during evaluation")
        if any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("Frozen model unexpectedly has trainable parameters")
        rows = candidates.compose_rows(generated, (scored_candidates,))
        status("SCORING", sample_count=len(rows))
        del model
        torch.cuda.empty_cache()
        metrics = common.grouped_metrics(rows)
        rgb_rows = [row for row in rows if row["dataset"] in {
            "AgroInstruct", "CDDM", "EarthVQA", "PlantExpertVQA"
        }]
        if len(rgb_rows) != 4683:
            raise ValueError("RGB-common comparison count changed")
        gate_checks = raw.raw_gate_checks(
            original_protocol,
            {raw.RAW_LABEL: metrics, raw.W28_LABEL: historical["metrics"][raw.W28_LABEL]},
            scored_candidates, parameters_unchanged=True,
        )
        write_json(output / "result.json", {
            "status": "W35_FROZEN_LABEL_BLIND_DEVELOPMENT_COMPLETED", "identity": identity,
            "sample_count": len(rows), "candidate_sample_count": len(scored_candidates),
            "metrics": metrics, "composite_predictions": rows,
            "rgb_common_metrics": common.grouped_metrics(rgb_rows),
            "original_gate_diagnostics": gate_checks,
            "original_gate_diagnostics_passed": all(gate_checks.values()),
            "formal_test_authorized": False,
            "historical_conditioned_primary": historical["metrics"][raw.RAW_LABEL]["primary"],
            "scope": "Frozen W35 input-boundary correction; not Test or parameter tuning",
            "policy_audit": {"parameter_updates": 0, "test_forwards": 0,
                             "reference_passed_to_model": False, "input_concepts": "unavailable",
                             "w36_used": False, "parameters_unchanged": True},
        })
        write_json(output / "completion.json", {
            "status": "W35_FROZEN_LABEL_BLIND_DEVELOPMENT_COMPLETED",
            "sample_count": len(rows), "parameter_updates": 0, "test_forwards": 0,
            "result_sha256": sha256(output / "result.json"),
        })
        status("COMPLETED", sample_count=len(rows))
    except Exception as error:
        status("FAILED", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
