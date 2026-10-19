#!/usr/bin/env python3
"""Development-only interruption/resume preflight for the frozen W28 decoder."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator, VisionLanguageSample
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.evaluation import expert_load_statistics, group_expert_mutual_information
from agrimoe.evaluation.formal_vlm import build_formal_prompt, score_prediction_rows
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v5 as answer_v5
from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidate_v7
from scripts import evaluate_uft_r2s_w25_development_train_candidates_v7 as w25_v7
from scripts import evaluate_uft_r2s_w28_formal as formal_w28
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts import train_uft_r2s_w25_expert_summary_adapter as w25

EXPECTED_STATUS = "W28_FORMAL_DEVELOPMENT_PREFLIGHT_PREREGISTERED"
RESULT_STATUS = "W28_FORMAL_DEVELOPMENT_PREFLIGHT_COMPLETED"
INTERRUPTED_STATUS = "W28_FORMAL_DEVELOPMENT_PREFLIGHT_INTERRUPTED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-batches", type=int)
    return parser.parse_args()


def verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"W28 preflight {label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def load_protocol(
    args: argparse.Namespace,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, str],
]:
    protocol_path = args.protocol.resolve()
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("W28 formal preflight protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W28 formal preflight")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
        or int(boundary.get("parameter_updates", -1)) != 0
        or int(boundary.get("formal_consumption_markers", -1)) != 0
    ):
        raise PermissionError("W28 preflight crossed its Development boundary")
    output = v1.resolve_workspace_path(protocol["execution"]["output"])
    progress = v1.resolve_workspace_path(protocol["execution"]["progress"])
    if args.output.resolve() != output.resolve():
        raise ValueError("W28 preflight output differs from its registered path")
    if progress.resolve() != output.parent / f"{output.stem}.progress.pt":
        raise ValueError("W28 preflight progress path is not fixed")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite W28 preflight: {output}")
    if args.max_batches is not None and args.max_batches <= 0:
        raise ValueError("W28 max-batches must be positive")
    if args.resume:
        if not progress.is_file():
            raise FileNotFoundError("W28 --resume requires registered progress")
    elif progress.exists():
        raise FileExistsError("W28 existing progress requires --resume")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha},
        "artifacts": {},
        "implementation": {},
        "training_inputs": {},
        "output": str(output),
        "progress": str(progress),
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = verify(specification, name)
    for relative, expected in protocol["implementation_sha256"].items():
        audit["implementation"][relative] = verify(
            {"path": str(v1.CODE_ROOT / relative), "sha256": expected}, relative
        )

    parent_protocol = json.loads(
        Path(audit["artifacts"]["parent_training_protocol"]["path"]).read_text()
    )
    if parent_protocol.get("status") != answer_v5.EXPECTED_TRAINING_STATUS:
        raise ValueError("W28 preflight has the wrong W24 training lineage")
    v1.validate_non_test_boundary(parent_protocol)
    for name, specification in parent_protocol["training_inputs"].items():
        audit["training_inputs"][name] = verify(
            specification, f"training_input.{name}"
        )
    parent_result = json.loads(
        Path(audit["artifacts"]["parent_training_result"]["path"]).read_text()
    )
    answer_v5.validate_training_result(
        parent_result, audit["artifacts"]["parent_checkpoint"]
    )
    w25_protocol = json.loads(
        Path(audit["artifacts"]["w25_training_protocol"]["path"]).read_text()
    )
    w25_result = json.loads(
        Path(audit["artifacts"]["w25_training_result"]["path"]).read_text()
    )
    if (
        w25_protocol.get("status") != w25.EXPECTED_STATUS
        or w25_result.get("status") != w25.RESULT_STATUS["development"]
        or not w25_result.get("checks")
        or not all(w25_result["checks"].values())
        or w25_result.get("checkpoint", {}).get("sha256")
        != audit["artifacts"]["w25_checkpoint"]["sha256"]
    ):
        raise ValueError("W28 preflight has the wrong frozen W25 lineage")
    candidate_result = json.loads(
        Path(audit["artifacts"]["candidate_audit"]["path"]).read_text()
    )
    groups = candidate_v7.eligible_candidate_groups(candidate_result)
    w28_result = json.loads(
        Path(audit["artifacts"]["w28_development_result"]["path"]).read_text()
    )
    selector = formal_w28.validate_development_gate(w28_result, groups)
    return protocol, audit, parent_protocol, w25_protocol, selector


def select_registered_positions(
    sample_ids: Sequence[str], selection: Sequence[dict[str, Any]]
) -> list[int]:
    positions = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    if len(positions) != len(sample_ids):
        raise ValueError("W28 Development input contains duplicate sample IDs")
    registered = [str(row["sample_id"]) for row in selection]
    if len(set(registered)) != len(registered):
        raise ValueError("W28 preflight selection contains duplicate sample IDs")
    missing = [sample_id for sample_id in registered if sample_id not in positions]
    if missing:
        raise ValueError(f"W28 registered Development sample is missing: {missing[0]}")
    return [positions[sample_id] for sample_id in registered]


def formal_source(
    sample: VisionLanguageSample,
    item: dict[str, Any],
    contract: common.AnswerContract,
    registered: dict[str, Any],
) -> SimpleNamespace:
    if (
        str(item["dataset"]) != registered["dataset"]
        or int(item["task_id"]) != int(registered["task_id"])
        or contract.answer_mode != registered["answer_mode"]
    ):
        raise ValueError(f"W28 registered contract changed: {sample.stage2.sample_id}")
    expected_group = registered.get("candidate_group")
    observed_group = candidate_v7.group_key(
        str(item["dataset"]), int(item["task_id"]), contract.answer_mode
    )
    if expected_group is not None and observed_group != expected_group:
        raise ValueError("W28 registered candidate group changed")
    return SimpleNamespace(
        sample_id=sample.stage2.sample_id,
        question_id=sample.stage2.sample_id,
        dataset=str(item["dataset"]),
        split="development",
        task_category=str(registered["formal_task_category"]),
        question=contract.question,
        answer=sample.answer,
        answer_mode=contract.answer_mode,
        options=contract.options,
        valid_letters=contract.valid_letters,
        image_labels=(),
        image_paths=(),
    )


def progress_identity(
    *,
    protocol_sha256: str,
    parent_checkpoint_sha256: str,
    w25_checkpoint_sha256: str,
    w28_result_sha256: str,
    rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    sequence = [
        "\t".join(
            (
                str(row["sample_id"]),
                str(row["decoder"]),
                str(row.get("candidate_group") or ""),
                str(row.get("prior_weight_label") or ""),
            )
        )
        for row in rows
    ]
    return {
        "format_version": 1,
        "protocol_sha256": protocol_sha256,
        "partition": "development",
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "w25_checkpoint_sha256": w25_checkpoint_sha256,
        "w28_result_sha256": w28_result_sha256,
        "sample_count": len(rows),
        "sequence_sha256": hashlib.sha256("\n".join(sequence).encode()).hexdigest(),
        "batch_size": 1,
    }


def validate_progress(state: dict[str, Any], identity: dict[str, Any]) -> None:
    if state.get("format_version") != 1 or state.get("identity") != identity:
        raise ValueError("W28 preflight progress identity mismatch")
    index = int(state.get("next_index", -1))
    if not 0 <= index <= int(identity["sample_count"]):
        raise ValueError("W28 preflight progress index is invalid")
    if len(state.get("rows", {})) != index:
        raise ValueError("W28 preflight progress rows are misaligned")


def parameter_versions(model: torch.nn.Module) -> dict[str, int]:
    return {name: int(value._version) for name, value in model.named_parameters()}


def main() -> None:
    args = parse_args()
    protocol, audit, parent_protocol, w25_protocol, selector = load_protocol(args)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W28 formal preflight requires CUDA")
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    spectral_audit = common.verify_spectral_sources(
        Path(audit["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, loader_audit = common.load_development_data(
        parent_protocol, spectral_audit
    )
    contracts, source_audit = common.resolve_contracts(
        samples, metadata, Path(audit["artifacts"]["resolved_index"]["path"])
    )
    positions = select_registered_positions(
        [sample.stage2.sample_id for sample in samples], protocol["selection"]
    )
    selected_samples = [samples[index] for index in positions]
    sources = [
        formal_source(samples[index], metadata[index], contracts[index], registered)
        for index, registered in zip(positions, protocol["selection"])
    ]
    prompted = []
    for sample, source in zip(selected_samples, sources):
        prompt = build_formal_prompt(
            source.question,
            answer_mode=source.answer_mode,
            options=source.options,
            valid_letters=source.valid_letters,
        )
        prompted.append(VisionLanguageSample(sample.stage2, prompt.user, sample.answer))

    candidate_result = json.loads(
        Path(audit["artifacts"]["candidate_audit"]["path"]).read_text()
    )
    groups = candidate_v7.eligible_candidate_groups(candidate_result)
    model, model_audit = w25_v7.build_frozen_w25(
        protocol, audit, parent_protocol, w25_protocol, device
    )
    adapter = model.decoder_visual_summary_adapter
    if not isinstance(adapter, torch.nn.Module):
        raise RuntimeError("W28 preflight did not install the W25 adapter")
    versions = parameter_versions(model)
    vocabulary = ConceptVocabulary.load(
        Path(audit["training_inputs"]["concept_vocabulary"]["path"])
    )
    identity = progress_identity(
        protocol_sha256=audit["protocol"]["sha256"],
        parent_checkpoint_sha256=audit["artifacts"]["parent_checkpoint"]["sha256"],
        w25_checkpoint_sha256=audit["artifacts"]["w25_checkpoint"]["sha256"],
        w28_result_sha256=audit["artifacts"]["w28_development_result"]["sha256"],
        rows=protocol["selection"],
    )
    progress_path = Path(audit["progress"])
    if args.resume:
        state = torch.load(progress_path, map_location="cpu", weights_only=False)
        validate_progress(state, identity)
        state["resume_count"] = int(state["resume_count"]) + 1
    else:
        state = {
            "format_version": 1,
            "identity": identity,
            "next_index": 0,
            "processed_batch_count": 0,
            "resume_count": 0,
            "rows": {},
            "per_sample_loads": [],
            "task_ids": [],
            "modality_ids": [],
        }
    current_batches = 0
    collator = VisionLanguageCollator(vocabulary)
    while int(state["next_index"]) < len(prompted):
        index = int(state["next_index"])
        registered = protocol["selection"][index]
        source = sources[index]
        prompt = build_formal_prompt(
            source.question,
            answer_mode=source.answer_mode,
            options=source.options,
            valid_letters=source.valid_letters,
        )
        batch = collator([prompted[index]]).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            (
                output,
                predictions,
                raw_scores,
                adjusted_scores,
                weight_label,
                adapter_enabled,
            ) = formal_w28.decode_stage2_batch(
                bridge=model,
                adapter=adapter,
                stage2_batch=batch,
                sources=[source],
                prompts=[prompt],
                decoder=str(registered["decoder"]),
                group_key=registered.get("candidate_group"),
                candidate_groups=groups,
                selector=selector,
            )
        diagnostics = output.get("moe_diagnostics")
        if diagnostics is None or not diagnostics.get("layers"):
            raise RuntimeError("W28 preflight lacks routing diagnostics")
        loads = torch.tensor(
            [layer["per_sample_load"] for layer in diagnostics["layers"]]
        ).mean(dim=0)
        state["per_sample_loads"].append(loads)
        state["task_ids"].append(
            batch.stage2.task_ids.masked_fill(~batch.stage2.task_mask, -1).cpu()
        )
        state["modality_ids"].append(v1.dominant_modality(batch))
        state["rows"][str(index)] = {
            "sample_id": source.sample_id,
            "question_id": source.question_id,
            "dataset": source.dataset,
            "split": source.split,
            "task_category": source.task_category,
            "question": source.question,
            "prediction": predictions[0],
            "reference": source.answer,
            "answer_mode": source.answer_mode,
            "options": list(source.options),
            "valid_letters": list(source.valid_letters),
            "image_labels": [],
            "matched_language_loss": float(
                output["per_sample_language_loss"][0].float().cpu()
            ),
            "max_new_tokens": prompt.max_new_tokens,
            "decoder": registered["decoder"],
            "candidate_group": registered.get("candidate_group"),
            "prior_weight_label": weight_label,
            "candidate_raw_scores": raw_scores[0] if raw_scores is not None else None,
            "candidate_adjusted_scores": (
                adjusted_scores[0] if adjusted_scores is not None else None
            ),
            "w25_adapter_enabled": adapter_enabled,
        }
        state["next_index"] = index + 1
        state["processed_batch_count"] = int(state["processed_batch_count"]) + 1
        current_batches += 1
        atomic_torch_save(progress_path, state)
        print(f"W28-formal-preflight samples={index + 1}/{len(prompted)}", flush=True)
        if (
            args.max_batches is not None
            and current_batches >= args.max_batches
            and int(state["next_index"]) < len(prompted)
        ):
            print(
                json.dumps(
                    {
                        "status": INTERRUPTED_STATUS,
                        "progress": str(progress_path),
                        "development_forwards": int(state["next_index"]),
                        "formal_test_forwards": 0,
                    },
                    indent=2,
                )
            )
            return

    validate_progress(state, identity)
    rows = [state["rows"][str(index)] for index in range(len(prompted))]
    loads = torch.cat(state["per_sample_loads"])
    routing = expert_load_statistics(loads.mean(dim=0))
    routing.update(
        {
            "task_expert_mutual_information": group_expert_mutual_information(
                torch.cat(state["task_ids"]), loads
            ),
            "modality_expert_mutual_information": group_expert_mutual_information(
                torch.cat(state["modality_ids"]), loads
            ),
        }
    )
    expected_counts = {
        str(key): int(value)
        for key, value in protocol["acceptance"]["required_decoder_counts"].items()
    }
    decoder_counts = dict(sorted(Counter(row["decoder"] for row in rows).items()))
    checks = {
        "sample_count_exact": len(rows) == int(protocol["acceptance"]["sample_count"]),
        "decoder_counts_exact": decoder_counts == expected_counts,
        "resume_count_exact": int(state["resume_count"])
        == int(protocol["acceptance"]["required_resume_count"]),
        "candidate_prior_weights_exact": all(
            row["prior_weight_label"] == selector[row["candidate_group"]]
            for row in rows
            if row["decoder"] == "train_candidate_likelihood"
        ),
        "w25_only_on_candidate_segments": all(
            row["w25_adapter_enabled"]
            == (row["decoder"] == "train_candidate_likelihood")
            for row in rows
        ),
        "candidate_scores_present": all(
            row["candidate_raw_scores"] is not None
            for row in rows
            if row["decoder"] != "greedy_generation"
        ),
        "frozen_parameters_unchanged": parameter_versions(model) == versions,
        "formal_or_test_forwards_zero": True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"W28 formal preflight gates failed: {checks}")
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS,
        "preflight_passed": True,
        "sample_count": len(rows),
        "audit": audit,
        "development_loader_audit": loader_audit,
        "source_audit": source_audit,
        "model_audit": model_audit,
        "selector": selector,
        "progress_audit": {
            "path": str(progress_path.resolve()),
            "sha256": sha256_file(progress_path),
            "processed_batch_count": int(state["processed_batch_count"]),
            "resume_count": int(state["resume_count"]),
        },
        "decoder_counts": decoder_counts,
        "metrics": score_prediction_rows(rows),
        "routing": routing,
        "checks": checks,
        "policy_audit": {
            "partition": "development",
            "development_sample_forwards": len(rows),
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_consumption_markers": 0,
            "result_use": "runner_validation_only",
        },
        "predictions": rows,
    }
    output_path = Path(audit["output"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_path, report)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "predictions"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
