#!/usr/bin/env python3
"""Smoke the frozen W22R composite model on the non-Test R2-S cache.

The runner intentionally consumes only the cache's ``internal_validation``
partition.  It reconstructs the complete W22G bridge, installs the
multiplicative decoder residual, and loads the immutable W22R adapter state.
The same progress file is used for an exact, output-preserving resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.trainers.vision_language_trainer import answer_token_f1
from scripts import train_uft_r2s_w22m_decoder_visual_residual as w22m
from scripts import train_uft_r2s_w22o_multiplicative_visual_residual as w22o
from scripts.smoke_uft_r2s_w18d_unified_migration import resolve_workspace_path
from scripts.train_evaluate_uft_r2s_factor import (
    R2SCacheDataset,
    same_task_donors,
    shared_dense_only,
)
from scripts.train_uft_r2s_strong_baseline_seed import (
    TASK_OUTPUT_INSTRUCTIONS,
    StrongBaselineDataset,
)

EXPECTED_STATUS = "W22R_COMPOSITE_RUNNER_TRAIN_DEVELOPMENT_SMOKE_PREREGISTERED"
CONDITIONS = ("matched", "question_only", "same_task_shuffled", "blank")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Stop after this many batches while retaining an exact progress checkpoint.",
    )
    return parser.parse_args()


def sha256_bytes(parts: list[str]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def verify(path: Path, expected: str, label: str) -> dict[str, str]:
    resolved = path.resolve()
    observed = sha256_file(resolved)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected}")
    return {"path": str(resolved), "sha256": observed}


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != args.protocol_sha256:
        raise ValueError(f"W22R smoke protocol SHA-256 mismatch: {protocol_sha}")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize the W22R composite smoke")
    expected_output = resolve_workspace_path(protocol["execution"]["output_dir"])
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W22R smoke output differs from the preregistered path")
    if args.max_batches < 0:
        raise ValueError("max-batches cannot be negative")
    if args.resume:
        if not args.output_dir.is_dir() or not (args.output_dir / "progress.json").is_file():
            raise FileNotFoundError("--resume requires an existing W22R smoke progress file")
        if (args.output_dir / "result.json").exists():
            raise FileExistsError("W22R smoke already has a final result")
    elif args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W22R smoke output: {args.output_dir}")

    artifacts = protocol["artifacts"]
    audit = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha},
        "artifacts": {},
    }
    for name, specification in artifacts.items():
        path = resolve_workspace_path(specification["path"])
        audit["artifacts"][name] = verify(path, specification["sha256"], name)

    w22o_path = resolve_workspace_path(artifacts["w22o_protocol"]["path"])
    w22o_protocol = json.loads(w22o_path.read_text())
    if w22o_protocol.get("status") != "W22O_MULTIPLICATIVE_DECODER_VISUAL_RESIDUAL_PREREGISTERED":
        raise ValueError("W22O parent protocol has an unexpected status")
    expected_w22g = w22o_protocol["parents"]["w22g_checkpoint"]
    if expected_w22g["sha256"] != artifacts["w22g_checkpoint"]["sha256"]:
        raise ValueError("W22G checkpoint differs from the W22O parent lineage")
    audit["w22o_protocol_status"] = w22o_protocol["status"]
    audit["implementation"] = {
        relative: verify(
            resolve_workspace_path(specification["path"]), specification["sha256"], relative
        )
        for relative, specification in protocol["implementation"].items()
    }
    return protocol, {"audit": audit, "w22o_protocol": w22o_protocol}


def build_composite_model(
    w22o_protocol: dict[str, Any], adapter_path: Path, device: torch.device
) -> tuple[torch.nn.Module, list[torch.nn.Module], dict[str, Any]]:
    """Rebuild W22G and attach only the frozen W22R residual adapter."""

    bridge, parent_audit = w22m.initialize_parent(w22o_protocol, device)
    wrappers = w22o.install_decoder_residuals(bridge, w22o_protocol, device)
    checkpoint = torch.load(adapter_path, map_location="cpu", weights_only=False)
    if checkpoint.get("scope") != "AgriMoE UFT-R2-S W22R selected task-gain candidate":
        raise ValueError("W22R adapter checkpoint scope is not the frozen primary candidate")
    w22m.load_adapter_state(wrappers, checkpoint["adapter_state"])
    bridge.requires_grad_(False).eval()
    if any(parameter.requires_grad for parameter in bridge.parameters()):
        raise RuntimeError("composite W22R model exposed trainable parameters")
    return (
        bridge,
        wrappers,
        {
            "parent": parent_audit,
            "adapter_tensor_count": len(checkpoint["adapter_state"]),
            "wrapped_decoder_indices": list(bridge.moe_controller.layer_indices),
            "wrapped_layer_count": len(wrappers),
            "base_model": "complete frozen W22G",
            "adapter": "frozen task-selective multiplicative decoder visual residual",
            "model_mode": "eval",
            "optimizer_steps": 0,
        },
    )


def select_indices(payload: dict[str, Any], protocol: dict[str, Any]) -> list[int]:
    partition = protocol["execution"]["partition"]
    grouped: dict[tuple[str, str], list[int]] = {}
    for index in payload["partitions"][partition]:
        record = payload["records"][index]
        grouped.setdefault((record["dataset"], record["task"]), []).append(index)
    count = int(protocol["execution"]["samples_per_dataset_task"])
    selected: list[int] = []
    for key in sorted(grouped):
        ordered = sorted(grouped[key], key=lambda index: payload["records"][index]["sample_id"])
        if len(ordered) < count:
            raise ValueError(f"W22R smoke lacks {count} samples for {key}")
        selected.extend(ordered[:count])
    if len(selected) != int(protocol["execution"]["expected_sample_count"]):
        raise RuntimeError("W22R smoke selection count differs from protocol")
    return selected


def condition_loader(
    payload: dict[str, Any],
    indices: list[int],
    donors: dict[int, int],
    vocabulary: ConceptVocabulary,
    condition: str,
    batch_size: int,
) -> DataLoader:
    if condition == "matched":
        dataset = StrongBaselineDataset(payload, indices, condition="matched")
    else:
        dataset = R2SCacheDataset(
            payload,
            indices,
            visual_donors=donors if condition == "same_task_shuffled" else None,
            condition=condition,
        )
        # R2SCacheDataset intentionally leaves the base question untouched.  Add
        # the frozen task output instruction through the same production dataset.
        if condition != "matched":
            dataset = _InstructionDataset(dataset, payload)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )


class _InstructionDataset(torch.utils.data.Dataset):
    """Add the locked output instruction to intervention samples."""

    def __init__(self, base: R2SCacheDataset, payload: dict[str, Any]) -> None:
        self.base = base
        self.payload = payload

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, position: int) -> Any:
        sample = self.base[position]
        raw_id = sample.stage2.sample_id.split(":", 1)[1]
        record = next(row for row in self.payload["records"] if row["sample_id"] == raw_id)
        instruction = TASK_OUTPUT_INSTRUCTIONS[record["task"]]
        return type(sample)(sample.stage2, f"{sample.question}\n{instruction}", sample.answer)


def intervention_batch(
    payload: dict[str, Any],
    indices: list[int],
    donors: dict[int, int],
    vocabulary: ConceptVocabulary,
    condition: str,
    batch_size: int,
) -> list[Any]:
    return list(condition_loader(payload, indices, donors, vocabulary, condition, batch_size))


def forward_condition(
    bridge: torch.nn.Module,
    wrappers: list[torch.nn.Module],
    batch: Any,
    device: torch.device,
    condition: str,
    max_new_tokens: int,
) -> tuple[torch.Tensor, list[str]]:
    batch = batch.to(device)
    with ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        if condition == "question_only":
            stack.enter_context(bridge.without_visual_prefix())
            stack.enter_context(w22m.without_adapter_visual_condition(wrappers))
        with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
            output = bridge(batch)
        if condition == "matched":
            with shared_dense_only(bridge):
                generated = bridge.generate(batch, max_new_tokens=max_new_tokens)
        else:
            generated = []
    return output["per_sample_language_loss"].detach().float().cpu(), generated


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def rouge_l(prediction: str, reference: str) -> float:
    first, second = normalize(prediction).split(), normalize(reference).split()
    if not first or not second:
        return 0.0
    previous = [0] * (len(second) + 1)
    for token in first:
        current = [0]
        for index, target in enumerate(second, start=1):
            current.append(
                previous[index - 1] + 1 if token == target else max(previous[index], current[-1])
            )
        previous = current
    lcs = previous[-1]
    precision, recall = lcs / len(first), lcs / len(second)
    return 2 * precision * recall / max(precision + recall, 1e-12)


def score_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    predictions = [row["prediction"] for row in rows]
    references = [row["reference"] for row in rows]
    return {
        "count": len(rows),
        "exact_match": float(
            np.mean([normalize(p) == normalize(r) for p, r in zip(predictions, references)])
        ),
        "token_f1": float(
            np.mean([answer_token_f1(p, r) for p, r in zip(predictions, references)])
        ),
        "rouge_l": float(np.mean([rouge_l(p, r) for p, r in zip(predictions, references)])),
        "non_empty_rate": float(np.mean([bool(normalize(p)) for p in predictions])),
        "mean_matched_loss": float(np.mean([row["matched_loss"] for row in rows])),
        "mean_question_only_loss": float(np.mean([row["question_only_loss"] for row in rows])),
        "mean_same_task_shuffled_loss": float(
            np.mean([row["same_task_shuffled_loss"] for row in rows])
        ),
        "mean_blank_loss": float(np.mean([row["blank_loss"] for row in rows])),
    }


def load_progress(
    path: Path, protocol_sha: str, selected_ids: list[str]
) -> tuple[list[dict[str, Any]], int, int]:
    progress = json.loads(path.read_text())
    if (
        progress["protocol_sha256"] != protocol_sha
        or progress["selected_sample_ids"] != selected_ids
    ):
        raise ValueError("W22R smoke progress lineage differs")
    rows = list(progress["rows"])
    next_index = int(progress["next_index"])
    if next_index != len(rows):
        raise ValueError("W22R smoke progress is not an exact prefix")
    return rows, next_index, int(progress.get("resume_count", 0)) + 1


def main() -> None:
    args = parse_args()
    protocol, lineage = load_protocol(args)
    protocol_sha = lineage["audit"]["protocol"]["sha256"]
    payload = load_private_mmap_cache(
        resolve_workspace_path(protocol["artifacts"]["cache"]["path"])
    )
    selected = select_indices(payload, protocol)
    selected_ids = [payload["records"][index]["sample_id"] for index in selected]
    donors = same_task_donors(payload, selected)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["artifacts"]["concept_vocabulary"]["path"])
    )
    device = torch.device("cuda")

    rows: list[dict[str, Any]] = []
    start_index = 0
    resume_count = 0
    if args.resume:
        rows, start_index, resume_count = load_progress(
            args.output_dir / "progress.json", protocol_sha, selected_ids
        )
    else:
        args.output_dir.mkdir(parents=True)

    bridge, wrappers, model_audit = build_composite_model(
        lineage["w22o_protocol"],
        resolve_workspace_path(protocol["artifacts"]["w22r_checkpoint"]["path"]),
        device,
    )
    batch_size = int(protocol["execution"]["batch_size"])
    max_new_tokens = int(protocol["execution"]["max_new_tokens"])
    batch_count = 0
    with torch.no_grad():
        for start in range(start_index, len(selected), batch_size):
            batch_indices = selected[start : start + batch_size]
            condition_batches = {
                condition: intervention_batch(
                    payload, batch_indices, donors, vocabulary, condition, batch_size
                )[0]
                for condition in CONDITIONS
            }
            prompts = list(condition_batches["matched"].questions)
            if any("\n" not in prompt for prompt in prompts):
                raise RuntimeError("W22R prompt contract lost the task output instruction")
            outputs = {
                condition: forward_condition(
                    bridge,
                    wrappers,
                    condition_batches[condition],
                    device,
                    condition,
                    max_new_tokens,
                )
                for condition in CONDITIONS
            }
            matched_losses, predictions = outputs["matched"]
            for offset, (index, prediction) in enumerate(zip(batch_indices, predictions)):
                record = payload["records"][index]
                rows.append(
                    {
                        "sample_id": record["sample_id"],
                        "dataset": record["dataset"],
                        "task": record["task"],
                        "prompt": prompts[offset],
                        "prediction": prediction,
                        "reference": record["answer"],
                        "matched_loss": float(matched_losses[offset]),
                        "question_only_loss": float(outputs["question_only"][0][offset]),
                        "same_task_shuffled_loss": float(outputs["same_task_shuffled"][0][offset]),
                        "blank_loss": float(outputs["blank"][0][offset]),
                    }
                )
            batch_count += 1
            atomic_write_json(
                args.output_dir / "progress.json",
                {
                    "format_version": 1,
                    "status": "W22R_COMPOSITE_RUNNER_IN_PROGRESS",
                    "protocol_sha256": protocol_sha,
                    "selected_sample_ids": selected_ids,
                    "next_index": len(rows),
                    "resume_count": resume_count,
                    "rows": rows,
                },
            )
            if args.max_batches and batch_count >= args.max_batches:
                print(
                    json.dumps(
                        {"status": "W22R_COMPOSITE_RUNNER_CHECKPOINTED", "next_index": len(rows)}
                    )
                )
                return

    if len(rows) != len(selected):
        raise RuntimeError("W22R smoke ended without consuming the selected prefix")
    prompt_sha = sha256_bytes([row["prompt"] for row in rows])
    finite = all(
        np.isfinite(row[key])
        for row in rows
        for key in ("matched_loss", "question_only_loss", "same_task_shuffled_loss", "blank_loss")
    )
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W22R_COMPOSITE_RUNNER_SMOKE_PASSED"
        if finite
        else "W22R_COMPOSITE_RUNNER_SMOKE_FAILED",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": protocol_sha,
        "lineage_audit": lineage["audit"],
        "model_audit": model_audit,
        "partition": protocol["execution"]["partition"],
        "selected_sample_count": len(rows),
        "prompt_audit": {
            "prompt_sha256": prompt_sha,
            "all_prompts_include_output_instruction": all("\n" in row["prompt"] for row in rows),
            "prompt_count": len(rows),
        },
        "scorer": protocol["scorer"],
        "metrics": score_rows(rows),
        "causal_diagnostics": {
            "question_only_loss_increase": float(
                np.mean([row["question_only_loss"] - row["matched_loss"] for row in rows])
            ),
            "same_task_shuffled_loss_increase": float(
                np.mean([row["same_task_shuffled_loss"] - row["matched_loss"] for row in rows])
            ),
            "blank_loss_increase": float(
                np.mean([row["blank_loss"] - row["matched_loss"] for row in rows])
            ),
        },
        "resume_audit": {
            "exact_resume_count": resume_count,
            "progress_rows": len(rows),
            "raw_predictions_retained": True,
            "optimizer_steps": 0,
        },
        "checks": {
            "all_outputs_finite": finite,
            "prompt_contract": all("\n" in row["prompt"] for row in rows),
            "raw_predictions_retained": all(
                "prediction" in row and "reference" in row for row in rows
            ),
        },
        "predictions": rows,
    }
    atomic_write_json(args.output_dir / "result.json", report)
    (args.output_dir / "progress.json").unlink()
    print(
        json.dumps({key: value for key, value in report.items() if key != "predictions"}, indent=2)
    )
    if report["status"] != "W22R_COMPOSITE_RUNNER_SMOKE_PASSED":
        raise RuntimeError("W22R composite smoke failed")


if __name__ == "__main__":
    main()
