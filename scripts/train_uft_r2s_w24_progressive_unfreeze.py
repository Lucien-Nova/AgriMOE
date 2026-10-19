#!/usr/bin/env python3
"""Train the W22R composite on unified Train/Development with progressive unfreezing.

The runner has no Test/retained input surface.  ``smoke`` uses the frozen all-task
preflight cache, while ``development`` uses the audited Stage-4 Train and Development
shards.  A progress checkpoint is written after every optimizer step so an interrupted
run can resume from an exact sample-order prefix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from agrimoe.data import (
    ConceptVocabulary,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.data.stage4_cache import (
    atomic_torch_save,
    atomic_write_json,
    sha256_file,
)
from agrimoe.data.stage4_formal import HierarchicalStage4Sampler
from agrimoe.evaluation import expert_load_statistics, group_expert_mutual_information
from agrimoe.trainers.vision_language_trainer import (
    answer_token_f1,
    normalized_exact_match,
)
from scripts.run_uft_r2s_w22r_composite_smoke import build_composite_model

EXPECTED_STATUS = "W24_UNIFIED_PROGRESSIVE_UNFREEZE_PREREGISTERED"
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = Path(__file__).resolve().parents[1]
TEST_BOUNDARY_TOKENS = ("retained", "formal_test", "holdout")
DECODER_PATTERN = re.compile(r"\.layers\.(\d+)\.")

TASK_OUTPUT_INSTRUCTIONS = {
    0: "Answer concisely in English and include only information asked for.",
    1: "Answer with only the shortest correct crop or plant name.",
    2: "Start with Healthy or Diseased, then give at most one short visual reason.",
    3: "Start with the disease name, then give at most one short visual reason.",
    4: "Name the visible symptoms before any interpretation.",
    5: "Give a concise diagnosis supported by visible evidence.",
    6: "Describe only the requested land-cover evidence.",
    7: "Answer the presence question directly and briefly.",
    8: "Answer with only the requested spatial relation.",
    9: "Answer the geographic-context question directly and briefly.",
    10: "Answer with only the requested class label.",
    11: "Answer with only the requested value or shortest phrase.",
    12: "Answer with only the requested class label.",
}


class PromptedDataset(Dataset[VisionLanguageSample]):
    """Append a task-only output contract without exposing a target label."""

    def __init__(self, samples: Sequence[VisionLanguageSample], indices: Sequence[int]) -> None:
        self.samples = samples
        self.indices = tuple(int(index) for index in indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> VisionLanguageSample:
        sample = self.samples[self.indices[position]]
        task_id = int(sample.stage2.semantics.task_id)
        instruction = TASK_OUTPUT_INSTRUCTIONS[task_id]
        question = sample.question.rstrip()
        if instruction not in question:
            question = f"{question}\n{instruction}"
        return VisionLanguageSample(sample.stage2, question, sample.answer)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "development"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--stop-after-optimizer-steps",
        type=int,
        default=0,
        help="Engineering stop boundary; smoke only. Zero means run the registered budget.",
    )
    return parser.parse_args()


def resolve_workspace_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    if path.parts and path.parts[0] == CODE_ROOT.name:
        return (WORKSPACE_ROOT / path).resolve()
    workspace_candidate = (WORKSPACE_ROOT / path).resolve()
    if workspace_candidate.exists():
        return workspace_candidate
    return (CODE_ROOT / path).resolve()


def _walk_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for nested in value.values():
            yield from _walk_strings(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            yield from _walk_strings(nested)


def validate_non_test_boundary(protocol: dict[str, Any]) -> None:
    """Reject any data/evaluation input whose registered role can consume Test state."""

    boundary = protocol.get("data_boundary", {})
    if set(boundary.get("allowed_partitions", ())) != {"train", "development"}:
        raise ValueError("W24 permits only Train and Development partitions")
    if boundary.get("test_forwards") != 0:
        raise ValueError("W24 must register zero Test forwards")
    scoped = {
        "training_inputs": protocol.get("training_inputs", {}),
        "evaluation": protocol.get("evaluation", {}),
    }
    lowered = tuple(text.casefold() for text in _walk_strings(scoped))
    offenders = [
        text
        for text in lowered
        if any(token in text for token in TEST_BOUNDARY_TOKENS)
    ]
    if offenders:
        raise ValueError(f"W24 protocol exposes a forbidden evaluation input: {offenders[0]}")


def verify_file(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return {"path": str(path), "sha256": observed}


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed_protocol_sha = sha256_file(protocol_path)
    if observed_protocol_sha != args.protocol_sha256:
        raise ValueError("W24 protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W24 progressive unfreezing")
    validate_non_test_boundary(protocol)
    expected_output = resolve_workspace_path(protocol["execution"][f"{args.mode}_output_dir"])
    if args.output_dir.resolve() != expected_output:
        raise ValueError("W24 output directory differs from the registered path")
    if args.stop_after_optimizer_steps < 0:
        raise ValueError("stop-after-optimizer-steps cannot be negative")
    if args.mode == "development" and args.stop_after_optimizer_steps:
        raise ValueError("bounded optimizer-step stops are smoke-only")
    if args.resume is None and args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W24 output: {args.output_dir}")
    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(args.resume)
        if args.resume.resolve() != (args.output_dir / "progress.pt").resolve():
            raise ValueError("W24 resume must use the registered progress checkpoint")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed_protocol_sha},
        "parents": {},
        "training_inputs": {},
        "implementation": {},
    }
    for label, specification in protocol["parents"].items():
        audit["parents"][label] = verify_file(specification, label)
    for label, specification in protocol["training_inputs"].items():
        audit["training_inputs"][label] = verify_file(specification, label)
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"W24 implementation changed after registration: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }
    return protocol, audit


def parameter_role(name: str, *, top_decoder_layers: set[int]) -> str | None:
    """Map one composite-model parameter to a disjoint progressive group."""

    if name.startswith("stage2_model.") or name.startswith("visual_to_language."):
        return "bridge"
    if name.startswith("predicted_concept_residual.") or name.startswith(
        "predicted_concept_prefix."
    ):
        return "bridge"
    if ".lora_" in name:
        return "lora"
    if ".mlp.base_ffn.specialists." in name and ".adapter." in name:
        return "expert_adapter"
    if ".mlp.base_ffn.router." in name or ".mlp.base_ffn.condition_encoder." in name:
        return "router"
    if (
        ".mlp.visual_projection." in name
        or ".mlp.task_gate." in name
        or name.endswith(".mlp.gate_logit")
    ):
        return "residual"
    match = DECODER_PATTERN.search(name)
    if match and int(match.group(1)) in top_decoder_layers:
        return "top_decoder"
    return None


def configure_phase(
    model: torch.nn.Module,
    phase: dict[str, Any],
    *,
    decoder_layer_count: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Freeze the model, then reopen only the roles registered for one phase."""

    roles = tuple(str(role) for role in phase["train_roles"])
    unknown = set(roles).difference(
        {"bridge", "residual", "lora", "expert_adapter", "router", "top_decoder"}
    )
    if unknown:
        raise ValueError(f"unknown W24 train roles: {sorted(unknown)}")
    top_count = int(phase.get("top_decoder_layer_count", 0))
    if not 0 <= top_count <= decoder_layer_count:
        raise ValueError("invalid top decoder layer count")
    if ("top_decoder" in roles) != bool(top_count):
        raise ValueError("top_decoder role and layer count must be enabled together")
    top_layers = set(range(decoder_layer_count - top_count, decoder_layer_count))

    model.requires_grad_(False)
    grouped: dict[str, list[torch.nn.Parameter]] = {role: [] for role in roles}
    names: dict[str, list[str]] = {role: [] for role in roles}
    for name, parameter in model.named_parameters():
        role = parameter_role(name, top_decoder_layers=top_layers)
        if role in grouped:
            parameter.requires_grad_(True)
            grouped[role].append(parameter)
            names[role].append(name)
    empty = [role for role, parameters in grouped.items() if not parameters]
    if empty:
        raise RuntimeError(f"W24 phase exposes empty trainable groups: {empty}")

    controller = getattr(model, "moe_controller", None)
    if controller is None:
        raise RuntimeError("W24 requires an installed MoE controller")
    controller.router_locked = "router" not in roles
    for layer in controller.layers:
        layer.router.active_noise = 0.0

    learning_rates = phase["learning_rates"]
    optimizer_groups = [
        {
            "params": grouped[role],
            "lr": float(learning_rates[role]),
            "name": role,
        }
        for role in roles
    ]
    audit = {
        "phase": phase["name"],
        "roles": list(roles),
        "top_decoder_layers": sorted(top_layers),
        "trainable_tensors": {role: len(parameters) for role, parameters in grouped.items()},
        "trainable_parameters": {
            role: sum(parameter.numel() for parameter in parameters)
            for role, parameters in grouped.items()
        },
        "trainable_names_sha256": {
            role: hashlib.sha256("\n".join(names[role]).encode()).hexdigest()
            for role in roles
        },
        "router_locked": controller.router_locked,
    }
    return optimizer_groups, audit


def sample_metadata(sample: VisionLanguageSample, dataset: str, task_id: int) -> dict[str, Any]:
    return {
        "dataset": str(dataset),
        "task_id": int(task_id),
        "modality_ids": sorted(set(int(value) for value in sample.stage2.modality_ids.tolist())),
    }


def _resolve_code_relative(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (CODE_ROOT / path).resolve()


def load_full_unified(
    cache_audit_path: Path, spectral_index_path: Path
) -> tuple[dict[str, list[VisionLanguageSample]], dict[str, list[dict[str, Any]]]]:
    """Load only the audited Stage-4 Train/Development shards and spectral references."""

    audit = json.loads(cache_audit_path.read_text())
    spectral_index = json.loads(spectral_index_path.read_text())
    if not audit.get("passed") or not spectral_index.get("passed"):
        raise ValueError("W24 unified inputs have not passed their source audits")
    samples = {"train": [], "development": []}
    metadata = {"train": [], "development": []}

    build_state = _resolve_code_relative(audit["build_state"])
    visual_root = build_state.parent / "visual"
    for name, expected_sha in sorted(audit["visual"]["shard_hashes"].items()):
        path = visual_root / f"{name}.pt"
        if sha256_file(path) != expected_sha:
            raise ValueError(f"W24 visual shard changed after audit: {name}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        partition = str(payload["partition"])
        if partition not in samples:
            raise ValueError(f"W24 found forbidden visual partition: {partition}")
        for sample, dataset, task_id in zip(
            payload["samples"], payload["datasets"], payload["task_ids"]
        ):
            samples[partition].append(sample)
            metadata[partition].append(sample_metadata(sample, dataset, int(task_id)))

    markers = {
        "BigEarthNet-S2": "bigearthnet_vlm_cache.pt",
        "SICKLE": "train_calibration_test_cache.pt",
        "WHU-Hi-HongHu": "honghu_development_cache.pt",
    }
    source_paths = [_resolve_code_relative(path) for path in spectral_index["sources"]]
    for partition, datasets in spectral_index["partitions"].items():
        if partition not in samples:
            raise ValueError(f"W24 found forbidden spectral partition: {partition}")
        for dataset, references in datasets.items():
            matches = [path for path in source_paths if path.name == markers[dataset]]
            if len(matches) != 1:
                raise ValueError(f"cannot resolve W24 spectral source: {dataset}")
            source = torch.load(matches[0], map_location="cpu", weights_only=False)
            for reference in references:
                sample = source[reference["source_key"]][reference["source_index"]]
                if sample.stage2.sample_id != reference["sample_id"]:
                    raise ValueError("W24 spectral reference alignment changed")
                samples[partition].append(sample)
                metadata[partition].append(
                    sample_metadata(sample, dataset, int(reference["task_id"]))
                )
    return samples, metadata


def load_training_data(
    protocol: dict[str, Any], mode: str
) -> tuple[dict[str, list[VisionLanguageSample]], dict[str, list[dict[str, Any]]]]:
    inputs = protocol["training_inputs"]
    if mode == "smoke":
        payload = torch.load(
            resolve_workspace_path(inputs["all_task_preflight_cache"]["path"]),
            map_location="cpu",
            weights_only=False,
        )
        samples = {
            partition: list(payload[partition])
            for partition in ("train", "development")
        }
        metadata = {}
        for partition in ("train", "development"):
            raw_metadata = payload[f"{partition}_metadata"]
            metadata[partition] = [
                sample_metadata(sample, item["dataset"], int(item["task_id"]))
                for sample, item in zip(samples[partition], raw_metadata)
            ]
        return samples, metadata
    return load_full_unified(
        resolve_workspace_path(inputs["stage4_cache_audit"]["path"]),
        resolve_workspace_path(inputs["spectral_index"]["path"]),
    )


def coverage(metadata: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(metadata),
        "datasets": sorted({str(item["dataset"]) for item in metadata}),
        "task_ids": sorted({int(item["task_id"]) for item in metadata}),
        "modality_ids": sorted(
            {
                int(modality)
                for item in metadata
                for modality in item["modality_ids"]
            }
        ),
        "dataset_task_counts": dict(
            sorted(
                Counter(
                    f"{item['dataset']}::task_{int(item['task_id'])}" for item in metadata
                ).items()
            )
        ),
    }


def sample_order(
    metadata: Sequence[dict[str, Any]], epoch_size: int, seed: int, epoch: int
) -> list[int]:
    sampler = HierarchicalStage4Sampler(metadata, epoch_size, seed)
    sampler.epoch = epoch
    return list(iter(sampler))


def order_sha256(samples: Sequence[VisionLanguageSample], indices: Sequence[int]) -> str:
    identifiers = "\n".join(samples[index].stage2.sample_id for index in indices)
    return hashlib.sha256(identifiers.encode()).hexdigest()


def checkpoint_identity(
    protocol_sha: str,
    audit: dict[str, Any],
    *,
    mode: str,
    phase: str,
    epoch: int,
    order_sha: str,
) -> dict[str, Any]:
    return {
        "protocol_sha256": protocol_sha,
        "parent_sha256": {
            name: value["sha256"] for name, value in sorted(audit["parents"].items())
        },
        "training_input_sha256": {
            name: value["sha256"]
            for name, value in sorted(audit["training_inputs"].items())
        },
        "mode": mode,
        "phase": phase,
        "epoch": int(epoch),
        "sample_order_sha256": order_sha,
    }


def validate_resume_identity(observed: dict[str, Any], expected: dict[str, Any]) -> None:
    if observed != expected:
        differing = sorted(
            key for key in set(observed) | set(expected) if observed.get(key) != expected.get(key)
        )
        raise ValueError(f"W24 resume identity mismatch: {differing}")


def changed_state(
    model: torch.nn.Module, allowed_roles: set[str], top_count: int
) -> dict[str, Any]:
    base = model.language_model.get_base_model()
    decoder_count = len(base.model.layers)
    top_layers = set(range(decoder_count - top_count, decoder_count))
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if parameter_role(name, top_decoder_layers=top_layers) in allowed_roles
    }


def dominant_modality(batch: Any) -> torch.Tensor:
    values = []
    for modality_ids, visual_mask in zip(batch.stage2.modality_ids, batch.stage2.visual_mask):
        valid = modality_ids[visual_mask]
        values.append(int(valid.mode().values) if valid.numel() else -1)
    return torch.tensor(values)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    samples: Sequence[VisionLanguageSample],
    metadata: Sequence[dict[str, Any]],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    *,
    batch_size: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    model.eval()
    indices = list(range(len(samples)))
    loader = DataLoader(
        PromptedDataset(samples, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    losses: list[float] = []
    predictions: list[str] = []
    references: list[str] = []
    per_sample_loads: list[torch.Tensor] = []
    task_ids: list[torch.Tensor] = []
    modality_ids: list[torch.Tensor] = []
    for batch in loader:
        batch = batch.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(batch)
        losses.extend(output["per_sample_language_loss"].float().cpu().tolist())
        predictions.extend(model.generate(batch, max_new_tokens=max_new_tokens))
        references.extend(batch.answers)
        diagnostics = output.get("moe_diagnostics")
        if diagnostics is None or not diagnostics["layers"]:
            raise RuntimeError("W24 evaluation requires routing diagnostics")
        loads = torch.tensor(
            [layer["per_sample_load"] for layer in diagnostics["layers"]]
        ).mean(dim=0)
        per_sample_loads.append(loads)
        task_ids.append(batch.stage2.task_ids.masked_fill(~batch.stage2.task_mask, -1).cpu())
        modality_ids.append(dominant_modality(batch))
    per_sample_load = torch.cat(per_sample_loads)
    routing = expert_load_statistics(per_sample_load.mean(dim=0))
    routing.update(
        {
            "task_expert_mutual_information": group_expert_mutual_information(
                torch.cat(task_ids), per_sample_load
            ),
            "modality_expert_mutual_information": group_expert_mutual_information(
                torch.cat(modality_ids), per_sample_load
            ),
        }
    )
    token_f1 = [answer_token_f1(pred, ref) for pred, ref in zip(predictions, references)]
    exact = [normalized_exact_match(pred, ref) for pred, ref in zip(predictions, references)]
    buckets: dict[str, list[float]] = {}
    for item, value in zip(metadata, token_f1):
        key = f"{item['dataset']}::task_{int(item['task_id'])}"
        buckets.setdefault(key, []).append(value)
    bucket_f1 = {key: float(np.mean(values)) for key, values in sorted(buckets.items())}
    return {
        "sample_count": len(predictions),
        "mean_language_loss": float(np.mean(losses)),
        "token_f1": float(np.mean(token_f1)),
        "exact_match": float(np.mean(exact)),
        "nonempty_rate": float(np.mean([bool(text.strip()) for text in predictions])),
        "macro_dataset_task_token_f1": float(np.mean(list(bucket_f1.values()))),
        "dataset_task_token_f1": bucket_f1,
        "routing": routing,
        "predictions": [
            {
                "sample_id": samples[index].stage2.sample_id,
                "dataset": metadata[index]["dataset"],
                "task_id": metadata[index]["task_id"],
                "prediction": prediction,
                "reference": reference,
            }
            for index, (prediction, reference) in enumerate(zip(predictions, references))
        ],
    }


def cosine_schedule(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(1, math.ceil(total_steps * warmup_ratio))
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup
        if step < warmup
        else 0.5
        * (1 + math.cos(math.pi * min((step - warmup) / max(total_steps - warmup, 1), 1))),
    )


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)

    samples, metadata = load_training_data(protocol, args.mode)
    train_coverage = coverage(metadata["train"])
    development_coverage = coverage(metadata["development"])
    expected_tasks = list(range(13))
    if (
        train_coverage["task_ids"] != expected_tasks
        or development_coverage["task_ids"] != expected_tasks
    ):
        raise ValueError("W24 data does not cover all thirteen tasks")
    if len(train_coverage["modality_ids"]) < 3 or len(development_coverage["modality_ids"]) < 3:
        raise ValueError("W24 data does not cover RGB, MSI, and HSI experts")

    device = torch.device("cuda")
    w22o_protocol = json.loads(
        resolve_workspace_path(protocol["parents"]["w22o_protocol"]["path"]).read_text()
    )
    model, wrappers, model_audit = build_composite_model(
        w22o_protocol,
        resolve_workspace_path(protocol["parents"]["w22r_checkpoint"]["path"]),
        device,
    )
    if len(wrappers) != 12:
        raise RuntimeError("W24 expected twelve W22R residual wrappers")
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["training_inputs"]["concept_vocabulary"]["path"])
    )
    base = model.language_model.get_base_model()
    decoder_count = len(base.model.layers)
    phases = protocol["training"]["phases"]
    if args.mode == "smoke":
        phase_names = set(protocol["training"]["smoke_phases"])
        phases = [phase for phase in phases if phase["name"] in phase_names]
    if not phases:
        raise ValueError("W24 selected no training phases")

    resume_state = (
        torch.load(args.resume, map_location="cpu", weights_only=False)
        if args.resume is not None
        else None
    )
    resume_count = int(resume_state.get("resume_count", 0)) + 1 if resume_state else 0
    if resume_state:
        incompatible = model.load_state_dict(resume_state["model_state"], strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(
                "W24 resume contains unexpected tensors: "
                f"{incompatible.unexpected_keys[:3]}"
            )
        torch.set_rng_state(resume_state["torch_rng_state"])
        torch.cuda.set_rng_state_all(resume_state["cuda_rng_state"])

    micro_batch_size = int(
        protocol["training"][
            "smoke_micro_batch_size" if args.mode == "smoke" else "micro_batch_size"
        ]
    )
    accumulation_steps = int(
        protocol["training"][
            "smoke_accumulation_steps"
            if args.mode == "smoke"
            else "accumulation_steps"
        ]
    )
    if min(micro_batch_size, accumulation_steps) <= 0:
        raise ValueError("W24 batch size and accumulation must be positive")
    total_registered_steps = 0
    for phase in phases:
        default_epoch_size = protocol["training"][
            "smoke_epoch_size" if args.mode == "smoke" else "development_epoch_size"
        ]
        epoch_size = int(
            default_epoch_size
            if args.mode == "smoke"
            else phase.get("epoch_size", default_epoch_size)
        )
        steps_per_epoch = math.ceil(
            epoch_size
            / micro_batch_size
            / accumulation_steps
        )
        total_registered_steps += steps_per_epoch * int(phase["epochs"])
    if args.mode == "smoke":
        total_registered_steps = int(protocol["training"]["smoke_optimizer_steps"])
    stop_after = args.stop_after_optimizer_steps or total_registered_steps
    if stop_after > total_registered_steps:
        raise ValueError("stop boundary exceeds the registered W24 optimizer budget")

    reports = list(resume_state.get("reports", [])) if resume_state else []
    global_step = int(resume_state.get("global_optimizer_step", 0)) if resume_state else 0
    completed = global_step >= total_registered_steps
    allowed_roles: set[str] = set()
    maximum_top_count = 0
    for phase_index, phase in enumerate(phases):
        allowed_roles.update(str(role) for role in phase["train_roles"])
        maximum_top_count = max(maximum_top_count, int(phase.get("top_decoder_layer_count", 0)))
        for phase_epoch in range(int(phase["epochs"])):
            if completed:
                break
            epoch = sum(int(item["epochs"]) for item in phases[:phase_index]) + phase_epoch
            default_epoch_size = protocol["training"][
                "smoke_epoch_size" if args.mode == "smoke" else "development_epoch_size"
            ]
            epoch_size = int(
                default_epoch_size
                if args.mode == "smoke"
                else phase.get("epoch_size", default_epoch_size)
            )
            indices = sample_order(metadata["train"], epoch_size, seed, epoch)
            order_sha = order_sha256(samples["train"], indices)
            identity = checkpoint_identity(
                artifact_audit["protocol"]["sha256"],
                artifact_audit,
                mode=args.mode,
                phase=str(phase["name"]),
                epoch=epoch,
                order_sha=order_sha,
            )
            optimizer_groups, phase_audit = configure_phase(
                model, phase, decoder_layer_count=decoder_count
            )
            optimizer = torch.optim.AdamW(
                optimizer_groups,
                weight_decay=float(protocol["training"]["weight_decay"]),
            )
            accumulation = accumulation_steps
            steps_this_epoch = math.ceil(
                len(indices) / micro_batch_size / accumulation
            )
            scheduler = cosine_schedule(
                optimizer,
                steps_this_epoch,
                float(protocol["training"]["warmup_ratio"]),
            )
            start_batch = 0
            epoch_losses: list[dict[str, float]] = []
            if resume_state and int(resume_state["epoch"]) == epoch:
                validate_resume_identity(resume_state["identity"], identity)
                optimizer.load_state_dict(resume_state["optimizer"])
                scheduler.load_state_dict(resume_state["scheduler"])
                start_batch = int(resume_state["next_batch_index"])
                epoch_losses = list(resume_state["epoch_losses"])
            loader = DataLoader(
                PromptedDataset(samples["train"], indices),
                batch_size=micro_batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=VisionLanguageCollator(vocabulary),
            )
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for batch_index, batch in enumerate(loader):
                if batch_index < start_batch:
                    continue
                batch = batch.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = model(batch)
                    scaled_loss = output["loss"] / accumulation
                scaled_loss.backward()
                epoch_losses.append(
                    {
                        name: float(output[name].detach().float().cpu())
                        for name in ("loss", "language_loss", "stage2_loss", "moe_loss")
                    }
                )
                should_step = (
                    (batch_index + 1) % accumulation == 0
                    or batch_index + 1 == len(loader)
                )
                if not should_step:
                    continue
                trainable = [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ]
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    trainable, float(protocol["training"]["max_grad_norm"])
                )
                if not torch.isfinite(gradient_norm):
                    raise RuntimeError("W24 produced a non-finite gradient norm")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                progress = {
                    "format_version": 1,
                    "identity": identity,
                    "model_state": changed_state(model, allowed_roles, maximum_top_count),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "next_batch_index": batch_index + 1,
                    "epoch_losses": epoch_losses,
                    "reports": reports,
                    "global_optimizer_step": global_step,
                    "resume_count": resume_count,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state_all(),
                }
                atomic_torch_save(args.output_dir / "progress.pt", progress)
                print(
                    f"W24 mode={args.mode} phase={phase['name']} epoch={epoch} "
                    f"step={global_step}/{total_registered_steps} "
                    f"loss={epoch_losses[-1]['loss']:.6f}",
                    flush=True,
                )
                if global_step >= stop_after:
                    break
            if global_step >= stop_after and global_step < total_registered_steps:
                print(json.dumps({"status": "W24_EXACT_STOP", "optimizer_steps": global_step}))
                return
            reports.append(
                {
                    "phase": phase["name"],
                    "epoch": epoch,
                    "sample_order_sha256": order_sha,
                    "phase_audit": phase_audit,
                    "mean_losses": {
                        name: float(np.mean([row[name] for row in epoch_losses]))
                        for name in epoch_losses[0]
                    },
                }
            )
            resume_state = None
            completed = global_step >= total_registered_steps

    evaluation = evaluate_model(
        model,
        samples["development"],
        metadata["development"],
        vocabulary,
        device,
        batch_size=int(protocol["evaluation"]["batch_size"]),
        max_new_tokens=int(
            protocol["evaluation"][
                "smoke_max_new_tokens" if args.mode == "smoke" else "max_new_tokens"
            ]
        ),
    )
    gates = protocol["evaluation"]["routing_gates"]
    routing = evaluation["routing"]
    checks = {
        "all_tasks_train": train_coverage["task_ids"] == expected_tasks,
        "all_tasks_development": development_coverage["task_ids"] == expected_tasks,
        "all_modalities_train": len(train_coverage["modality_ids"]) >= 3,
        "all_modalities_development": len(development_coverage["modality_ids"]) >= 3,
        "finite_training": bool(
            np.isfinite(
                [value for report in reports for value in report["mean_losses"].values()]
            ).all()
        ),
        "nonempty_generation": evaluation["nonempty_rate"] == 1.0,
        "minimum_expert_load": routing["minimum_load"] >= float(gates["minimum_load"]),
        "maximum_expert_load": routing["maximum_load"] <= float(gates["maximum_load"]),
        "load_cv": routing["load_cv"] <= float(gates["maximum_load_cv"]),
        "normalized_entropy": routing["normalized_entropy"]
        >= float(gates["minimum_normalized_entropy"]),
        "optimizer_budget_exact": global_step == total_registered_steps,
        "formal_test_forwards_zero": True,
    }
    checkpoint_path = args.output_dir / "checkpoint_development_only.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": protocol["scope"],
            "protocol_sha256": artifact_audit["protocol"]["sha256"],
            "model_state": changed_state(model, allowed_roles, maximum_top_count),
            "reports": reports,
        },
    )
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": (
            "W24_SMOKE_PASSED"
            if args.mode == "smoke" and all(checks.values())
            else "W24_DEVELOPMENT_COMPLETED"
            if args.mode == "development" and all(checks.values())
            else "W24_GATES_FAILED"
        ),
        "mode": args.mode,
        "artifact_audit": artifact_audit,
        "model_audit": model_audit,
        "train_coverage": train_coverage,
        "development_coverage": development_coverage,
        "reports": reports,
        "optimizer_steps": global_step,
        "resume_count": resume_count,
        "evaluation": evaluation,
        "checkpoint": {"path": str(checkpoint_path), "sha256": sha256_file(checkpoint_path)},
        "checks": checks,
        "policy_audit": {
            "optimizer_steps": global_step,
            "development_sample_count": len(samples["development"]),
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_selection_from_test": False,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": result["status"], "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
