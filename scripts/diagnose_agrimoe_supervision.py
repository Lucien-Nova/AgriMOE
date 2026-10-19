#!/usr/bin/env python3
"""Stage-1 supervised overfit probe (prepare or run).

The script deliberately has no implicit paths: every input artifact is registered as
``{"path": ..., "sha256": ...}`` in the config.  ``run`` is never a data selector.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import torch

ROOT = Path(__file__).resolve().parents[1]

class GateFailure(RuntimeError):
    """Registered scientific negative result; caller exits successfully after logging."""


def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def normalized_uuid(value: Any) -> str:
    from scripts.tune_agrimoe_public_routes_dev import normalize_gpu_uuid
    return normalize_gpu_uuid(value)

DATASETS = ("CDDM", "PlantExpertVQA")
VALID_TASKS = frozenset(range(6))
GPU_UUID_RE = re.compile(r"^GPU-[0-9a-fA-F-]{36}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def verify_science_registration(config: dict[str, Any]) -> None:
    registration = config.get("science_registration")
    if not isinstance(registration, dict) or set(registration) != {"path", "sha256"}:
        raise ValueError("science_registration path/sha256 is required")
    path = Path(registration["path"])
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file() or sha256_file(path) != registration["sha256"]:
        raise ValueError("science_registration SHA-256 mismatch")


def _spec(value: Any, name: str) -> tuple[Path, str]:
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise ValueError(f"{name} must be an exact path/sha256 artifact spec")
    path = Path(value["path"])
    if not path.is_absolute():
        path = ROOT / path
    digest = value["sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"{name}.sha256 must be lowercase SHA-256")
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256_file(path) != digest:
        raise ValueError(f"{name} SHA-256 mismatch: {path}")
    return path, digest


def validate_config(config: dict[str, Any], *, mode: str) -> dict[str, Any]:
    required = {"schema", "seed", "science_registration", "inputs", "qwen_model", "selection", "training",
                "evaluation", "output_dir"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"config missing {sorted(missing)}")
    verify_science_registration(config)
    if config["schema"] != "agrimoe.stage1_supervision.v1":
        raise ValueError("unsupported schema")
    if not isinstance(config["seed"], int):
        raise ValueError("seed must be an integer")
    inputs = config["inputs"]
    expected = {"cache", "parent", "run_config", "vocabulary", "query_config", "moe_config"}
    if set(inputs) != expected:
        raise ValueError(f"inputs must contain exactly {sorted(expected)}")
    for name, value in inputs.items():
        _spec(value, f"inputs.{name}")
    qwen = Path(config["qwen_model"])
    if not qwen.is_absolute() or not qwen.exists():
        raise ValueError("qwen_model must be an existing absolute path")
    selection = config["selection"]
    if set(selection) != {"per_dataset", "answer_tokens", "seed"}:
        raise ValueError("selection requires per_dataset, answer_tokens, seed")
    if selection["per_dataset"] != {"CDDM": 16, "PlantExpertVQA": 16}:
        raise ValueError("selection must request CDDM/PlantExpertVQA 16 each")
    if selection["answer_tokens"] != 48 or not isinstance(selection["seed"], int):
        raise ValueError("selection answer_tokens must be 48 and seed integer")
    training = config["training"]
    for key in ("updates", "micro_batch", "accumulation", "learning_rates", "auxiliary_weight", "router_noise"):
        if key not in training:
            raise ValueError(f"training missing {key}")
    if training["updates"] != 64 or training["micro_batch"] != 2 or training["accumulation"] != 4:
        raise ValueError("fixed Stage-1 budget is 64 updates, micro_batch 2, accumulation 4")
    if set(training["learning_rates"]) != {"bridge", "lora", "moe"} or any(
        float(training["learning_rates"][x]) != 1e-4 for x in ("bridge", "lora", "moe")
    ):
        raise ValueError("all bridge/lora/moe learning rates must be 1e-4")
    if float(training["auxiliary_weight"]) != 0.0 or float(training["router_noise"]) != 0.0:
        raise ValueError("auxiliary_weight and router_noise must be zero")
    evaluation = config["evaluation"]
    if evaluation.get("max_new_tokens") != 96:
        raise ValueError("evaluation.max_new_tokens must be 96")
    thresholds = evaluation.get("thresholds", {})
    if thresholds.get("language_loss_relative_drop") != 0.5 or thresholds.get("final_micro_token_f1") != 0.8:
        raise ValueError("fixed Stage-1 thresholds are required")
    if mode == "run" and not Path(config["output_dir"]).is_absolute():
        raise ValueError("output_dir must be absolute for run")
    return config


def _field(sample: Any, name: str, default: Any = None) -> Any:
    if isinstance(sample, dict):
        return sample.get(name, default)
    return getattr(sample, name, default)


def _stage2(sample: Any) -> Any:
    return _field(sample, "stage2", sample)


def dataset_of(sample: Any) -> str:
    sid = str(_field(_stage2(sample), "sample_id", ""))
    if sid.startswith("cddm::") or sid.startswith("cddm-"):
        return "CDDM"
    if sid.startswith("plantexpertvqa::") or sid.startswith("plant-expert-"):
        return "PlantExpertVQA"
    value = _field(sample, "dataset", None)
    if value in DATASETS:
        return value
    raise ValueError(f"cannot identify formal dataset for {sid!r}")


def task_of(sample: Any) -> int | None:
    semantics = _field(_stage2(sample), "semantics", None)
    value = _field(sample, "task_id", _field(semantics, "task_id", None))
    return int(value) if value is not None else None


def pair_key(sample: Any) -> str | None:
    stage = _stage2(sample)
    pair = _field(stage, "pair_id", _field(sample, "pair_id", None))
    return None if pair is None else f"{dataset_of(sample)}::{pair}"


def _finite_visual(sample: Any) -> bool:
    visual = _field(_stage2(sample), "visual_tokens", None)
    return isinstance(visual, torch.Tensor) and visual.ndim == 2 and visual.numel() > 0 and bool(torch.isfinite(visual).all())


def _answer(sample: Any) -> str:
    value = _field(sample, "answer", "")
    return value if isinstance(value, str) else str(value)


def _question(sample: Any) -> str:
    value = _field(sample, "question", "")
    return value if isinstance(value, str) else str(value)


def select_samples(samples: Iterable[Any], *, seed: int, per_dataset: dict[str, int], answer_tokens: int,
                   tokenizer: Any = None) -> tuple[list[Any], dict[str, Any]]:
    """Select by dataset/task strata; short answers are a boolean priority, not a length sort."""
    buckets: dict[tuple[str, int], list[Any]] = defaultdict(list)
    rejected = defaultdict(int)
    for sample in samples:
        try:
            dataset, task, key = dataset_of(sample), task_of(sample), pair_key(sample)
        except (ValueError, TypeError):
            rejected["identity"] += 1; continue
        if task not in VALID_TASKS or key is None or not _question(sample).strip() or not _answer(sample).strip() or not _finite_visual(sample):
            rejected["invalid_contract"] += 1; continue
        length = len(tokenizer(_answer(sample), add_special_tokens=False)["input_ids"]) if tokenizer else len(_answer(sample).split())
        if length < 1 or length > answer_tokens:
            rejected["answer_tokens"] += 1; continue
        item = (seed, key, length, sample)
        buckets[(dataset, task)].append(item)
    selected: list[Any] = []
    seen: set[str] = set()
    audit: dict[str, Any] = {"rule": "stage1-supervision-stratified-short-v1", "rejected": dict(rejected), "strata": {}}
    for dataset in DATASETS:
        ordered: dict[int, list[tuple[Any, ...]]] = {}
        for (d, task), values in buckets.items():
            if d == dataset:
                ordered[task] = sorted(values, key=lambda x: hashlib.sha256(f"{seed}|{x[1]}".encode()).hexdigest())
        chosen: list[Any] = []
        chosen_by_task: dict[str, int] = defaultdict(int)
        task_order = sorted(ordered)
        while len(chosen) < per_dataset[dataset] and task_order:
            progressed = False
            for task in task_order:
                while ordered[task] and ordered[task][0][1] in seen:
                    ordered[task].pop(0)
                    rejected["duplicate_pair_id"] += 1
                if ordered[task]:
                    item = ordered[task].pop(0)
                    seen.add(item[1]); chosen.append(item[3]); chosen_by_task[str(task)] += 1; progressed = True
                    if len(chosen) == per_dataset[dataset]: break
            if not progressed: break
        selected.extend(chosen)
        audit["strata"][dataset] = dict(chosen_by_task)
        audit.setdefault("selected_by_dataset", {})[dataset] = len(chosen)
        audit.setdefault("available_by_task", {})[dataset] = {str(task): len(values) for (d, task), values in buckets.items() if d == dataset}
        audit.setdefault("short_priority_count", {})[dataset] = sum(len(_answer(s).split()) <= answer_tokens for s in chosen)
    if len(selected) != sum(per_dataset.values()):
        raise ValueError(f"selection capacity insufficient: selected {len(selected)}")
    if len({pair_key(x) for x in selected}) != len(selected):
        raise ValueError("selected pair_id is not unique after dataset namespacing")
    audit["selected_pair_ids"] = [pair_key(x) for x in selected]
    audit["selected_sample_ids"] = [str(_field(_stage2(x), "sample_id")) for x in selected]
    return selected, audit


def load_tokenizer(qwen_model: Path) -> Any:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(qwen_model), local_files_only=True, use_fast=True)
    return tokenizer


def _load_cache(path: Path) -> dict[str, Any]:
    from agrimoe.data.mmap_cache import load_private_mmap_cache
    cache = load_private_mmap_cache(path)
    if not isinstance(cache, dict) or "train" not in cache:
        raise ValueError("registered cache must contain train")
    return cache


def prepare(config: dict[str, Any]) -> Path:
    validate_config(config, mode="prepare")
    artifacts = {name: _spec(value, f"inputs.{name}")[0] for name, value in config["inputs"].items()}
    tokenizer = load_tokenizer(Path(config["qwen_model"]))
    samples, audit = select_samples(_load_cache(artifacts["cache"])["train"], seed=config["selection"]["seed"], per_dataset=config["selection"]["per_dataset"], answer_tokens=48, tokenizer=tokenizer)
    out = Path(config["output_dir"]); out.mkdir(parents=True, exist_ok=False)
    torch.save(samples, out / "selection_pack.pt")
    pack_sha = sha256_file(out / "selection_pack.pt")
    config_sha = hashlib.sha256(canonical_json(config)).hexdigest()
    (out / "prepare_manifest.json").write_text(json.dumps({"config_sha256": config_sha, "pack_sha256": pack_sha}, indent=2) + "\n")
    (out / "selection.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    hashes = {name: _spec(value, f"inputs.{name}")[1] for name, value in config["inputs"].items()}
    (out / "input_hash.json").write_text(json.dumps(hashes, indent=2) + "\n")
    text_audit = {"tokenizer_load": "PASS", "device": "cpu", "max_answer_tokens": 256, "selected": len(samples), "contract": "question/answer tokenizer audit only; no model forward"}
    (out / "text_contract_audit.json").write_text(json.dumps(text_audit, indent=2) + "\n")
    return out


def gpu_guard(config: dict[str, Any]) -> None:
    gpu = config.get("gpu", {"index": 1})
    if gpu.get("index", 1) != 1:
        raise ValueError("Stage-1 is registered for GPU1 only")
    uuid = gpu.get("uuid")
    if not isinstance(uuid, str) or not GPU_UUID_RE.fullmatch(uuid):
        raise ValueError("gpu.uuid must be a full GPU UUID")
    query = ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"]
    rows = subprocess.check_output(query, text=True).splitlines()
    row = next((r for r in rows if r.split(",", 2)[1].strip() == uuid), None)
    if row is None or int(row.split(',', 2)[0].strip()) != 1 or int(row.split(",", 2)[2].strip()) < 30000:
        raise RuntimeError("specified GPU1 UUID is absent or below 30000 MiB free")
    if os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        raise ValueError('CUDA_VISIBLE_DEVICES must isolate the registered UUID')
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
    if any(line.strip() and line.split(",", 1)[0].strip() == uuid for line in apps.splitlines()):
        raise RuntimeError("specified GPU1 UUID has a compute application")
    torch.cuda.set_per_process_memory_fraction(float(gpu.get("memory_fraction", .70)), device=0)
    actual = normalized_uuid(torch.cuda.get_device_properties(0).uuid)
    if actual != uuid:
        raise RuntimeError(f"torch device UUID mismatch: expected {uuid}, observed {actual}")


def run(config: dict[str, Any]) -> Path:
    validate_config(config, mode="run")
    out = Path(config["output_dir"])
    if not out.is_dir() or not (out / "selection_pack.pt").is_file():
        raise FileNotFoundError("run requires an existing prepare output")
    if (out / 'run_started.json').exists():
        raise ValueError('refusing to rerun an already started training diagnostic')
    gpu_guard(config)
    manifest = json.loads((out / "prepare_manifest.json").read_text())
    if manifest["config_sha256"] != hashlib.sha256(canonical_json(config)).hexdigest():
        raise ValueError("execution config differs from prepare config")
    if manifest["pack_sha256"] != sha256_file(out / "selection_pack.pt"):
        raise ValueError("selection pack SHA-256 mismatch")
    from scripts.run_agrimoe_track_b import seed_everything
    seed_everything(config['seed'])
    from torch.utils.data import DataLoader
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss
    from scripts.run_agrimoe_track_b import build_model
    from scripts.tune_agrimoe_public_routes_dev import _load_parent_and_restore, _replace_route_config, parameter_groups, audited_step
    parent, _ = _spec(config["inputs"]["parent"], "inputs.parent")
    vocabulary = ConceptVocabulary.load(_spec(config["inputs"]["vocabulary"], "inputs.vocabulary")[0])
    args = argparse.Namespace(qwen_model=Path(config["qwen_model"]), query_config=_spec(config["inputs"]["query_config"], "inputs.query_config")[0], moe_config=_spec(config["inputs"]["moe_config"], "inputs.moe_config")[0])
    device = torch.device("cuda:0")
    model = build_model(args, vocabulary, device)
    model.auxiliary_weight = 0.0
    from scripts.agrimoe_development_repair import install_generation_repair
    install_generation_repair(model)
    payload = torch.load(parent, map_location="cpu", weights_only=False)
    names, checkpoint_names = _load_parent_and_restore(model, payload)
    _replace_route_config(model, public=False)
    groups, active = parameter_groups(model, names, "token_moe")
    for group in groups: group["lr"] = 1e-4
    optimizer = torch.optim.AdamW(groups, betas=(.9, .999), eps=1e-8, weight_decay=.01)
    atomic_write(out / 'run_started.json', json.dumps({'pid': os.getpid(), 'config_sha256': manifest['config_sha256'],
                 'gpu_uuid': config['gpu']['uuid'], 'fresh_optimizer_state_entries': len(optimizer.state),
                 'formal_test_forwards': 0, 'max_updates': 64, 'max_exposures': 512}, indent=2) + '\n')
    samples = torch.load(out / "selection_pack.pt", map_location="cpu", weights_only=False)
    loader = DataLoader(samples, batch_size=2, shuffle=False, collate_fn=VisionLanguageCollator(vocabulary))
    from agrimoe.trainers.vision_language_trainer import answer_token_f1, normalized_exact_match
    def evaluate() -> dict[str, Any]:
        model.eval(); losses = []; correct = 0; total = 0; predictions = []; references = []
        captured = {"correct": 0, "total": 0, 'label_contract_checks': 0}
        expected_answers = []
        def capture(_module, _inputs, output):
            logits = output.logits if hasattr(output, "logits") else (output[0] if isinstance(output, tuple) else None)
            labels = getattr(_module, "_agrimoe_labels", None)
            if logits is not None and labels is not None:
                shifted_logits, shifted_labels = logits[:, :-1].detach(), labels[:, 1:].detach()
                mask = shifted_labels.ne(-100); captured["correct"] += int(shifted_logits.argmax(-1).eq(shifted_labels).logical_and(mask).sum()); captured["total"] += int(mask.sum())
                del shifted_logits, shifted_labels, logits, labels
        def capture_labels(_module, _args, kwargs):
            _module._agrimoe_labels = kwargs.get("labels")
            labels = kwargs.get('labels')
            if labels is not None:
                for row, answer in zip(labels, expected_answers):
                    actual = row[row.ne(-100)].tolist()
                    expected = model.tokenizer.encode(answer, add_special_tokens=False) + [model.tokenizer.eos_token_id]
                    if actual != expected:
                        raise ValueError('decoder answer labels truncated or differ from registered supervision')
                    captured['label_contract_checks'] += 1
        prehook = model.language_model.register_forward_pre_hook(capture_labels, with_kwargs=True)
        hook = model.language_model.register_forward_hook(capture)
        with torch.no_grad():
            for batch in loader:
                expected_answers[:] = batch.answers
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    output = model(batch.to(device))
                losses.append(float(output['per_sample_language_loss'].mean().detach()))
                if hasattr(model, "generate"):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        generated = model.generate(batch.to(device), max_new_tokens=96)
                    predictions.extend(generated); references.extend(batch.answers)
        hook.remove(); prehook.remove(); correct, total = captured["correct"], captured["total"]
        result = {"language_loss": sum(losses) / len(losses), "teacherforced_token_accuracy": (correct / total if total else None), "teacherforced_token_accuracy_status": "actual_logits_labels" if total else "unsupported_no_logits_labels", "token_f1": sum(answer_token_f1(p, r) for p, r in zip(predictions, references)) / len(predictions) if predictions else None, "em": sum(normalized_exact_match(p, r) for p, r in zip(predictions, references)) / len(predictions) if predictions else None, "greedy_status": "actual_model_generate" if predictions else "unsupported",
                  'label_contract_checks': captured['label_contract_checks'], 'supervised_tokens': total,
                  'predictions': [{'sample_id': sample.stage2.sample_id, 'prediction': prediction, 'reference': reference}
                                  for sample, prediction, reference in zip(samples, predictions, references)]}
        model.train(); return result
    evaluation = {"initial": evaluate()}
    atomic_write(out / 'initial_evaluation.json', json.dumps(evaluation['initial'], indent=2) + '\n')
    print(json.dumps({'phase': 'INITIAL_EVALUATION_COMPLETE', 'language_loss': evaluation['initial']['language_loss'],
                      'token_f1': evaluation['initial']['token_f1'], 'label_contract_checks': evaluation['initial']['label_contract_checks']}), flush=True)
    model.train(); steps = []; iterator = iter(loader); optimizer.zero_grad(set_to_none=True)
    for update in range(1, 65):
        totals = {"objective_language_loss": 0., "stage2_loss": 0., "moe_loss": 0., "total_loss": 0.}
        for _ in range(4):
            batch = next(iterator, None)
            if batch is None: iterator = iter(loader); batch = next(iterator)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(batch.to(device))
                total, language = objective_aligned_loss(output, objective="sample-balanced", auxiliary_weight=0.)
            if not bool(torch.isfinite(total)):
                raise FloatingPointError('nonfinite optimization loss')
            (total / 4).backward()
            totals["objective_language_loss"] += float(language.detach()); totals["stage2_loss"] += float(output["stage2_loss"].detach()); totals["moe_loss"] += float(output["moe_loss"].detach()); totals["total_loss"] += float(total.detach())
        grad = audited_step(model, optimizer, active); optimizer.zero_grad(set_to_none=True)
        steps.append({"update": update, "exposures": update * 8, **{k: v / 4 for k, v in totals.items()}, "gradient": grad})
        atomic_write(out / "steps.json", json.dumps(steps, indent=2) + "\n")
        print(json.dumps(steps[-1], ensure_ascii=False), flush=True)
    trainable = {name: value.detach().cpu() for name, value in model.state_dict().items() if name in checkpoint_names}
    torch.save({"trainable_model": trainable, "checkpoint_names": sorted(checkpoint_names), "next_update": 65,
                'config_sha256': manifest['config_sha256']}, out / 'checkpoint_final.pt.tmp')
    (out / 'checkpoint_final.pt.tmp').replace(out / 'checkpoint_final.pt')
    evaluation["final"] = evaluate()
    evaluation["gate"] = {"language_loss_relative_drop": (evaluation["initial"]["language_loss"] - evaluation["final"]["language_loss"]) / max(evaluation["initial"]["language_loss"], 1e-12), "final_micro_token_f1": evaluation["final"]["token_f1"], "passed": evaluation["final"]["token_f1"] is not None and (evaluation["initial"]["language_loss"] - evaluation["final"]["language_loss"]) / max(evaluation["initial"]["language_loss"], 1e-12) >= .5 and evaluation["final"]["token_f1"] >= .8}
    (out / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n")
    (out / "steps.json").write_text(json.dumps(steps, indent=2) + "\n")
    atomic_write(out / 'completion.json', json.dumps({'status': 'SUPERVISION_DIAGNOSTIC_COMPLETE', 'updates': len(steps),
                 'exposures': len(steps) * 8, 'gate_passed': evaluation['gate']['passed'],
                 'checkpoint_sha256': sha256_file(out / 'checkpoint_final.pt'), 'formal_test_forwards': 0,
                 'additional_training_authorized': False}, indent=2) + '\n')
    if not evaluation["gate"]["passed"]:
        raise GateFailure("bounded-fit gate failed; artifacts recorded and no automatic retraining")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    try:
        if args.mode == "prepare":
            prepare(config)
        else:
            run(config)
    except GateFailure as exc:
        print(str(exc), flush=True)
        return 0
    except Exception as exc:
        out = Path(config.get("output_dir", "."))
        if out.is_dir():
            completed = 0
            steps_path = out / "steps.json"
            if steps_path.is_file():
                try: completed = len(json.loads(steps_path.read_text()))
                except (ValueError, OSError): pass
            atomic_write(out / "failure.json", json.dumps({"status": "ENGINEERING_FAILURE", "completed_updates": completed, "error": repr(exc)}, indent=2) + "\n")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
