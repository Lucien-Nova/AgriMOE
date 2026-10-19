#!/usr/bin/env python3
"""Frozen W35 Development-only error audit and paired cached-visual interventions."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import MethodType
from typing import Any

from scripts.evaluate_w35_label_blind_development import checked, inference_batch, sha256
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge

PARENT_SHA = "425597d178e876b3ecc0f0832255223f7ddf1e5e002f29147e1c10e08cb5c5b5"
GPU_UUID = "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82"
BASE = ROOT / "configs/formal_comparisons/stage3/w35_label_blind_development_v3.json"
SOURCE = ROOT / "outputs/w35_label_blind_development_20260906_v1"
ARMS = (
    "matched_full",
    "wrong_full",
    "matched_no_sparse",
    "matched_dense_bridge",
    "text_only_dense",
)


def load_source() -> tuple[dict[str, Any], list[dict], dict[str, dict], dict[str, dict]]:
    if sha256(BASE) != PARENT_SHA:
        raise ValueError("W35 frozen Development config changed")
    base = json.loads(BASE.read_text())
    from scripts.evaluate_w35_label_blind_development import validate_config

    validate_config(base)
    completion = json.loads((SOURCE / "completion.json").read_text())
    if (
        completion.get("sample_count") != 4867
        or completion.get("parameter_updates") != 0
        or completion.get("test_forwards") != 0
        or completion.get("result_sha256") != sha256(SOURCE / "result.json")
    ):
        raise ValueError("W35 Development completion does not bind baseline")
    result = json.loads((SOURCE / "result.json").read_text())
    if (
        result.get("sample_count") != 4867
        or result.get("identity", {}).get("checkpoint", {}).get("sha256")
        != "02d0297401f3a3a5158adcfd6ec81d89010b95aa60b2a6a0182d8e1469974b01"
        or result["policy_audit"]["w36_used"] is not False
    ):
        raise ValueError("Wrong frozen W35 model or Development cohort")
    rows = result["composite_predictions"]
    gen = {v["sample_id"]: v for v in read_jsonl(SOURCE / "generation.jsonl")}
    cand = {v["sample_id"]: v for v in read_jsonl(SOURCE / "candidates.jsonl")}
    if len(rows) != len(gen) or len(cand) != 1018 or len(set(v["sample_id"] for v in rows)) != 4867:
        raise ValueError("Incomplete W35 diagnostic sources")
    return base, rows, gen, cand


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def diagnostic_positions(rows: list[dict]) -> list[int]:
    """Select one fixed lexical-first ID in each dataset/task/mode stratum, blind to answers."""
    chosen: dict[tuple[str, str, str], int] = {}
    for pos, row in enumerate(rows):
        key = row["dataset"], row["task_category"], row["answer_mode"]
        old = chosen.get(key)
        if old is None or row["sample_id"] < rows[old]["sample_id"]:
            chosen[key] = pos
    if len(chosen) != 26:
        raise ValueError("Expected all 26 frozen Development mode strata")
    return [chosen[key] for key in sorted(chosen)]


def format_audit(rows: list[dict], gen: dict, cand: dict) -> dict[str, Any]:
    from agrimoe.evaluation.formal_vlm import parse_prediction
    from scripts.w35_development_decoder_revision import trim_dialogue_tail

    groups: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for row in rows:
        sid, mode = row["sample_id"], row["answer_mode"]
        c = groups[(row["dataset"], mode)]
        c["n"] += 1
        kwargs = {
            "answer_mode": mode,
            "valid_letters": row["valid_letters"],
            "options": row["options"],
        }
        ref = parse_prediction(row["reference"], **kwargs)
        pred = parse_prediction(row["prediction"], **kwargs)
        if pred == ref and bool(pred):
            c["correct"] += 1
            continue
        c["wrong"] += 1
        if mode == "generation":
            c["open_generation_unresolved"] += 1
            continue
        if not pred:
            c["parse_failure"] += 1
        if sid in cand:
            candidate = cand[sid]
            parsed = [parse_prediction(v, **kwargs) for v in candidate["train_candidates"]]
            if ref not in parsed:
                c["candidate_uncovered"] += 1
            else:
                c["candidate_covered_but_wrong"] += 1
                if parse_prediction(gen[sid]["prediction"], **kwargs) == ref:
                    c["candidate_override_harmed_correct_generation"] += 1
            continue
        raw = gen[sid]["prediction"]
        clean = trim_dialogue_tail(raw)
        if clean != raw.strip() and parse_prediction(clean, **kwargs) == ref:
            c["role_tail_correct_after_trim"] += 1
        elif not pred:
            c["unparsed_without_candidate"] += 1
        else:
            c["parsed_wrong_without_candidate"] += 1
    return {
        "groups": [
            dict(dataset=ds, answer_mode=mode, **counter)
            for (ds, mode), counter in sorted(groups.items())
        ],
        "classification_limit": (
            "Unresolved is not synonymous with visual error. Reference used offline only."
        ),
    }


def donor_indices(
    samples: list, group_ids: list[str | None], rows: list[dict], indices: list[int]
) -> dict[int, int]:
    """Select same dataset/task/mode and tensor layout, different image group, no label usage."""
    if len(samples) != len(group_ids) or len(samples) != len(rows):
        raise ValueError("Donor source rows are not aligned")
    donors: dict[int, int] = {}
    for idx in indices:
        target = samples[idx].stage2
        key = (rows[idx]["dataset"], rows[idx]["task_category"], rows[idx]["answer_mode"])
        alternatives = []
        for j, sample in enumerate(samples):
            other = sample.stage2
            if (
                j == idx
                or (rows[j]["dataset"], rows[j]["task_category"], rows[j]["answer_mode"]) != key
            ):
                continue
            if not group_ids[idx] or not group_ids[j] or group_ids[idx] == group_ids[j]:
                continue
            if (
                target.visual_tokens.shape != other.visual_tokens.shape
                or target.visual_tokens.dtype != other.visual_tokens.dtype
            ):
                continue
            if not (
                target.modality_ids.equal(other.modality_ids)
                and equal_optional(target.token_type_ids, other.token_type_ids)
                and equal_optional(target.token_wavelengths, other.token_wavelengths)
            ):
                continue
            if target.visual_tokens.equal(other.visual_tokens):
                continue
            alternatives.append(j)
        if alternatives:
            donors[idx] = min(alternatives, key=lambda j: rows[j]["sample_id"])
    return donors


def equal_optional(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    import torch

    # RGB wavelength metadata uses identical NaN sentinels; torch.equal(NaN, NaN)
    # is false even when the stored input layout is byte-identical.
    return a.contiguous().view(__import__("torch").uint8).equal(b.contiguous().view(torch.uint8))


@contextmanager
def dense_decoder(model):
    """Keep each trained dense FFN, bypass both specialist and decoder visual residual."""
    controller = model.moe_controller
    layers = model.language_model.get_base_model().model.layers
    originals = []
    if len(controller.layers) != len(controller.layer_indices):
        raise ValueError("MoE layer registry differs")
    try:
        for idx, moe in zip(controller.layer_indices, controller.layers):
            wrapper = layers[idx].mlp
            if getattr(wrapper, "base_ffn", None) is not moe or not hasattr(moe, "shared_expert"):
                raise ValueError(f"Unexpected W35 decoder wrapper at layer {idx}")
            originals.append((idx, wrapper))
            layers[idx].mlp = moe.shared_expert
        yield
    finally:
        for idx, wrapper in originals:
            layers[idx].mlp = wrapper


@contextmanager
def without_sparse_specialists(model):
    """Bypass only sparse dispatch, preserving decoder visual residual and dense FFN."""
    controller = model.moe_controller
    layers = model.language_model.get_base_model().model.layers
    originals = []
    try:
        for idx, moe in zip(controller.layer_indices, controller.layers):
            wrapper = layers[idx].mlp
            if getattr(wrapper, "base_ffn", None) is not moe:
                raise ValueError(f"Unexpected W35 decoder wrapper at layer {idx}")
            had_override = "forward" in moe.__dict__
            originals.append((moe, had_override, moe.__dict__.get("forward")))
            moe.forward = MethodType(lambda self, states: self.shared_expert(states), moe)
        yield
    finally:
        for moe, had_override, original in originals:
            if had_override:
                moe.forward = original
            else:
                del moe.forward


def gpu_run(base: dict, rows: list[dict], gen: dict, cand: dict, out: Path, *, limit: int) -> None:
    import os

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID:
        raise PermissionError("W35 diagnosis authorized on GPU5 UUID only")
    snapshot = checked(base["runtime_snapshot"])
    install_registered_bridge(snapshot)
    import random

    import numpy as np
    import torch

    from agrimoe.data import ConceptVocabulary, Stage2Collator
    from agrimoe.evaluation.formal_vlm import build_formal_prompt
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
    from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidates
    from scripts import evaluate_uft_r2s_w29_development_raw as raw
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35

    original = json.loads(checked(base["original_protocol"]).read_text())
    training_protocol = raw.w29.read_protocol(
        checked(original["artifacts"]["parent_training_protocol"])
    )
    training_audit = raw.verify_training_lineage(training_protocol)
    w24_protocol = json.loads(Path(training_audit["parents"]["w24_protocol"]["path"]).read_text())
    spectral = common.verify_spectral_sources(
        Path(training_audit["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, _ = common.load_development_data(w24_protocol, spectral)
    contracts, _ = common.resolve_contracts(
        samples, metadata, Path(training_audit["training_inputs"]["resolved_records_index"]["path"])
    )
    if len(samples) != len(rows) or any(
        s.stage2.sample_id != r["sample_id"] for s, r in zip(samples, rows)
    ):
        raise ValueError("Frozen Development sample identity drift")
    candidate_audit = json.loads(
        Path(training_audit["parents"]["train_only_candidate_audit"]["path"]).read_text()
    )
    groups = candidates.eligible_candidate_groups(candidate_audit)
    indices = diagnostic_positions(rows)[:limit]
    resolved_index = json.loads(
        Path(training_audit["training_inputs"]["resolved_records_index"]["path"]).read_text()
    )
    record_path = ROOT / resolved_index["partitions"]["development"]["path"]
    if sha256(record_path) != resolved_index["partitions"]["development"]["sha256"]:
        raise ValueError("Source-resolved Development records drifted")
    groups_by_id = {r["sample_id"]: r.get("pair_id") for r in read_jsonl(record_path)}
    group_ids = [
        groups_by_id.get(row["sample_id"]) or sample.stage2.pair_id
        for row, sample in zip(rows, samples)
    ]
    donors = donor_indices(samples, group_ids, rows, indices)
    prompts = [
        build_formal_prompt(
            contracts[i].question,
            answer_mode=contracts[i].answer_mode,
            options=contracts[i].options,
            valid_letters=contracts[i].valid_letters,
        )
        for i in indices
    ]
    import hashlib

    for idx, prompt in zip(indices, prompts):
        if hashlib.sha256(prompt.user.encode()).hexdigest() != rows[idx]["prompt_sha256"]:
            raise ValueError("Frozen prompt contract drift")
    random.seed(base["seed"])
    np.random.seed(base["seed"])
    torch.manual_seed(base["seed"])
    device = torch.device("cuda:0")
    vocabulary = ConceptVocabulary.load(
        Path(training_audit["training_inputs"]["concept_vocabulary"]["path"])
    )
    model, model_audit = w35.build_frozen_w35(
        training_protocol,
        training_audit,
        original["artifacts"]["w35_checkpoint"],
        original["artifacts"]["w35_training_protocol"]["sha256"],
        device,
    )
    model.requires_grad_(False).eval()
    param_versions = {name: value._version for name, value in model.named_parameters()}
    collator = Stage2Collator(vocabulary)
    out.mkdir(parents=True, exist_ok=False)
    (out / "gpu_model_audit.json").write_text(json.dumps(model_audit, indent=2) + "\n")
    (out / "cohort.json").write_text(
        json.dumps(
            [
                {
                    "sample_id": rows[i]["sample_id"],
                    "donor_sample_id": rows[donors[i]]["sample_id"] if i in donors else None,
                    "dataset": rows[i]["dataset"],
                    "task": rows[i]["task_category"],
                    "mode": rows[i]["answer_mode"],
                }
                for i in indices
            ],
            indent=2,
        )
        + "\n"
    )
    output = out / "interventions.jsonl"
    for k, (i, prompt) in enumerate(zip(indices, prompts)):
        row = rows[i]
        is_candidate = row["sample_id"] in cand
        values = tuple(cand[row["sample_id"]]["train_candidates"]) if is_candidate else ()
        group = candidates.group_key(row["dataset"], row["task_id"], row["answer_mode"])
        if is_candidate and group not in groups:
            raise ValueError("Candidate set not Train-only registered")
        if (
            is_candidate
            and tuple(str(v["answer"]) for v in groups[group]["train_candidates"]) != values
        ):
            raise ValueError("Candidate surface differs from frozen registration")
        for arm in ARMS:
            if arm == "wrong_full" and i not in donors:
                continue
            sample = samples[i]
            if arm == "wrong_full":
                sample = replace(
                    sample,
                    stage2=replace(
                        sample.stage2, visual_tokens=samples[donors[i]].stage2.visual_tokens
                    ),
                )
            batch = inference_batch(sample, prompt, collator).to(device)
            if any(batch.answers) or batch.stage2.concept_mask.any():
                raise ValueError("Reference or ground-truth concepts reached model")
            from contextlib import ExitStack

            with ExitStack() as stack:
                if arm in ("text_only_dense", "matched_dense_bridge"):
                    stack.enter_context(dense_decoder(model))
                if arm == "matched_no_sparse":
                    stack.enter_context(without_sparse_specialists(model))
                if arm == "text_only_dense":
                    stack.enter_context(model.without_visual_prefix())
                if is_candidate:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        scores = model.score_candidate_answers(batch, (values,))[0]
                    prediction = candidates.choice_v6.select_candidate(values, scores)
                else:
                    scores = None
                    prediction = model.generate(batch, max_new_tokens=prompt.max_new_tokens)[0]
            if arm == "matched_full" and prediction != row["prediction"]:
                raise RuntimeError(
                    f"W35 replay mismatch on {row['sample_id']}: "
                    f"{prediction!r} != {row['prediction']!r}"
                )
            with output.open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "sample_id": row["sample_id"],
                            "arm": arm,
                            "prediction": prediction,
                            "candidate_scores": scores,
                            "donor_sample_id": rows[donors[i]]["sample_id"]
                            if arm == "wrong_full"
                            else None,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            print(f"W35_DIAG {k + 1}/{len(indices)} {arm} {row['sample_id']}", flush=True)
    if param_versions != {name: value._version for name, value in model.named_parameters()}:
        raise RuntimeError("Frozen W35 parameter changed during diagnosis")
    if any(value.requires_grad for value in model.parameters()):
        raise RuntimeError("W35 diagnosis exposed trainable parameters")
    (out / "gpu_completion.json").write_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "cohort_size": len(indices),
                "rows": len(read_jsonl(output)),
                "parameter_updates": 0,
                "test_forwards": 0,
                "predictions_sha256": sha256(output),
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "gpu", "finalize"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=26)
    args = parser.parse_args()
    if not 1 <= args.limit <= 26:
        raise ValueError("limit must be 1..26")
    out = args.output.resolve()
    if ROOT not in out.parents:
        raise ValueError("output must remain under project root")
    base, rows, gen, cand = load_source()
    if args.mode == "offline":
        out.mkdir(parents=True, exist_ok=True)
        path = out / "offline_audit.json"
        if path.exists():
            raise FileExistsError(path)
        path.write_text(
            json.dumps(format_audit(rows, gen, cand), indent=2, ensure_ascii=False) + "\n"
        )
        print(f"OFFLINE_AUDIT {path}", flush=True)
    elif args.mode == "gpu":
        gpu_run(base, rows, gen, cand, out, limit=args.limit)
    else:
        finalize(rows, out)


def finalize(rows: list[dict], out: Path) -> None:
    from agrimoe.evaluation.formal_vlm import parse_prediction, token_f1

    source = json.loads((out / "gpu_completion.json").read_text())
    raw = out / "interventions.jsonl"
    if source.get("status") != "COMPLETED" or source.get("predictions_sha256") != sha256(raw):
        raise ValueError("GPU completion/hash barrier not passed")
    by_id = {r["sample_id"]: r for r in rows}
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in read_jsonl(raw):
        b = by_id[r["sample_id"]]
        mode = b["answer_mode"]
        if mode == "generation":
            score = token_f1(r["prediction"], b["reference"])
        else:
            kwargs = {
                "answer_mode": mode,
                "valid_letters": b["valid_letters"],
                "options": b["options"],
            }
            p = parse_prediction(r["prediction"], **kwargs)
            ref = parse_prediction(b["reference"], **kwargs)
            score = float(bool(p) and p == ref)
        groups[(r["arm"], mode)].append(
            {"score": score, "prediction": r["prediction"], "sid": r["sample_id"]}
        )
    report = {
        "status": "EXPLORATORY_W35_DEVELOPMENT_DIAGNOSIS",
        "cohort_size": source["cohort_size"],
        "groups": [
            {
                "arm": arm,
                "mode": mode,
                "n": len(items),
                "mean_primary": sum(v["score"] for v in items) / len(items),
            }
            for (arm, mode), items in sorted(groups.items())
        ],
        "prediction_changed": {},
        "limitations": [
            "Small fixed Development cohort, not a new independent Test.",
            "Wrong visual swaps frozen cached tokens, not raw image re-encoding.",
            "Dense bridge retains W35 LoRA; it bypasses both visual residual and sparse experts.",
            "No-sparse preserves W35 visual prefix and decoder visual residual.",
            "Text only: no visual/entity prefix; wrapped FFNs use original dense. "
            "Stage2 still computes, but does not enter language.",
            "Unresolved errors are not proven visual errors.",
        ],
    }
    for a in ARMS[1:]:
        compare = {v["sid"]: v for (arm, m), items in groups.items() if arm == a for v in items}
        match = {
            v["sid"]: v
            for (arm, m), items in groups.items()
            if arm == "matched_full"
            for v in items
        }
        shared = set(match) & set(compare)
        report["prediction_changed"][a] = {
            "changed": sum(match[s]["prediction"] != compare[s]["prediction"] for s in shared),
            "n": len(shared),
            "mean_primary_delta_vs_match": sum(
                compare[s]["score"] - match[s]["score"] for s in shared
            )
            / len(shared)
            if shared
            else None,
        }
    path = out / "diagnosis.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
