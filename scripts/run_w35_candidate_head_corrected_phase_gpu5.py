#!/usr/bin/env python3
"""One-use corrected-image-control phase for the registered frozen W35 head pilot."""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from scripts import run_w35_candidate_head_pilot_gpu5 as base

ROOT = base.ROOT
REQUIRED_CACHE_FILES = {
    "fit_features.pt",
    "validation_features.pt",
    "smoke_features.pt",
    "generation_replay_features.pt",
    "parent_validation_predictions.json",
    "generation_replay.json",
    "smoke_report.json",
    "model_audit.json",
}


def exclusive(path: Path, payload: dict) -> None:
    with path.open("x") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def verify_cache(source: Path, config: dict) -> dict:
    marker = source / "cache_completion.json"
    completion = json.loads(marker.read_text())
    if completion.get("status") != "FROZEN_FEATURES_AND_BASELINE_SEALED":
        raise ValueError("Feature cache is not complete")
    if completion.get("split_manifest_sha256") != config["split_manifest"]["sha256"]:
        raise ValueError("Feature cache split identity changed")
    if set(completion.get("files", {})) != REQUIRED_CACHE_FILES:
        raise ValueError("Feature cache file set is incomplete or unexpected")
    for name, sha in completion["files"].items():
        if base.digest(source / name) != sha:
            raise ValueError(f"Cache changed: {name}")
    if (source / "pilot_report.json").exists() or (
        source / "validation_prediction_completion.json"
    ).exists():
        raise PermissionError("v1 validation already consumed; cannot repair this fold")
    return completion


def corrected_control(config: dict, out: Path):
    import torch

    from scripts.evaluate_w35_label_blind_development import checked as frozen_checked
    from scripts.w35_frozen_runtime import install_registered_bridge

    base.require_gpu(config)
    old_config = json.loads(base.checked(config["feature_config"]).read_text())
    source = ROOT / config["feature_output"]
    completion = verify_cache(source, old_config)
    if base.digest(source / "cache_completion.json") != config["source_cache_completion_sha256"]:
        raise ValueError("Source cache completion digest changed")
    exclusive(
        out / "control_started.json",
        {
            "config_sha256": config["config_sha256"],
            "cache_completion_sha256": base.digest(source / "cache_completion.json"),
            "validation_references_read": False,
        },
    )
    frozen = json.loads(base.checked(old_config["frozen_config"]).read_text())
    install_registered_bridge(frozen_checked(frozen["runtime_snapshot"]))
    from torch.utils.data import DataLoader

    from agrimoe.data import AgriculturalSemantics, ConceptVocabulary, Stage2Collator, Stage2Sample
    from scripts import evaluate_uft_r2s_w29_development_raw as raw
    from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
    from scripts.build_uft_r2s_factor_cache import (
        RGBRecordDataset,
        collate_rgb,
        load_final_visual_tokenizer,
    )

    rows = base.load_public(old_config, "validation")
    val = torch.load(source / "validation_features.pt", map_location="cpu", weights_only=False)
    if val["records"] != rows:
        raise ValueError("Frozen feature/public records differ")
    runtime = old_config["visual_runtime"]
    args = SimpleNamespace(
        stage1_checkpoint=base.checked(runtime["stage1_checkpoint"]),
        dofa_checkpoint=base.checked(runtime["dofa_checkpoint"]),
        dofa_source_root=Path(runtime["dofa_source_root"]),
        u2_checkpoint=base.checked(runtime["u2_checkpoint"]),
        r6_run_dir=base.checked(runtime["r6_run_config"]).parent,
    )
    device = torch.device("cuda:0")
    visual, adapter, _ = load_final_visual_tokenizer(args, device)
    tasks = (
        "visual description",
        "plant identification",
        "health assessment",
        "disease identification",
        "visual symptom analysis",
        "diagnostic reasoning",
    )
    stages = []
    with torch.inference_mode():
        loader = DataLoader(
            RGBRecordDataset(rows),
            batch_size=4,
            shuffle=False,
            num_workers=2,
            collate_fn=collate_rgb,
        )
        for ids, batch in loader:
            v = visual(batch.to(device))
            tokens = adapter(v.tokens, v.mask & (v.modality_ids == 0))
            for j, i in enumerate(ids):
                row = rows[i]
                valid = v.mask[j]
                stages.append(
                    Stage2Sample(
                        sample_id=row["sample_id"],
                        visual_tokens=tokens[j][valid].float().cpu(),
                        modality_ids=v.modality_ids[j][valid].cpu(),
                        semantics=AgriculturalSemantics(
                            task_id=row["task_id"], task_description=tasks[row["task_id"]]
                        ),
                        text_embedding=val["question"][i],
                        pair_id=row["pair_id"],
                        token_type_ids=v.token_type_ids[j][valid].cpu(),
                        token_wavelengths=v.wavelengths[j][valid].cpu(),
                    )
                )
    del visual, adapter, v, tokens
    gc.collect()
    torch.cuda.empty_cache()
    original = json.loads(frozen_checked(frozen["original_protocol"]).read_text())
    protocol = raw.w29.read_protocol(
        frozen_checked(original["artifacts"]["parent_training_protocol"])
    )
    lineage = raw.verify_training_lineage(protocol)
    vocab = ConceptVocabulary.load(Path(lineage["training_inputs"]["concept_vocabulary"]["path"]))
    model, _ = w35.build_frozen_w35(
        protocol,
        lineage,
        original["artifacts"]["w35_checkpoint"],
        original["artifacts"]["w35_training_protocol"]["sha256"],
        device,
    )
    model.requires_grad_(False).eval()
    versions = {name: p._version for name, p in model.named_parameters()}
    collator = Stage2Collator(vocab)
    # Baseline follows the registered composite policy. Both Plant short groups
    # are ineligible for the historical finite-candidate decoder and use generation.
    audit = json.loads(Path(lineage["parents"]["train_only_candidate_audit"]["path"]).read_text())
    entries = {g["key"]: g for g in audit["candidate_audit"]["groups"]}
    for task in (1, 2):
        key = f"PlantExpertVQA::{task}::short"
        if entries[key]["eligible_for_candidate_decoding"] is not False:
            raise RuntimeError("Parent baseline must include eligible candidate decoding")
    write_policy = {
        "status": "REGISTERED_PARENT_GENERATION_FOR_THIS_COHORT",
        "task_ids": [1, 2],
        "historical_candidate_groups_ineligible": True,
        "new_candidate_inventory_changes_closed_set_interface": True,
        "not_a_pure_same_inventory_LM_vs_MLP_scoring_claim": True,
    }
    base.write_json(out / "parent_decoder_policy.json", write_policy)
    donors = []
    for i, row in enumerate(rows):
        group = [
            j for j, other in enumerate(rows) if other["source_category"] == row["source_category"]
        ]
        donor = group[(group.index(i) + 1) % len(group)]
        if rows[donor]["image_sha256"] == row["image_sha256"]:
            raise ValueError("Wrong donor has recipient image content")
        donors.append(donor)
    wrong_stages = [
        replace(
            stages[d],
            sample_id=stages[i].sample_id,
            semantics=stages[i].semantics,
            text_embedding=stages[i].text_embedding,
            pair_id=stages[i].pair_id,
        )
        for i, d in enumerate(donors)
    ]
    wrong = []
    replay_max_abs = 0.0
    token_boundaries = []
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            for arm, selected in [("matched", stages), ("wrong", wrong_stages)]:
                b = collator(selected[start : start + 16]).to(device)
                if b.concept_mask.any():
                    raise RuntimeError("Concept entered corrected control")
                p = model.stage2_model(b)["predictions"]
                for j in range(len(b.task_ids)):
                    raw_tokens = b.visual_tokens[j][b.visual_mask[j]]
                    query_tokens = p["projected_queries"][j][p["query_mask"][j]]
                    tokens = torch.cat((raw_tokens, query_tokens), dim=0).half().cpu()
                    i = start + j
                    if arm == "matched":
                        torch.testing.assert_close(tokens, val["visual"][i], rtol=0.002, atol=0.002)
                        replay_max_abs = max(
                            replay_max_abs,
                            float((tokens.float() - val["visual"][i].float()).abs().max()),
                        )
                        token_boundaries.append(
                            {"raw_tokens": len(raw_tokens), "query_tokens": len(query_tokens)}
                        )
                    else:
                        if not torch.equal(b.text_embeddings[j].cpu(), val["question"][i]):
                            raise RuntimeError("Recipient question changed in wrong-image arm")
                        wrong.append(tokens)
            base.status(
                out,
                "CORRECTED_QUERY_CONTROL",
                completed=min(start + 16, len(rows)),
                total=len(rows),
            )
    if versions != {name: p._version for name, p in model.named_parameters()}:
        raise RuntimeError("Parent changed during corrected control")
    torch.save(
        {
            "records": rows,
            "visual": wrong,
            "donor_indices": donors,
            "recipient_question_embeddings_preserved": True,
        },
        out / "corrected_wrong_features.pt",
    )
    base.write_json(
        out / "control_audit.json",
        {
            "status": "RECIPIENT_QUESTION_DONOR_IMAGE_CONTROL_PASS",
            "matched_max_abs_replay_delta": replay_max_abs,
            "token_family_boundaries": token_boundaries,
            "donor_sample_ids": [rows[d]["sample_id"] for d in donors],
            "query_is_recomputed_with_recipient_question": True,
            "validation_references_read": False,
            "parent_parameter_updates": 0,
        },
    )
    for name in REQUIRED_CACHE_FILES:
        (out / name).symlink_to((source / name).resolve())
    # Seal the copied cache metadata after checking its exact file set and hashes.
    base.write_json(out / "cache_completion.json", completion)
    base.write_json(
        out / "control_completion.json",
        {
            "status": "CORRECTED_CONTROL_SEALED",
            "control_sha256": base.digest(out / "corrected_wrong_features.pt"),
            "source_cache_completion_sha256": base.digest(source / "cache_completion.json"),
            "config_sha256": config["config_sha256"],
        },
    )


def train(config: dict, out: Path):
    import torch

    c = json.loads((out / "control_completion.json").read_text())
    if (
        c.get("status") != "CORRECTED_CONTROL_SEALED"
        or c.get("config_sha256") != config["config_sha256"]
    ):
        raise ValueError("Corrected control identity changed")
    if base.digest(out / "corrected_wrong_features.pt") != c["control_sha256"]:
        raise ValueError("Corrected control data changed")
    exclusive(out / "training_consumption_started.json", {"config_sha256": config["config_sha256"]})
    wrong = torch.load(out / "corrected_wrong_features.pt", map_location="cpu", weights_only=False)
    original_batch = base.head_batch
    original_refs = base.load_refs

    def corrected_batch(pack, indices, inventory, device, *, wrong=False):
        if wrong:
            if pack["records"] != wrong_cache["records"]:
                raise ValueError("Wrong control not aligned to recipient records")
            pack = {**pack, "visual": wrong_cache["visual"]}
        return original_batch(pack, indices, inventory, device, wrong=False)

    def sealed_references(conf, name):
        if name == "validation":
            marker = out / "validation_prediction_completion.json"
            seal = json.loads(marker.read_text())
            if seal.get("status") != "ALL_ARMS_SEALED_BEFORE_REFERENCE_READ":
                raise ValueError("Validation outputs not sealed")
            required = {
                "parent_validation_predictions.json",
                "question_only_validation_predictions.json",
                "question_visual_validation_predictions.json",
                "question_visual_wrong_image_validation_predictions.json",
            }
            if set(seal.get("sha256", {})) != required:
                raise ValueError("Prediction arms not complete")
            for filename, sha in seal["sha256"].items():
                if base.digest(out / filename) != sha:
                    raise ValueError("Sealed prediction changed")
            exclusive(
                out / "scoring_consumption_started.json", {"config_sha256": config["config_sha256"]}
            )
        return original_refs(conf, name)

    wrong_cache = wrong
    base.head_batch = corrected_batch
    base.load_refs = sealed_references
    base.train_heads(config, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("control", "train"), required=True)
    args = parser.parse_args()
    if base.digest(args.config) != args.sha256:
        raise ValueError("Corrected phase config changed")
    config = json.loads(args.config.read_text())
    config["config_sha256"] = args.sha256
    if (
        config.get("status") != "W35_CANDIDATE_HEAD_CORRECTED_PHASE_REGISTERED"
        or config.get("test_allowed") is not False
    ):
        raise PermissionError("Wrong corrected phase boundary")
    for spec in config["implementation"]:
        base.checked(spec)
    from scripts.w35_runtime_integrity import verify_runtime_manifest

    verify_runtime_manifest(config["runtime_dependencies"])
    out = ROOT / config["output"]
    if args.mode == "control":
        out.mkdir(parents=True, exist_ok=False)
        corrected_control(config, out)
    else:
        train(config, out)


if __name__ == "__main__":
    main()
