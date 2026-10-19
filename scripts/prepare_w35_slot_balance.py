"""Rebind an audited Train pack for a single-variable choice-slot balance experiment."""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.evaluate_w35_label_blind_development import checked, sha256, write_json
from scripts.w35_frozen_runtime import ROOT, install_registered_bridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if sha256(args.config) != args.sha256:
        raise ValueError("Slot-balance registration drift")
    c = json.loads(args.config.read_text())
    if (c["status"] != "TRAIN_SLOT_BALANCE_CONTROLLED_REGISTERED"
            or c["source_partition"] != "train" or c["test_allowed"] is not False
            or c["arms"] != ["format_identity", "format_slot_balanced"]):
        raise PermissionError("Wrong slot-balance experiment contract")
    for entry in c["implementation"] + c["tokenizer_artifacts"]:
        checked(entry)
    parent = json.loads(checked(c["controlled_parent_config"]).read_text())
    for entry in parent["implementation"]:
        checked(entry)
    audit_path = checked(c["parent_audit"])
    audit = json.loads(audit_path.read_text())
    pack_path = checked({"path": str(audit_path.parent / "small_train_pack.pt"),
                         "sha256": audit["small_pack_sha256"]})
    frozen = json.loads(checked(c["frozen_config"]).read_text())
    install_registered_bridge(checked(frozen["runtime_snapshot"]))
    import torch

    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from scripts.train_uft_r2s_w29_unified_batch1 import group_identity
    from scripts.w35_choice_permutation import cyclic_choice_record
    from scripts.w35_controlled_alignment import coverage_order

    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    if pack["config_sha256"] != c["controlled_parent_config"]["sha256"]:
        raise ValueError("Parent payload registration drift")
    context = pack["context"]
    checked(context["original"]["artifacts"]["w35_checkpoint"])
    source = pack["arms"]["format_aligned"]
    fit = list(source["fit"])
    keys = [f"{r['metadata']['dataset']}::{r['metadata']['task_category']}::"
            f"{r['sample'].answer_mode}" for r in fit]
    order = coverage_order(keys, c["seed"])
    positions = Counter()
    changes = []
    for index in order:
        r = fit[index]
        s = r["sample"]
        if s.answer_mode != "choice":
            continue
        key = keys[index]
        desired = positions[key] % len(s.valid_letters)
        positions[key] += 1
        old = s.valid_letters.index(s.answer)
        updated, transform = cyclic_choice_record(r, old - desired)
        if updated["sample"].stage2 is not s.stage2:
            raise ValueError("Train image changed")
        fit[index] = updated
        changes.append({"sample_id": s.stage2.sample_id, "bucket": key,
                        "old_answer": s.answer, "new_answer": updated["sample"].answer,
                        **transform})
    if len(changes) != 20:
        raise ValueError("Registered choice augmentation count differs")
    by_id = {r["sample"].stage2.sample_id: r for r in fit}
    if len(by_id) != len(fit):
        raise ValueError("Duplicate source fit IDs")
    balanced = {"fit": fit, "monitor": source["monitor"],
                "fit_probe": [by_id[r["sample"].stage2.sample_id] for r in source["fit_probe"]]}
    counts = {"before": defaultdict(Counter), "after": defaultdict(Counter)}
    for label, records in [("before", source["fit"]), ("after", fit)]:
        for r in records:
            if r["sample"].answer_mode == "choice":
                counts[label][str(r["metadata"]["task_id"])][r["sample"].answer] += 1
    for group in counts["after"].values():
        if set(group) != {"A", "B", "C", "D"} or len(set(group.values())) != 1:
            raise ValueError("Train choice slots are not exactly balanced within task")
    collator = VisionLanguageCollator(ConceptVocabulary.load(
        Path(context["training_audit"]["training_inputs"]["concept_vocabulary"]["path"])
    ))
    for r in fit:
        batch = collator([r["sample"]])
        if batch.answer_modes != (r["sample"].answer_mode,) or batch.stage2.concept_mask.any():
            raise ValueError("Mode or label-blind concept contract changed")
    fit_groups = {group_identity(r["sample"]) for r in fit}
    monitor_groups = {group_identity(r["sample"]) for r in source["monitor"]}
    if fit_groups & monitor_groups:
        raise ValueError("Historical Train grouped boundary overlap")
    out = ROOT / c["audit_output"]
    out.mkdir(parents=True, exist_ok=False)
    torch.save({"context": context, "config_sha256": args.sha256,
                "arms": {"format_identity": source, "format_slot_balanced": balanced}},
               out / "small_train_pack.pt")
    report = copy.deepcopy(audit)
    report.update(
        status="SLOT_BALANCE_CPU_AUDIT_PASS", config_sha256=args.sha256,
        small_pack_sha256=sha256(out / "small_train_pack.pt"),
        source_audit=c["parent_audit"],
        source_fit_answer_support=audit["fit_answer_support"],
        slot_balance={"choice_counts": counts, "transforms": changes,
                      "monitor_unchanged_same_source_objects": True,
                      "nonchoice_records_unchanged_same_source_objects": True,
                      "sample_order_and_visual_identity_unchanged": True,
                      "group_overlap": 0},
    )
    # Retain original target support under an explicitly source-qualified name.
    report.pop("fit_answer_support")
    report["source_full_train_counts"] = report.pop("counts")
    report["source_native_prefix_truncations"] = report.pop("selected_native_prefix_truncations")
    report["source_length_policy_note"] = (
        "Only single-letter choice targets and their option positions change; "
        "generation prefix limits and all non-choice targets are unchanged."
    )
    write_json(out / "audit.json", report)
    write_json(out / "state.json", {"phase": "CPU_PREFLIGHT_PASS",
                                   "config_sha256": args.sha256,
                                   "audit_sha256": sha256(out / "audit.json")})
    print(json.dumps({"status": report["status"], "fit": len(fit),
                      "monitor": len(source["monitor"]), "choice_counts": counts,
                      "pack_sha256": report["small_pack_sha256"]}), flush=True)


if __name__ == "__main__":
    main()
