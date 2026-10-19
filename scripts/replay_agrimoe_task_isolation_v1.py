"""CPU replay of public-task adapter isolation; not fresh model inference."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from scripts import audit_agrimoe_visual_margin_v1 as audit
from scripts.agrimoe_task_adapter_bank_v1 import bank_for_task

ROOT = Path(__file__).resolve().parents[1]
RULE = {"parent_task_ids": [1], "other_tasks": "adapted", "uses_reference": False,
        "selection_scope": "posthoc_consumed_development", "new_model_inference": False}


def write_new(path: Path, value: object) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def task_id(task: str) -> int:
    if not isinstance(task, str):
        raise ValueError("public dataset::taskN required")
    matched = re.fullmatch(r"[^:]+::task([0-5])", task)
    if matched is None:
        raise ValueError("public dataset::taskN required")
    return int(matched.group(1))


def route_predictions(parent: dict, adapted: dict) -> tuple[dict, list[dict]]:
    for payload in (parent, adapted):
        rows = payload.get("rows")
        if payload.get("status") != "SEALED" or not isinstance(rows, list) or not rows:
            raise ValueError("nonempty SEALED raw predictions required")
        ids = [row["sample_id"] for row in rows]
        if len(ids) != len(set(ids)) or audit.id_hash(ids) != payload.get("ordered_id_hash"):
            raise ValueError("raw prediction identity differs")
        if any(set(row) != {"sample_id", "task", "prediction"} or
               not all(isinstance(value, str) for value in row.values()) for row in rows):
            raise ValueError("raw rows must contain only public metadata and predictions")
    if len(parent["rows"]) != len(adapted["rows"]):
        raise ValueError("row count differs")
    routed, provenance = [], []
    for parent_row, adapted_row in zip(parent["rows"], adapted["rows"]):
        if any(parent_row[key] != adapted_row[key] for key in ("sample_id", "task")):
            raise ValueError("ordered task/ID differs")
        selected = bank_for_task(task_id(parent_row["task"]))
        routed.append(dict(parent_row if selected == "parent" else adapted_row))
        provenance.append({"sample_id": parent_row["sample_id"], "task": parent_row["task"],
                           "bank": selected})
    return {"status": "SEALED", "ordered_id_hash": parent["ordered_id_hash"],
            "rows": routed}, provenance


def verify_source(config: dict) -> Path:
    source_dir = audit.resolve(config["source_dir"])
    manifest = audit.read_json(audit.checked(config["source_paper_manifest"]))
    covered = set()
    for spec in manifest["artifacts"]:
        covered.add(audit.checked(spec).resolve())
    for name in ("result.json", "completion_audit.json", "prediction_seal.json",
                 "parent_scored.json", "joint/scored.json", "visual_margin/scored.json"):
        audit.require((source_dir / name).resolve() in covered, "source evidence coverage missing")
    audit.require((source_dir / "exit_code.txt").read_text().strip() == "0", "source exit0 required")
    result = audit.read_json(source_dir / "result.json")
    completion = audit.read_json(source_dir / "completion_audit.json")
    audit.require(result["status"] == "COMPLETE" and completion["status"] == "AUDIT_PASS" and
                  completion["result_sha256"] == audit.sha256_file(source_dir / "result.json"),
                  "completed audited source required")
    seal = audit.read_json(source_dir / "prediction_seal.json")
    audit.require(seal["sealed_before_scoring"] is True and
                  completion["joint_seal_sha256"] == audit.sha256_file(source_dir / "prediction_seal.json"),
                  "audited joint seal required")
    for name, digest in seal["artifacts"].items():
        audit.checked({"path": str(source_dir / name), "sha256": digest})
    audit.require(config["banks"]["parent"] == completion["initial_checkpoint"] and
                  audit.checked(config["banks"]["adapted"]).resolve() ==
                  (source_dir / "visual_margin/checkpoint_final.pt").resolve() and
                  config["banks"]["adapted"]["sha256"] == seal["artifacts"]["visual_margin/checkpoint_final.pt"],
                  "bank checkpoints differ from replay sources")
    audit.checked(config["banks"]["parent"])
    return source_dir


def run(config_path: Path) -> dict:
    config = audit.read_json(config_path)
    audit.require(config["schema"] == "agrimoe.task_isolation.replay.v1" and config["rule"] == RULE,
                  "fixed replay rule required")
    for spec in config["code"].values():
        audit.checked(spec)
    source_dir = verify_source(config)
    out = audit.resolve(config["output_dir"])
    audit.require(not out.resolve().is_relative_to(source_dir.resolve()) and
                  not source_dir.resolve().is_relative_to(out.resolve()), "separate output required")
    out.mkdir(exist_ok=False)
    write_new(out / "registration.json", config)
    parent_raw = audit.read_json(source_dir / "parent_reference.json")
    joint_raw = audit.read_json(source_dir / "joint/predictions.json")
    adapted_raw = audit.read_json(source_dir / "visual_margin/predictions.json")
    routed, provenance = route_predictions(parent_raw, adapted_raw)
    route_predictions(parent_raw, joint_raw)
    write_new(out / "predictions.json", routed)
    write_new(out / "provenance.json", provenance)
    write_new(out / "prediction_seal.json", {
        "sealed_before_scoring": True, "prediction_origin": "historical_raw_prediction_replay",
        "new_model_inference": False, "registration_sha256": audit.sha256_file(out / "registration.json"),
        "artifacts": {name: audit.sha256_file(out / name) for name in
                      ("predictions.json", "provenance.json")}})
    parent = audit.validate_rows(parent_raw, audit.read_json(source_dir / "parent_scored.json"),
                                 routed["ordered_id_hash"])
    joint = audit.validate_rows(joint_raw, audit.read_json(source_dir / "joint/scored.json"),
                                routed["ordered_id_hash"])
    adapted = audit.validate_rows(adapted_raw, audit.read_json(source_dir / "visual_margin/scored.json"),
                                  routed["ordered_id_hash"])
    audit.require(all(left["reference"] == right["reference"] == third["reference"]
                      for left, right, third in zip(parent, joint, adapted)), "source references differ")
    scored = [{**row, "reference": ref["reference"],
               "token_f1": audit.answer_token_f1(row["prediction"], ref["reference"])}
              for row, ref in zip(routed["rows"], parent)]
    audit.validate_rows(routed, scored, routed["ordered_id_hash"])
    write_new(out / "scored.json", scored)
    comparisons = {name: audit.compare(rows, scored) for name, rows in
                   (("vs_joint", joint), ("vs_parent", parent), ("vs_adapted", adapted))}
    subgroup = {}
    for name, rows in (("parent", parent), ("joint", joint), ("adapted", adapted), ("isolated", scored)):
        selected = [row for row in rows if task_id(row["task"]) == 1]
        source = [row for row in selected if row["task"].startswith("plantexpertvqa::")]
        subgroup[name] = {"plant_count": len(selected), "plant_f1": sum(row["token_f1"] for row in selected) / len(selected),
                          "plantexpert_count": len(source),
                          "plantexpert_f1": sum(row["token_f1"] for row in source) / len(source)}
    result = {"schema": "agrimoe.task_isolation.replay.result.v1", "status": "REPLAY_COMPLETE",
              "rule": RULE, "comparisons": comparisons, "plant_metrics": subgroup,
              "descriptive_gate_results": {name: audit.gate(comparisons[name]) for name in ("vs_joint", "vs_parent")},
              "promote": False, "independent_confirmation": False, "sota_claim_supported": False,
              "new_model_inference": False, "optimizer_updates": 0, "fresh_generations": 0,
              "formal_test_used": False, "native_references_read": False,
              "next_step": "RESOURCE_GATED_FRESH_INFERENCE_NOT_TRAINING_OR_PROMOTION",
              "limitations": ["Posthoc task-isolation policy chosen using consumed Development evidence.",
                              "Two checkpoint banks under shared base, not one improved checkpoint.",
                              "Replay does not verify live parameter switching or mixed-batch MoE behavior.",
                              "Restores parent plant predictions, including its majority-output bias."]}
    write_new(out / "result.json", result)
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
