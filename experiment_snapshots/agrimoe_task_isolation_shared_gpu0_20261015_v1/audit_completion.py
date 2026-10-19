"""Independent CPU-only completion audit; never forwards or opens a cache."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import audit_agrimoe_visual_margin_v1 as audit


def run():
    out = Path(__file__).resolve().parent
    require = audit.require
    read = audit.read_json
    require(not (out / "completion_audit.json").exists(), "audit already exists")
    require(not (out / "failure.json").exists(), "failed forward")
    require((out / "process_exit_code.txt").read_text().strip() == "0" and
            (out / "exit_code.txt").read_text().strip() == "0", "exit0 required")
    require(read(out / "pipeline_status.json")["phase"] == "COMPLETE", "COMPLETE required")
    config = read(out / "registration.json")
    prepared = read(out / "prepare.json")
    require(prepared["config"] == config and config["shared_authorization"] == "user_explicit_gpu0",
            "frozen authorization/config differs")
    for spec in config["code"].values():
        audit.checked(spec)
    for name, digest in prepared["inputs"].items():
        audit.checked({"path": name, "sha256": digest})
    for name, digest in prepared["runtime"].items():
        audit.checked({"path": str(ROOT / name), "sha256": digest})
    result = read(out / "result.json")
    require(result["status"] == "COMPLETE" and result["new_model_inference"] is True and
            result["fresh_generations"] == 512 and result["samples_per_bank"] == 256 and
            result["optimizer_updates"] == 0 and result["promote"] is False and
            result["formal_test_used"] is False and result["native_references_read"] is False and
            result["sota_claim_supported"] is False, "result scope/budget differs")
    shared = result["shared_resource"]
    require(shared["gpu_uuid"] == config["resource"]["gpu_uuid"] and
            shared["cuda_allocator_cap_bytes"] == 20 * 1024**3 and
            0 < shared["peak_allocated_bytes"] <= shared["peak_reserved_bytes"] <=
            shared["cuda_allocator_cap_bytes"], "allocator cap/peak differs")
    seal_path = out / "prediction_seal.json"
    seal = read(seal_path)
    expected = {"parent_raw.json", "adapted_raw.json", "isolated_raw.json", "provenance.json",
                "prepare.json", "registration.json"}
    require(seal["sealed_before_scoring"] is True and seal["new_model_inference"] is True and
            set(seal["artifacts"]) == expected, "complete joint seal required")
    for name, digest in seal["artifacts"].items():
        audit.checked({"path": str(out / name), "sha256": digest})
    source_config = read(audit.checked(config["source_registration"]))
    source = audit.resolve(source_config["output_dir"])
    old_paper = read(audit.checked(read(audit.checked(config["replay_registration"]))["source_paper_manifest"]))
    for spec in old_paper["artifacts"]:
        audit.checked(spec)
    old_seal = read(source / "prediction_seal.json")
    cohort_hash = old_seal["cohort_id_sha256"]
    raw = {name: read(out / f"{name}_raw.json") for name in ("parent", "adapted", "isolated")}
    scored = {}
    for name in raw:
        score_path = out / f"{name}_scored.json"
        require(score_path.stat().st_mtime_ns >= seal_path.stat().st_mtime_ns, "score predates seal")
        scored[name] = audit.validate_rows(raw[name], read(score_path), cohort_hash)
    old_parent = audit.validate_rows(read(source / "parent_reference.json"),
                                     read(source / "parent_scored.json"), cohort_hash)
    require(all(all(row["reference"] == old["reference"] for row, old in zip(rows, old_parent))
                for rows in scored.values()), "references differ from pinned Development")
    provenance = read(out / "provenance.json")
    require(len(provenance) == 256, "256 provenance rows required")
    for index, row in enumerate(raw["isolated"]["rows"]):
        task = int(row["task"].rsplit("::task", 1)[1])
        selected = "parent" if task == 1 else "adapted"
        require(row == raw[selected]["rows"][index], "public task routing differs")
        offset = index // 2 * 2
        expected_provenance = {"sample_id": row["sample_id"], "task": row["task"], "task_id": task,
                               "bank": selected, "checkpoint": prepared["banks"][selected],
                               "batch_offset": offset,
                               "batch_sample_ids": [item["sample_id"] for item in raw[selected]["rows"][offset:offset + 2]]}
        require(provenance[index] == expected_provenance, "original mixed-batch context differs")
    historical = {"parent": read(source / "parent_reference.json"),
                  "adapted": read(source / "visual_margin/predictions.json")}
    reproduced = {name: payload["rows"] == raw[name]["rows"] for name, payload in historical.items()}
    require(reproduced == result["historical_raw_reproduced"], "reproduction record differs")
    joint = audit.validate_rows(read(source / "joint/predictions.json"), read(source / "joint/scored.json"), cohort_hash)
    for name, before in (("joint", joint), ("parent", scored["parent"]), ("adapted", scored["adapted"])):
        audit.assert_same(result["comparisons"][f"vs_{name}"], audit.compare(before, scored["isolated"]), name)
    plant = {}
    for name, rows in scored.items():
        selected = [row for row in rows if row["task"].endswith("::task1")]
        source_rows = [row for row in selected if row["task"].startswith("plantexpertvqa::")]
        plant[name] = {"plant_count": len(selected), "plant_f1": sum(row["token_f1"] for row in selected) / len(selected),
                       "plantexpert_count": len(source_rows),
                       "plantexpert_f1": sum(row["token_f1"] for row in source_rows) / len(source_rows)}
    protected = read(source / "prepare.json")["protected_assets"]
    for spec in protected:
        audit.checked(spec)
    report = {"status": "AUDIT_PASS", "schema": "agrimoe.task_isolation.shared.completion_audit.v1",
              "result_sha256": audit.sha256_file(out / "result.json"),
              "registration_sha256": audit.sha256_file(out / "registration.json"),
              "joint_seal_sha256": audit.sha256_file(seal_path), "new_model_inference": True,
              "promote": False, "optimizer_updates": 0, "fresh_generations": 512,
              "historical_raw_reproduced": reproduced, "plant_metrics": plant,
              "runtime_hashes_checked": len(prepared["runtime"]),
              "input_hashes_checked": len(prepared["inputs"]), "protected_assets_checked": len(protected),
              "shared_resource": shared,
              "limitations": ["Consumed Development and posthoc dual-bank policy, not independent confirmation or SOTA.",
                              "CPU verifies outputs/provenance, not a replay of GPU execution or allocator telemetry.",
                              "Parent majority-output bias remains; isolation protects retention, not its root cause."]}
    with (out / "completion_audit.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
