"""CPU completion checks of sealed Train-only crop signal measurements; no GPU replay."""
from pathlib import Path
import json
import math
import torch
from scripts import audit_agrimoe_connector_alignment_v1 as cpu
from scripts import diagnose_agrimoe_crop_signal_v1 as runner
from scripts import validate_agrimoe_task_isolation_shared_v1 as shared


def main():
    out = Path(__file__).resolve().parent
    require, read = cpu.require, cpu.read_json
    require(not (out / "completion_audit.json").exists(), "audit exists")
    require(not (out / "failure.json").exists(), "failed experiment")
    for name in ("exit_code.txt", "process_exit_code.txt"):
        require((out / name).read_text().strip() == "0", "nonzero process exit")
    result, prepared = read(out / "result.json"), read(out / "prepare.json")
    require(result["status"] == "COMPLETE" and read(out / "pipeline_status.json")["phase"] == "COMPLETE", "not complete")
    config = read(out / "registration.json")
    require(prepared["config"] == config and result["budget"] == runner.BUDGET, "configuration/budget differs")
    require(shared.runtime_manifest() == prepared["runtime"], "runtime changed")
    for path, digest in prepared["inputs"].items(): cpu.checked({"path": path, "sha256": digest})
    seal = read(out / "diagnostic_seal.json")
    expected = {"registration.json", "prepare.json", "token_contracts.json", "features.pt", "candidate_scores.json", "generations.json", "state_audit.json"}
    require(seal["sealed_before_summary"] is True and set(seal["artifacts"]) == expected, "incomplete joint seal")
    for name, digest in seal["artifacts"].items(): cpu.checked({"path": str(out / name), "sha256": digest})
    require((out / "result.json").stat().st_mtime_ns >= (out / "diagnostic_seal.json").stat().st_mtime_ns, "summary predates seal")
    features = torch.load(out / "features.pt", map_location="cpu", weights_only=True)
    scores, generations = read(out / "candidate_scores.json"), read(out / "generations.json")
    contracts = read(out / "token_contracts.json")
    pack = torch.load(cpu.checked(config["source_pack"]), map_location="cpu", weights_only=False)
    require(pack["metadata"] == prepared["metadata"], "source metadata differs")
    keys = {bank + "_" + condition for bank in runner.BANKS for condition in runner.CONDITIONS}
    require(set(scores) == set(generations) == keys and set(features) == keys | {bank + "_train_correct" for bank in runner.BANKS}, "group set differs")
    count, eos = 0, set()
    for key, values in features.items():
        expected_count = 64 if key.endswith("train_correct") else 16
        require(len(values["means"]) == len(values["prefix_stats"]) == len(values["next_token_argmax"]) == expected_count, "feature sample count differs")
        count += expected_count
        for row in values["means"]:
            require(set(row) == set(runner.STAGES), "stage set differs")
            for tensor in row.values():
                require(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu" and tensor.ndim == 1 and tensor.numel() > 0 and bool(torch.isfinite(tensor).all()), "invalid stage feature")
    require(count == 224, "feature forward budget differs")
    token_rows = 0
    for key in sorted(keys):
        require(len(scores[key]) == len(generations[key]) == 16, "probe count differs")
        for row, raw, meta in zip(scores[key], generations[key], prepared["metadata"]["probe"]):
            require(all(row[name] == meta[name] for name in ("sample_id", "source", "entity")), "probe identity differs")
            require(set(raw) == {"sample_id", "prediction"} and raw["sample_id"] == meta["sample_id"] and isinstance(raw["prediction"], str), "generation identity differs")
            candidates = prepared["candidates"][row["source"]]
            require(row["candidate_entities"] == [c["entity"] for c in candidates] and len(row["candidate_trace"]) == 8, "candidate set differs")
            for index, (trace, candidate, contract) in enumerate(zip(row["candidate_trace"], candidates, contracts[row["source"]])):
                require(trace["answer"] == candidate["answer"] and trace["entity"] == candidate["entity"], "raw answer changed")
                require(trace["token_ids"][:-1] == contract["input_ids"] and trace["crop_indices"] == contract["crop_indices"], "token IDs/span differs")
                require(len(trace["token_ids"]) == len(trace["token_nll"]), "token trace lengths differ")
                eos.add(trace["token_ids"][-1])
                values = trace["token_nll"]
                require(all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in values), "invalid token NLL")
                crop = trace["crop_indices"]
                others = [i for i in range(len(values)) if i not in crop]
                means = {"whole_nll": sum(values) / len(values), "crop_nll": sum(values[i] for i in crop) / len(crop), "other_nll": sum(values[i] for i in others) / len(others)}
                for name, mean in means.items():
                    require(math.isclose(trace[name], mean, rel_tol=1e-5, abs_tol=1e-6) and math.isclose(row[name][index], mean, rel_tol=1e-5, abs_tol=1e-6), "token aggregate differs")
                token_rows += 1
    require(token_rows == 768 and len(eos) == 1 and sum(len(r) for r in generations.values()) == 96, "LM/generation sample budget differs")
    recomputed = runner.describe(features, scores, generations, prepared)
    cpu.assert_same(result["summary"], recomputed, "diagnostic summary")
    source = cpu.checked(config["source_result"]).parent
    reproduced = {}
    for bank in runner.BANKS:
        old = read(source / (bank + "_diagnostic") / "raw.json")["rows"][64:]
        reproduced[bank] = generations[bank + "_correct"] == [{"sample_id": r["sample_id"], "prediction": r["prediction"]} for r in old]
    require(result["historical_probe_generation_reproduced"] == reproduced, "reproduction flag differs")
    require(read(out / "state_audit.json")["unchanged"] is True, "runtime state assertion absent")
    require(all(result[k] is False for k in ("promote", "development_used", "formal_test_used", "native_references_read")), "scope violated")
    report = {"status": "AUDIT_PASS", "verification_model_forwards": 0, "result_sha256": cpu.sha256_file(out / "result.json"), "diagnostic_seal_sha256": cpu.sha256_file(out / "diagnostic_seal.json"), "feature_samples": 224, "candidate_teacher_forced_samples": 768, "fresh_generations": 96, "historical_probe_generation_reproduced": reproduced, "promote": False, "audit_code_sha256": cpu.sha256_file(Path(__file__)), "limits": ["CPU verifies sealed artifact coherence and recomputes diagnostics, not a replay of GPU execution.", "Full-state non-update is a frozen-code/runtime assertion, not independent reloading of the complete base model.", "Cosine-centroid readout on 16 Train-derived probes does not prove all information in a layer is absent or preserved.", "No pixel-level historical or numerical Stage1-cache replay has been completed."]}
    with (out / "completion_audit.json").open("x") as f: json.dump(report, f, indent=2); f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
