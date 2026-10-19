"""CPU coherence audit of fixed-weight residual bypass and cached full reference."""
from pathlib import Path
import json
import math
from scripts import audit_agrimoe_connector_alignment_v1 as cpu
from scripts import validate_agrimoe_task_isolation_shared_v1 as shared
from scripts import agrimoe_crop_signal_metrics_v1 as metrics


def main():
    out = Path(__file__).resolve().parent
    require, read = cpu.require, cpu.read_json
    require(not (out / "failure.json").exists() and not (out / "completion_audit.json").exists(), "failed/already audited")
    for n in ("exit_code.txt", "process_exit_code.txt"):require((out / n).read_text().strip() == "0", "nonzero exit")
    prepared, config, result = read(out / "prepare.json"), read(out / "registration.json"), read(out / "result.json")
    require(prepared["config"] == config and result["status"] == "COMPLETE", "configuration/status differs")
    require(prepared["runtime"] == shared.runtime_manifest(), "runtime changed")
    for path, digest in prepared["inputs"].items():cpu.checked({"path": path, "sha256": digest})
    require(cpu.sha256_file(Path(__file__).parent / "run_bypass.py") == config["code"]["sha256"], "intervention code changed")
    source = read(cpu.checked(config["source_result"]))
    require(read(cpu.checked(config["source_audit"]))["status"] == "AUDIT_PASS", "source unaudited")
    original = read(cpu.checked(config["source_prepare"]))
    seal = read(out / "diagnostic_seal.json")
    require(seal["sealed_before_summary"] is True and set(seal["artifacts"]) == {"registration.json", "prepare.json", "candidate_scores.json", "generations.json", "state_audit.json"}, "seal incomplete")
    for n, digest in seal["artifacts"].items():cpu.checked({"path": str(out / n), "sha256": digest})
    require((out / "result.json").stat().st_mtime_ns >= (out / "diagnostic_seal.json").stat().st_mtime_ns, "summary precedes seal")
    scores, raw = read(out / "candidate_scores.json"), read(out / "generations.json")
    keys = {b + "_" + c for b in ("parent", "plant_ce") for c in ("correct", "zero_visual")}
    require(set(scores) == set(raw) == set(result["summary"]) == keys, "condition set differs")
    total = 0
    for key in sorted(keys):
        bank, condition = next((b, key[len(b)+1:]) for b in ("parent", "plant_ce") if key.startswith(b + "_"))
        require(len(scores[key]) == len(raw[key]) == 16, "probe count differs")
        for row, generated, meta in zip(scores[key], raw[key], original["metadata"]["probe"]):
            require(all(row[k] == meta[k] for k in ("sample_id", "source", "entity")) and generated["sample_id"] == meta["sample_id"], "probe identity differs")
            choices = original["candidates"][meta["source"]]
            require(row["candidate_entities"] == [c["entity"] for c in choices] and len(row["candidate_trace"]) == 8, "candidate set differs")
            for i, (trace, choice) in enumerate(zip(row["candidate_trace"], choices)):
                require(trace["entity"] == choice["entity"] and trace["answer"] == choice["answer"], "candidate answer changed")
                values, crop = trace["token_nll"], trace["crop_indices"]
                require(len(values) == len(trace["token_ids"]) and bool(crop) and all(math.isfinite(v) and v >= 0 for v in values), "token loss invalid")
                other = [j for j in range(len(values)) if j not in crop]
                means = {"whole_nll": sum(values)/len(values), "crop_nll": sum(values[j] for j in crop)/len(crop), "other_nll": sum(values[j] for j in other)/len(other)}
                for n, value in means.items():require(math.isclose(value, trace[n], rel_tol=1e-5, abs_tol=1e-6) and math.isclose(value, row[n][i], rel_tol=1e-5, abs_tol=1e-6), "token aggregate differs")
                total += 1
        meta = original["metadata"]["probe"]
        expected = {"ranking": metrics.rank_summary(scores[key]),
            "free_em": sum(cpu.normalized_exact_match(r["prediction"], m["answer"]) for r, m in zip(raw[key], meta))/16,
            "free_f1": sum(cpu.answer_token_f1(r["prediction"], m["answer"]) for r, m in zip(raw[key], meta))/16,
            "target_mean_losses": {n: sum(r[n][r["candidate_entities"].index(r["entity"])] for r in scores[key])/16 for n in ("whole_nll", "crop_nll", "other_nll")}}
        cpu.assert_same(result["summary"][key], {"full_residual_cached": source["summary"]["banks"][bank]["conditions"][condition], "zero_residual_fresh": expected}, "bypass comparison")
    require(total == 512 and sum(len(v) for v in raw.values()) == 64, "actual budget differs")
    require(result["budget"] == config["budget"] and result["budget"]["optimizer_updates"] == result["budget"]["backward_calls"] == 0, "registered budget differs")
    require(read(out / "state_audit.json")["unchanged"] is True, "state assertion absent")
    require(all(result[n] is False for n in ("promote", "development_used", "formal_test_used", "native_references_read")), "scope violated")
    report = {"status": "AUDIT_PASS", "result_sha256": cpu.sha256_file(out / "result.json"), "seal_sha256": cpu.sha256_file(out / "diagnostic_seal.json"), "audit_code_sha256": cpu.sha256_file(Path(__file__)), "teacher_forced_samples": 512, "fresh_generations": 64, "verification_model_forwards": 0, "promote": False, "limits": ["CPU artifact coherence/recomputed metrics, not a replay of GPU execution.", "Residual-zero runtime assertion is bound to code and existing router unit tests, not independently replayed.", "Not a separately trained Dense baseline; sixteen Train-derived probes are not independent confirmation."]}
    with (out / "completion_audit.json").open("x") as f:json.dump(report, f, indent=2);f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":main()
