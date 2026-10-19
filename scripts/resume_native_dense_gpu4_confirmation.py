#!/usr/bin/env python3
"""Fail-closed streaming recovery of the frozen native-only GPU4 confirmation."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
import tempfile
from pathlib import Path

from scripts import confirm_native_dense_gpu4 as original
from scripts.prepare_w35_candidate_head_pilot import digest
from scripts.native_streaming_frozen_guard import FrozenStreamingGuard

ROOT = original.ROOT
CONFIG = "configs/formal_comparisons/stage3/native_dense_gpu4_confirmation_20261004_v3.json"
CONFIG_SHA = "9b9e65b7e6ae9934b51e5515c6e00550790be6f9256aa69d5eb167c9bdbe75e3"
LOADER = "agrimoe/models/language/native_bf16_streaming.py"
LOADER_SHA = "88cb4353518338dd83c99f97e892f5f79f1df14996d5f8b879051f5d35b58143"
REPLAY = "outputs/native_bf16_streaming_engineering_replay_gpu4_20261004_v1/replay_report.json"
REPLAY_SHA = "5983268c15f13f44555ebf5d4a9ee25628356459574adfc9776c6e1dca695b05"
PUBLIC_SHA = "d70d98834b7b72ef0afb0f3e5b0aea8d46b3323ccf5e56d566e622004d55d65c"
REFERENCES_SHA = "2cf42b897eb9552a5f7739bd55dd7bdbfa66476cefd7082bdec703cdf125af82"
INITIAL = {
    "native_predictions.json": "9d569a58391ed10a845279da6952302e5099ed676ae622dd526cf209faa26a36",
    "donors.json": "5a480dcb4fbc582a5e85204c31ae91c486dd13477da9895192d43b4da8b5341a",
    "inference_started.json": "77185d4688b4c0c6fa2ba0ce8d196cca5133f76764ebe65c4a1ca20b67096850",
}
INITIAL_PROGRESS_SHA = "5a8cbe6c295900f008541e6037eed2e16b65fc1bdaaa4553062a5a09e241940e"
ARMS = ("native", "adapted", "adapted_no_image", "adapted_wrong_image")


def read_json(path):
    return json.loads(path.read_text())


def atomic_json(path, value, *, replace=False):
    """Publish complete JSON atomically; immutable artifacts must never be overwritten."""
    # Keep interrupted temporary writes outside the strictly audited output directory.
    fd, name = tempfile.mkstemp(prefix=f".{path.parent.name}.{path.name}.", dir=path.parent.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def checked(path, expected):
    if path.is_symlink() or digest(path) != expected:
        raise ValueError(f"Recovery artifact changed: {path}")
    return path


def records_hash(records):
    return hashlib.sha256(
        json.dumps(records, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def prediction_records(payload, rows, *, partial=False):
    records = payload["records"]
    if not isinstance(records, list) or len(records) > len(rows):
        raise ValueError("Invalid prediction count")
    if not partial and len(records) != len(rows):
        raise ValueError("Incomplete prediction arm")
    if [r["sample_id"] for r in records] != [r["sample_id"] for r in rows[: len(records)]]:
        raise ValueError("Prediction sample ID/order differs")
    if any(
        set(r) != {"sample_id", "prediction"} or not isinstance(r["prediction"], str)
        for r in records
    ):
        raise ValueError("Invalid prediction schema")
    if payload.get("status") != (
        "REFERENCE_FREE_CHECKPOINT" if partial else "SEALED_REFERENCE_FREE"
    ):
        raise ValueError("Invalid prediction status")
    return records


def recovery_identity():
    return {
        "config_sha256": CONFIG_SHA,
        "resume_source_sha256": digest(Path(__file__)),
        "loader_sha256": LOADER_SHA,
        "frozen_guard_sha256": digest(Path(__file__).with_name("native_streaming_frozen_guard.py")),
        "engineering_replay_sha256": REPLAY_SHA,
        "native_predictions_sha256": INITIAL["native_predictions.json"],
        "weight_precision": "bf16, no quantization",
        "weight_storage": "validated CPU storage with GPU4-only layer execution",
        "loader_policy_change": "engineering recovery only; original registration unchanged",
        "parameter_updates": 0,
    }


def checkpoint_payload(arm, records):
    return {
        **recovery_identity(),
        "arm": arm,
        "references_read": False,
        "status": "REFERENCE_FREE_CHECKPOINT",
        "records": records,
        "records_sha256": records_hash(records),
    }


def load_checkpoint(path, arm, rows):
    payload = read_json(path)
    expected = recovery_identity()
    if any(payload.get(k) != v for k, v in expected.items()):
        raise ValueError("Checkpoint recovery implementation differs")
    if payload.get("arm") != arm or payload.get("references_read") is not False:
        raise ValueError("Checkpoint arm/reference boundary differs")
    records = prediction_records(payload, rows, partial=True)
    if payload.get("records_sha256") != records_hash(records):
        raise ValueError("Checkpoint content digest differs")
    return records


def validate_state(config, rows):
    out = ROOT / config["output"]
    allowed = (
        set(INITIAL)
        | {
            "progress.json",
            "streaming_resume.json",
            "prediction_seal.json",
            "scoring_started.json",
            "confirmation_report.json",
        }
        | {f"{a}_{suffix}.json" for a in ARMS[1:] for suffix in ("predictions", "checkpoint")}
    )
    if out.is_symlink() or not out.is_dir():
        raise ValueError("Expected existing confirmation directory")
    for path in out.iterdir():
        if path.name not in allowed or path.is_symlink() or not path.is_file():
            raise ValueError(f"Unexpected confirmation artifact: {path}")
    for name, sha in INITIAL.items():
        checked(out / name, sha)
    receipt = out / "streaming_resume.json"
    if receipt.exists():
        if read_json(receipt) != recovery_identity():
            raise ValueError("Recovery identity changed")
    else:
        if {p.name for p in out.iterdir()} != set(INITIAL) | {"progress.json"}:
            raise ValueError("Unregistered recovery artifacts")
        checked(out / "progress.json", INITIAL_PROGRESS_SHA)
    started = read_json(out / "inference_started.json")
    if started.get("config_sha256") != config.get("source_config_sha256", CONFIG_SHA):
        raise ValueError("Original inference registration differs")
    ids = [r["sample_id"] for r in rows]
    donors = original.blind_donors(rows, config["seed"])
    stored = read_json(out / "donors.json")
    if stored["recipient_ids"] != ids or stored["donor_ids"] != [ids[i] for i in donors]:
        raise ValueError("Frozen wrong-image donor map differs")
    predictions = {}
    for arm in ARMS:
        path = out / f"{arm}_predictions.json"
        checkpoint = out / f"{arm}_checkpoint.json"
        if path.exists():
            payload = read_json(path)
            predictions[arm] = prediction_records(payload, rows)
            if arm != "native":
                if payload.get("recovery_identity") != recovery_identity():
                    raise ValueError("Completed arm provenance differs")
                if payload.get("records_sha256") != records_hash(predictions[arm]):
                    raise ValueError("Completed arm content digest differs")
            if checkpoint.exists() and load_checkpoint(checkpoint, arm, rows) != predictions[arm]:
                raise ValueError("Completed arm/checkpoint differ")
        elif checkpoint.exists():
            load_checkpoint(checkpoint, arm, rows)
    for i, arm in enumerate(ARMS[1:], 1):
        has_output = arm in predictions or (out / f"{arm}_checkpoint.json").exists()
        if has_output and any(previous not in predictions for previous in ARMS[:i]):
            raise ValueError("Prediction arms are not a sequential recovery prefix")
    seal = out / "prediction_seal.json"
    scoring = out / "scoring_started.json"
    report = out / "confirmation_report.json"
    if seal.exists():
        validate_seal(out, predictions)
    elif scoring.exists() or report.exists():
        raise PermissionError("Scoring artifact exists before four-arm seal")
    progress = read_json(out / "progress.json")
    if not seal.exists() and progress.get("references_read") is not False:
        raise PermissionError("References were accessed before seal")
    if seal.exists() and progress.get("references_read") is not False and not scoring.exists():
        raise PermissionError("Scoring progress without scoring marker")
    if report.exists() and not scoring.exists():
        raise PermissionError("Report without scoring marker")
    if scoring.exists() and read_json(scoring) != {"config_sha256": CONFIG_SHA}:
        raise ValueError("Scoring registration differs")
    return out, donors, predictions


def validate_seal(out, predictions):
    if set(predictions) != set(ARMS):
        raise PermissionError("All four complete arms required before seal/references")
    expected = {
        "status": "ALL_FOUR_ARMS_SEALED",
        "sha256": {f"{a}_predictions.json": digest(out / f"{a}_predictions.json") for a in ARMS},
    }
    if read_json(out / "prediction_seal.json") != expected:
        raise ValueError("Prediction seal digest differs")


def preflight():
    config = read_json(checked(ROOT / CONFIG, CONFIG_SHA))
    checked(ROOT / LOADER, LOADER_SHA)
    replay = read_json(checked(ROOT / REPLAY, REPLAY_SHA))
    if replay.get("passed") is not True or replay.get("reference_answers_read") is not False:
        raise PermissionError("Streaming engineering replay is not reference-free PASS")
    freeze, cohort, rows = original.validate(config)
    if (
        cohort["files"]["public"]["sha256"] != PUBLIC_SHA
        or cohort["files"]["references"]["sha256"] != REFERENCES_SHA
    ):
        raise ValueError("Cohort public/reference registration differs")
    if len({r["sample_id"] for r in rows}) != 400:
        raise ValueError("Expected 400 distinct sample IDs")
    # Do not even hash/open the references file until validate_seal succeeds.
    out, donors, predictions = validate_state(config, rows)
    return config, freeze, cohort, rows, out, donors, predictions


def resource_gate(config):
    from scripts import run_w35_native_dense_fallback_gpu5 as resources

    resources.GPU5_UUID = original.GPU4
    try:
        return resources.require_gpu5({**config, "shared_gpu_allowed": False})
    except RuntimeError as error:
        if "foreign processes" in str(error) or "MiB free; need" in str(error):
            reason = str(error).replace("GPU5", "GPU4")
            raise original.ResourceUnavailable(f"Physical GPU4 resource gate: {reason}") from error
        raise


def generate_resume(adapter, rows, predictions, save, no_image=False, donors=None):
    import torch
    from PIL import Image

    from scripts.native_dense_joint_pilot_gpu5 import prompt_for

    start = len(predictions)
    with torch.inference_mode():
        for i, row in enumerate(rows):
            if i < start:
                continue
            prompt = prompt_for(row)
            content = []
            images = []
            if not no_image:
                image_row = rows[donors[i]] if donors is not None else row
                if digest(Path(image_row["image_path"])) != image_row["image_sha256"]:
                    raise ValueError("Confirmation image bytes changed")
                with Image.open(image_row["image_path"]) as im:
                    images.append(im.convert("RGB").copy())
                content.append({"type": "image"})
            content.append({"type": "text", "text": prompt.user})
            text = adapter.processor.apply_chat_template(
                [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": content},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            kwargs = {"return_tensors": "pt"}
            if images:
                kwargs["images"] = images
            inputs = adapter.processor(text=[text], **kwargs)
            inputs = {k: v.to(adapter.device) for k, v in inputs.items()}
            output = adapter.model.generate(
                **inputs,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                num_beams=1,
                repetition_penalty=1.0,
                max_new_tokens=96,
                use_cache=True,
            )
            answer = adapter.processor.batch_decode(
                output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )[0].strip()
            predictions.append({"sample_id": row["sample_id"], "prediction": answer})
            save(predictions)
            if (i + 1) % 25 == 0:
                print("CONFIRM_PREDICT", i + 1, len(rows), flush=True)
    return predictions


def confirmation_result(public, refs, pred, donors, config, sha):
    from collections import defaultdict

    metrics, gates = original.score(public, refs, pred, config["seed"])
    # Author classes confound some crop identities with health. Report an
    # additional crop-overlap diagnostic, without changing the frozen main gate.
    health_rows = [r for r in public if r["public_subtype"] == "health"]
    crop_states = defaultdict(set)
    for row in health_rows:
        ref = refs[row["sample_id"]]
        crop_states[ref["crop_label"]].add(ref["semantic_label"])
    shared = {c for c, states in crop_states.items() if states == {"healthy", "diseased"}}
    from scripts.native_confirmation_schema import semantic_prediction

    shared_diagnostics = {}
    for arm, outputs in pred.items():
        by_id = {r["sample_id"]: r["prediction"] for r in outputs}
        recalls = {}
        for state in ("healthy", "diseased"):
            subset = [
                row
                for row in health_rows
                if refs[row["sample_id"]]["crop_label"] in shared
                and refs[row["sample_id"]]["semantic_label"] == state
            ]
            recalls[state] = {
                "n": len(subset),
                "recall": (
                    sum(
                        semantic_prediction(by_id[row["sample_id"]], row) == state for row in subset
                    )
                    / len(subset)
                )
                if subset
                else None,
            }
        shared_diagnostics[arm] = recalls
    metrics["shared_crop_health_diagnostic"] = {
        "crops": sorted(shared),
        "arms": shared_diagnostics,
        "not_a_posthoc_selection_gate": True,
    }
    health_ids = [i for i, r in enumerate(public) if r["public_subtype"] == "health"]
    same_health = sum(
        refs[public[i]["sample_id"]]["semantic_label"]
        == refs[public[donors[i]]["sample_id"]]["semantic_label"]
        for i in health_ids
    )
    result = {
        "status": "NATIVE_DENSE_GPU4_CONFIRMATION_COMPLETE",
        "passed": all(gates.values()),
        "metrics": metrics,
        "gates": gates,
        "confirmation_only_not_sota": True,
        "health_donor_same_label_count": same_health,
        "health_donor_n": len(health_ids),
        "sample_count": 400,
        "parameter_updates": 0,
        "references_read_after_four_arm_seal": True,
        "test_forwards": 0,
        "development_forwards": 0,
        "config_sha256": sha,
        "next_action": "INDEPENDENT_MULTI_SEED_REPLICATION"
        if all(gates.values())
        else "RETURN_TO_TRAIN_ONLY_CONTRACT_OR_COVERAGE_REPAIR",
    }
    return result


def seal_and_score(config, cohort, rows, out, donors):
    _, _, predictions = validate_state(config, rows)
    if set(predictions) != set(ARMS):
        raise PermissionError("Cannot score incomplete arms")
    seal = out / "prediction_seal.json"
    if not seal.exists():
        atomic_json(
            seal,
            {
                "status": "ALL_FOUR_ARMS_SEALED",
                "sha256": {
                    f"{a}_predictions.json": digest(out / f"{a}_predictions.json") for a in ARMS
                },
            },
        )
    validate_seal(out, predictions)
    if (out / "confirmation_report.json").exists():
        raise FileExistsError("Completed confirmation must not be scored again")
    if not (out / "scoring_started.json").exists():
        atomic_json(out / "scoring_started.json", {"config_sha256": CONFIG_SHA})
    atomic_json(
        out / "progress.json",
        {"phase": "FROZEN_CONFIRM_SCORE", "references_read": True,},
        replace=True,
    )
    reference_rows = read_json(original.checked(cohort["files"]["references"]))["records"]
    refs = {r["sample_id"]: r for r in reference_rows}
    if len(reference_rows) != len(rows) or set(refs) != {r["sample_id"] for r in rows}:
        raise ValueError("Confirmation reference count/IDs differ")
    result = confirmation_result(rows, refs, predictions, donors, config, CONFIG_SHA)
    result["streaming_recovery"] = recovery_identity()
    atomic_json(out / "confirmation_report.json", result)
    atomic_json(
        out / "progress.json",
        {"phase": "FINISHED", "passed": result["passed"], "references_read": True,},
        replace=True,
    )
    print(json.dumps(result, indent=2), flush=True)


def run():
    config, freeze, cohort, rows, out, donors, predictions = preflight()
    if (out / "confirmation_report.json").exists():
        raise FileExistsError("Confirmation already completed; no rerun")
    if len(predictions) < len(ARMS):
        resource_gate(config)
    if not (out / "streaming_resume.json").exists():
        atomic_json(out / "streaming_resume.json", recovery_identity())
    if len(predictions) < len(ARMS):
        import torch
        from agrimoe.models.language.native_bf16_streaming import load_native_bf16_streaming

        torch.cuda.set_per_process_memory_fraction(config["memory_fraction"])
        resource_gate(config)
        adapter = load_native_bf16_streaming(
            Path(freeze["model_root"]), Path(freeze["adapter_dir"])
        )
        guard = None
        try:
            for arm in ARMS[1:]:
                if arm in predictions:
                    continue
                checkpoint = out / f"{arm}_checkpoint.json"
                records = load_checkpoint(checkpoint, arm, rows) if checkpoint.exists() else []
                resource_gate(config)
                atomic_json(
                    out / "progress.json",
                    {"phase": "FROZEN_CONFIRM_PREDICT", "arm": arm, "references_read": False,},
                    replace=True,
                )
                guard = FrozenStreamingGuard(adapter.model)

                def save(values):
                    guard.check()
                    atomic_json(checkpoint, checkpoint_payload(arm, values), replace=True)

                generate_resume(
                    adapter,
                    rows,
                    records,
                    save,
                    no_image=arm == "adapted_no_image",
                    donors=donors if arm == "adapted_wrong_image" else None,
                )
                guard.check(full=True)
                payload = {
                    "status": "SEALED_REFERENCE_FREE",
                    "records": records,
                    "recovery_identity": recovery_identity(),
                    "records_sha256": records_hash(records),
                    "frozen_weight_fingerprint_sha256": guard.sha256,
                }
                prediction_records(payload, rows)
                atomic_json(out / f"{arm}_predictions.json", payload)
        finally:
            del guard, adapter
            gc.collect()
            torch.cuda.empty_cache()
    seal_and_score(config, cohort, rows, out, donors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read-only artifact/GPU preflight")
    args = parser.parse_args()
    if args.check:
        config, _, _, _, _, _, predictions = preflight()
        try:
            resources = resource_gate(config)
        except original.ResourceUnavailable as error:
            print(
                json.dumps(
                    {
                        "status": "ARTIFACTS_PASS_GPU_WAIT",
                        "reason": str(error),
                        "completed_arms": list(predictions),
                        "references_opened": False,
                    }
                ),
                flush=True,
            )
            return 2
        print(
            json.dumps(
                {
                    "status": "STREAMING_RESUME_PREFLIGHT_PASS",
                    "resources": resources,
                    "completed_arms": list(predictions),
                    "references_opened": False,
                }
            ),
            flush=True,
        )
        return 0
    # External advisory lock is not an inference consumption marker; OS releases it on exit.
    out = ROOT / read_json(checked(ROOT / CONFIG, CONFIG_SHA))["output"]
    with (out.parent / f".{out.name}.streaming.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another confirmation recovery owns the lock") from error
        try:
            run()
        except original.ResourceUnavailable as error:
            print(json.dumps({"status": "GPU4_RESOURCE_WAIT", "reason": str(error)}), flush=True)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
