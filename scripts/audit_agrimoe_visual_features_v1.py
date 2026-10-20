"""Registered CPU-only audit of cached Train visual-feature separability.

No pretrained model, GPU forward, official scorer or independent-confirmation claim.
Classifier predictions/features/labels remain local and are sealed before aggregates.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from scripts import agrimoe_prefix_probe_protocol_v1 as shared
from scripts import diagnose_agrimoe_update_stability_v1 as legacy

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "agrimoe.visual_features.v1"
ALGORITHM = {
    "pooling": "mean_all_valid_rgb_tokens",
    "standardization": "per_source_train_only",
    "normalization": "l2",
    "classifier": "cosine_nearest_class_centroid",
    "tie_break": "sorted_class_order",
    "std_floor": 1e-8,
}
SCOPE = {
    "train_derived_only": True,
    "train_rows": 64,
    "probe_rows": 16,
    "probe_unseen_to_parent": False,
    "test_native_access": False,
    "gpu_model_forwards": 0,
    "neural_optimizer_updates": 0,
    "classifier_fit_on_train": True,
    "promote": False,
    "claim_sota": False,
}
SOURCES = ("cddm", "plantexpertvqa")
read, write, digest, require = shared.read, shared.write, shared.digest, shared.require


def validate(config, ready=False):
    require(config.get("schema") == SCHEMA, "Wrong feature-audit schema")
    expected = {
        "schema",
        "experiment_id",
        "execution_enabled",
        "approved_by_user",
        "authorization_reference",
        "output_dir",
        "input_pack",
        "source_tree_sha256",
        "controller_plan",
        "scope",
        "algorithm",
        "timeout_seconds",
    }
    require(set(config) == expected, "Audit registration fields differ")
    shared.exact(config["scope"], SCOPE, "Audit data scope")
    shared.exact(config["algorithm"], ALGORITHM, "Fixed classifier")
    require(
        type(config["timeout_seconds"]) is int and config["timeout_seconds"] == 120,
        "Fixed CPU watchdog required",
    )
    require(digest(shared.REFERENCE) == shared.REFERENCE_SHA, "Input registration changed")
    require(
        config["input_pack"] == read(shared.REFERENCE)["bindings"]["train_pack"],
        "Only approved pinned Train pack allowed",
    )
    trial = config["experiment_id"]
    require(
        isinstance(trial, str)
        and trial.startswith("agrimoe_visual_features_")
        and all(c in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in trial),
        "New audit ID required",
    )
    require(config["output_dir"] == "outputs/" + trial, "New dedicated output required")
    out = ROOT / config["output_dir"]
    require(out.resolve() == out and out.parent == ROOT / "outputs", "Audit path escaped/symlinked")
    plan = (ROOT / config["controller_plan"]).resolve()
    require(plan.parent == (ROOT.parent / "autoresearch/plans").resolve(), "Plan path escaped")
    require(
        type(config["execution_enabled"]) is bool
        and type(config["approved_by_user"]) is bool
        and config["execution_enabled"] == config["approved_by_user"],
        "Invalid approval flags",
    )
    require(
        config["source_tree_sha256"] is None or shared.sha(config["source_tree_sha256"]),
        "Invalid source hash",
    )
    if ready:
        require(
            config["execution_enabled"] is True
            and config["approved_by_user"] is True
            and isinstance(config["authorization_reference"], str)
            and bool(config["authorization_reference"].strip()),
            "CPU audit not authorized",
        )
        require(shared.sha(config["source_tree_sha256"]), "Freeze source first")
    return out


def authorize(config, path):
    validate(config, True)
    plan_path = (ROOT / config["controller_plan"]).resolve()
    ctrl = plan_path.parent.parent
    plan = read(plan_path)
    camp_path = ctrl / "plans/research_campaign_20261020_v1.json"
    camp = read(camp_path)
    require(
        plan.get("execution_enabled") is True
        and plan.get("approved_by_user") is True
        and plan.get("experiment_id") == config["experiment_id"]
        and plan.get("runtime_registration_sha256") == digest(path),
        "Audit plan unapproved/mismatched",
    )
    shared.exact(plan.get("scope"), SCOPE, "Approved audit scope")
    require(
        camp.get("execution_enabled") is True
        and config["experiment_id"] in camp.get("approved_trial_ids", []),
        "Campaign audit scope absent",
    )
    shared.exact(camp["proposed_resource_envelope"], shared.ENVELOPE, "Campaign bounds")
    require(
        camp["data_scope"]["sealed_test_native_access"] is False, "Test/Native must remain sealed"
    )
    require(
        str(plan_path.relative_to(ctrl)) in read(ctrl / "workflow.json")["approved_run_plans"],
        "Audit not in approved plans",
    )
    return ctrl, plan_path, camp_path


def fit_centroids(x, labels):
    """Only training features/labels enter fitting; no probe argument exists."""
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    require(
        x.ndim == 2 and len(x) == len(labels) and len(x) > 1 and np.isfinite(x).all(),
        "Invalid Train features",
    )
    require(all(isinstance(label, str) and bool(label) for label in labels), "Invalid class labels")
    classes = sorted(set(labels))
    require(len(classes) >= 2, "At least two classes required")
    mean = x.mean(0)
    std = np.maximum(x.std(0), ALGORITHM["std_floor"])
    z = (x - mean) / std
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    centers = np.stack([z[np.asarray(labels) == c].mean(0) for c in classes])
    centers = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    return {"classes": classes, "mean": mean, "std": std, "centers": centers}


def predict(model, x):
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    require(
        x.ndim == 2 and x.shape[1] == len(model["mean"]) and np.isfinite(x).all(),
        "Invalid probe features",
    )
    z = (x - model["mean"]) / model["std"]
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    return [model["classes"][i] for i in (z @ model["centers"].T).argmax(1)]


def extract_pack(pack):
    """Validate identity/group/hash contracts and pool visual input only."""
    import torch

    from scripts import agrimoe_plant_answer_pack_v1 as selection

    require(pack["metadata"]["selection"] == selection.SELECTION, "Frozen pack selection differs")
    seen_ids, seen_groups, seen_features = set(), set(), set()
    result = {}
    for split, count in (("train", 64), ("probe", 16)):
        samples, records = pack[split], pack["metadata"][split]
        require(len(samples) == len(records) == count, "Registered data count differs")
        rows = []
        for sample, record in zip(samples, records):
            sid = selection.sample_id(sample)
            group = (record["source"], str(sample.stage2.pair_id))
            require(
                sid == record["sample_id"]
                and record["source"] in SOURCES
                and record["pair_id"] == str(sample.stage2.pair_id),
                "Data identity/group mismatch",
            )
            expected = selection.entity_record(sample)
            require(
                expected is not None and expected["entity"] == record["entity"],
                "Train literal label mismatch",
            )
            visual = sample.stage2.visual_tokens.detach().cpu().contiguous()
            require(
                visual.ndim == 2
                and visual.shape[0] > 0
                and visual.shape[1] == 256
                and bool(torch.isfinite(visual).all()),
                "Invalid visual features",
            )
            require(
                bool((sample.stage2.modality_ids == 0).all()),
                "Audit expects RGB-only cached inputs",
            )
            feature_hash = selection.visual_sha(sample)
            require(feature_hash == record["visual_sha256"], "Cached visual hash differs")
            require(
                sid not in seen_ids
                and group not in seen_groups
                and feature_hash not in seen_features,
                "Duplicate/overlapping identity, visual group or feature tensor",
            )
            seen_ids.add(sid)
            seen_groups.add(group)
            seen_features.add(feature_hash)
            rows.append(
                {
                    "sample_id": sid,
                    "source": record["source"],
                    "label": record["entity"],
                    "group": str(sample.stage2.pair_id),
                    "visual_sha256": feature_hash,
                    "feature": visual.double().mean(0).tolist(),
                }
            )
        result[split] = rows
    return result


def classify(rows):
    """Fixed per-source probe and Train leave-one-out predictions, no metric tuning."""
    predictions = {}
    for source in SOURCES:
        train = [r for r in rows["train"] if r["source"] == source]
        probe = [r for r in rows["probe"] if r["source"] == source]
        require(len(train) == 32 and len(probe) == 8, "Per-source sizes differ")
        classes = sorted(set(r["label"] for r in train))
        require(
            len(classes) == 8
            and set(r["label"] for r in probe) == set(classes)
            and all(sum(r["label"] == c for r in train) == 4 for c in classes)
            and all(sum(r["label"] == c for r in probe) == 1 for c in classes),
            "Frozen class balance differs",
        )
        model = fit_centroids([r["feature"] for r in train], [r["label"] for r in train])
        guessed = predict(model, [r["feature"] for r in probe])
        loo = []
        for i, row in enumerate(train):
            others = [r for j, r in enumerate(train) if j != i]
            fold = fit_centroids([r["feature"] for r in others], [r["label"] for r in others])
            loo.extend(predict(fold, [row["feature"]]))
        predictions[source] = {
            "probe_predictions": guessed,
            "probe_references": [r["label"] for r in probe],
            "train_loo_predictions": loo,
            "train_references": [r["label"] for r in train],
            "majority_class": classes[0],
        }
    return predictions


def summarize(predictions):
    result = {}
    for source in SOURCES:
        p = predictions[source]
        n = len(p["probe_references"])
        require(
            n == 8
            and len(p["probe_predictions"]) == n
            and len(p["train_references"]) == 32
            and len(p["train_loo_predictions"]) == 32,
            "Prediction count differs",
        )
        correct = sum(a == b for a, b in zip(p["probe_predictions"], p["probe_references"]))
        loo = sum(a == b for a, b in zip(p["train_loo_predictions"], p["train_references"]))
        result[source] = {
            "probe_correct": correct,
            "probe_count": n,
            "probe_accuracy": correct / n,
            "train_loo_correct": loo,
            "train_loo_count": 32,
            "train_loo_accuracy": loo / 32,
            "majority_probe_accuracy": sum(x == p["majority_class"] for x in p["probe_references"])
            / n,
            "uniform_chance": 1 / 8,
        }
    return {
        "per_source": result,
        "interpretation": (
            "Cached mean-feature separability diagnostic only; low accuracy does not "
            "prove encoder failure; probe is not unseen to parent"
        ),
        "gpu_model_forwards": 0,
        "neural_optimizer_updates": 0,
        "classical_classifier_fit": True,
        "independent_confirmation": False,
        "promote": False,
        "claim_sota": False,
    }


def worker(config, path):
    out = validate(config, True)
    _, plan, campaign = authorize(config, path)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only visibility required")
    require(os.environ.get("AGRIMOE_CPU_FEATURE_WORKER") == str(out), "Bounded launcher required")
    require(legacy.tree_digest() == config["source_tree_sha256"], "Source changed")
    require(read(out / "registration.json") == config, "Registration changed")
    fd = int(os.environ.get("AGRIMOE_CPU_FEATURE_LEASE_FD", "-1"))
    require(fd >= 0, "Inherited campaign lease required")
    inherited = os.fstat(fd)
    locked = (
        ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261020_v1/run.lock"
    ).stat()
    require(
        (inherited.st_dev, inherited.st_ino) == (locked.st_dev, locked.st_ino),
        "Inherited campaign lease differs",
    )
    pro = read(out / "provenance.json")
    require(
        pro["config_sha256"] == digest(path)
        and pro["plan_sha256"] == digest(plan)
        and pro["campaign_sha256"] == digest(campaign),
        "Authorization changed",
    )
    require(
        digest(config["input_pack"]["path"]) == config["input_pack"]["sha256"],
        "Input pack hash differs",
    )
    import torch

    torch.set_num_threads(1)
    require(not torch.cuda.is_initialized(), "Unexpected initialized CUDA context")
    pack = torch.load(config["input_pack"]["path"], map_location="cpu", weights_only=False)
    rows = extract_pack(pack)
    predictions = classify(rows)
    require(
        legacy.tree_digest() == config["source_tree_sha256"] and not torch.cuda.is_initialized(),
        "Source/CUDA state changed",
    )
    require(
        digest(config["input_pack"]["path"]) == config["input_pack"]["sha256"],
        "Input pack changed during audit",
    )
    seal_predictions_and_summarize(out, rows, predictions)
    # Arithmetic recheck only; do not claim an independent classifier implementation.
    for name, sha in read(out / "measurement_seal.json")["artifacts"].items():
        require(digest(out / name) == sha, "Seal changed")
    require(
        read(out / "result.json") == summarize(read(out / "private_predictions.json")),
        "Aggregate differs",
    )
    write(
        out / "completion_check.json",
        {
            "status": "CPU_FEATURE_AUDIT_COMPLETE",
            "independent_classifier_reimplementation": False,
            "cuda_initialized": False,
            "gpu_model_forwards": 0,
            "promote": False,
            "claim_sota": False,
        },
    )


def seal_predictions_and_summarize(out, rows, predictions):
    write(out / "private_features_labels.json", rows)
    write(out / "private_predictions.json", predictions)
    write(
        out / "measurement_seal.json",
        {
            "sealed_before_summary": True,
            "artifacts": {
                name: digest(out / name)
                for name in (
                    "registration.json",
                    "provenance.json",
                    "private_features_labels.json",
                    "private_predictions.json",
                )
            },
        },
    )
    write(out / "result.json", summarize(predictions))


def run(config, path):
    out = validate(config, True)
    ctrl, plan, campaign = authorize(config, path)
    for root, paths in (
        (ROOT, ["scripts", "agrimoe", "tests", "configs"]),
        (ctrl, ["program.md", "workflow.json", "plans"]),
    ):
        changes = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", *paths], cwd=root
        )
        require(not changes.strip(), "Commit reviewed source/registration first")
    require(
        legacy.tree_digest() == config["source_tree_sha256"] and not out.exists(),
        "Source/output not fresh",
    )
    # Conservatively count this registered CPU data audit as one campaign slot; no new ledger.
    with shared.campaign_slot(config, digest(path)) as lease:
        out.mkdir()
        write(out / "registration.json", config)
        write(
            out / "provenance.json",
            {
                "config_sha256": digest(path),
                "plan_sha256": digest(plan),
                "campaign_sha256": digest(campaign),
                "source_tree_sha256": legacy.tree_digest(),
                "reservation_sha256": digest(lease["reservation"]),
                "project_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                "controller_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ctrl, text=True
                ).strip(),
            },
        )
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in {
                "GITHUB_TOKEN",
                "GH_TOKEN",
                "OPENAI_API_KEY",
                "HF_TOKEN",
                "HUGGING_FACE_HUB_TOKEN",
            }
        }
        env.update(
            CUDA_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            AGRIMOE_CPU_FEATURE_WORKER=str(out),
            AGRIMOE_CPU_FEATURE_LEASE_FD=str(lease["fd"]),
        )
        command = [
            sys.executable,
            "-m",
            "scripts.audit_agrimoe_visual_features_v1",
            "--mode",
            "worker",
            "--config",
            str(path),
            "--config-sha256",
            digest(path),
        ]
        with (out / "run.log").open("x") as log:
            proc = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lease["fd"],),
            )
            try:
                code = proc.wait(timeout=min(120, max(0, lease["deadline"] - time.monotonic())))
            except BaseException as exc:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                write(
                    out / "failure.json", {"reason": type(exc).__name__, "automatic_retry": False}
                )
                raise
        if code != 0:
            write(
                out / "failure.json",
                {"reason": "worker_failed", "exit_code": code, "automatic_retry": False},
            )
            raise RuntimeError("CPU audit failed; preserve evidence, no retry")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate", "run", "worker"), default="validate")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256")
    args = parser.parse_args(argv)
    try:
        config = read(args.config)
        if args.mode != "validate":
            require(args.config_sha256 == digest(args.config), "Explicit config SHA required")
        if args.mode == "validate":
            validate(config)
            print("METADATA_VALID: no cache/model loaded; no execution authorization implied")
        elif args.mode == "run":
            run(config, args.config.resolve())
        else:
            worker(config, args.config.resolve())
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        parser.exit(1, f"CPU_FEATURE_AUDIT_FAILED: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
