"""Closed-by-default, fixed-checkpoint min_new_tokens=2 versus 1 comparison.

Code/output root is this isolated checkout; --asset-root is the original project
with immutable local assets. No files in the live training checkout are edited.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

from scripts.agrimoe_prefix_probe_protocol_v1 import digest, read, require, sha, write

ROOT = Path(__file__).resolve().parents[1]
TRIAL = "agrimoe_short_decode_20261028_v1"
TRIALS = (TRIAL, "agrimoe_short_decode_20261029_v2")
SEEDS = (20261053, 20261054)
GENERATION = {"max_new_tokens": 96, "do_sample": False, "batch_size": 1}
SCOPE = {
    "partition": "calibration",
    "sample_count": 2283,
    "development_historically_consumed": True,
    "optimizer_updates": 0,
    "backward_calls": 0,
    "test_native_access": False,
    "independent_confirmation": False,
    "automatic_next_stage": False,
}
SEALED = (
    "registration.json",
    "provenance.json",
    "selection.json",
    "request_trace.json",
    "private_predictions.json",
    "private_references.json",
    "runtime.json",
)


def validate(config, ready=False):
    require(
        config["schema"] == "agrimoe.short_decode.v1" and config["experiment_id"] in TRIALS,
        "Decode identity",
    )
    require(
        config["scope"] == SCOPE
        and config["generation"] == GENERATION
        and config["min_new_tokens"] == [2, 1]
        and all(type(v) is int for v in config["min_new_tokens"]),
        "Single-factor generation/scope contract",
    )
    require([r["seed"] for r in config["runs"]] == list(SEEDS), "Both fixed checkpoints required")
    require(
        config["budget"]
        == {
            "generation_requests": 9132,
            "stage2_forwards": 9132,
            "generation_lm_forwards_max": 876672,
            "optimizer_updates": 0,
            "backward_calls": 0,
            "automatic_retries": 0,
        },
        "Decode budget",
    )
    require(
        config["output_dir"] == "outputs/" + config["experiment_id"], "New decode output required"
    )
    out = ROOT / config["output_dir"]
    require(out.resolve() == out, "Output escape")
    r = config["resource"]
    require(r["max_concurrent_jobs"] == 1, "Single decode worker only")
    if ready:
        require(
            config["execution_enabled"] is True
            and config["approved_by_user"] is True
            and bool(config["authorization_reference"]),
            "GPU execution not authorized",
        )
        require(sha(config["source_tree_sha256"]), "Unfrozen source")
        from scripts.agrimoe_prefix_probe_protocol_v1 import gpu_uuid

        require(
            gpu_uuid(r["gpu_uuid"])
            and r["allocator_cap_bytes"] == 20 * 1024**3
            and r["minimum_free_bytes"] == 24000 * 1024**2
            and type(r["seconds"]) is int
            and r["seconds"] > 0,
            "Explicit GPU/wall budget required",
        )
    return out


def checked(root, specification):
    path = root / specification["path"]
    require(path.resolve() == path and path.is_file(), "Missing or redirected pinned asset")
    require(digest(path) == specification["sha256"], "Pinned asset hash mismatch")
    return path


@contextmanager
def original_asset_paths(asset_root):
    """Adapt only read-only legacy asset resolution, not its validation/algorithms."""
    from scripts import agrimoe_formal_residual_v1 as formal
    from scripts import audit_agrimoe_visual_margin_v1 as audit
    from scripts import diagnose_agrimoe_update_stability_v1 as legacy
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as source

    modules = (formal, legacy, source, audit)
    before = [module.ROOT for module in modules]
    try:
        for module in modules:
            module.ROOT = asset_root
        yield
    finally:
        for module, root in zip(modules, before):
            module.ROOT = root


def verify_parent_assets(original, asset_root):
    """Check the actual nested loader's pinned paths without constructing a model."""
    from scripts import agrimoe_direct_residual_protocol_v4 as old
    from scripts import audit_agrimoe_visual_margin_v1 as audit
    from scripts import diagnose_agrimoe_update_stability_v1 as legacy
    from scripts import tune_agrimoe_visual_margin_v1 as visual

    parent = read(checked(asset_root, original["parent_registration"]))
    old.validate(parent, True)
    with original_asset_paths(asset_root):
        paths = {name: legacy.checked(spec) for name, spec in parent["bindings"].items()}
        source = read(paths["source_config"])
        for name in ("parent", "vocabulary", "query_config", "moe_config"):
            visual.checked(source["inputs"][name])
        for name, expected in source["qwen"]["files"].items():
            legacy.checked({"path": str(Path(source["qwen"]["path"]) / name), "sha256": expected})
        audit.checked(parent["bindings"]["base_bank"])


def verify_run_assets(config, record, asset_root):
    from scripts import agrimoe_formal_residual_v1 as formal

    original_path = checked(asset_root, config["formal_registration"])
    original = read(original_path)
    trial = next(t for t in original["trials"] if t["seed"] == record["seed"])
    require(
        record["output_dir"] == original["output_root"] + "/" + trial["trial_id"],
        "Checkpoint run identity",
    )
    out = asset_root / record["output_dir"]
    with original_asset_paths(asset_root):
        formal.validate(original, ready=True)
        formal.verify(out, original, trial, digest(original_path))
    audit = read(checked(asset_root, record["audit"]))
    require(
        audit["status"] == "CPU_AUDIT_PASS"
        and audit["trial_id"] == trial["trial_id"]
        and audit["measurement_seal_sha256"] == digest(out / "measurement_seal.json"),
        "Independent source audit differs",
    )
    checkpoint = checked(asset_root, record["checkpoint"])
    require(
        checkpoint == out / "candidate.pt"
        and read(out / "measurement_seal.json")["artifacts"]["candidate.pt"]
        == record["checkpoint"]["sha256"],
        "Fixed-final candidate binding",
    )
    return original, out


def preflight(config, asset_root):
    """CPU only: verify all prior evidence and select the whole original cohort."""
    from agrimoe.data.mmap_cache import load_private_mmap_cache

    checked(ROOT, config["scorer"])
    originals = [verify_run_assets(config, r, asset_root) for r in config["runs"]]
    verified_parents = set()
    for registration, _ in originals:
        identity = (
            registration["parent_registration"]["path"],
            registration["parent_registration"]["sha256"],
        )
        if identity not in verified_parents:
            verify_parent_assets(registration, asset_root)
            verified_parents.add(identity)
    original = originals[0][0]
    require(
        all(c["cache"] == original["cache"] for c, _ in originals), "Cache differs across seeds"
    )
    cache = load_private_mmap_cache(checked(asset_root, original["cache"]))
    require(
        set(cache) == {"format_version", "provenance", "train", "calibration"}
        and len(cache["train"]) == 23999
        and len(cache["calibration"]) == 2283
        and cache["provenance"]["selection"]["sealed_test_used"] is False,
        "Data boundary",
    )
    samples = list(cache["calibration"])
    from scripts.agrimoe_formal_residual_v1 import reference_rows

    refs = reference_rows(samples)
    for _, out in originals:
        require(
            read(out / "private_references.json") == refs, "Original reference identity differs"
        )
    ids = [str(s.stage2.sample_id) for s in samples]
    require(len(ids) == len(set(ids)) == 2283, "Whole source-ordered cohort required")
    return samples, refs


def prompt_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def restore_bank(model, bank):
    import torch

    state = model.state_dict()
    require(bank and set(bank) <= set(state), "Checkpoint topology")
    require(
        all(
            v.shape == state[n].shape
            and v.dtype == state[n].dtype
            and bool(torch.isfinite(v).all())
            for n, v in bank.items()
        ),
        "Checkpoint shape/dtype/finite",
    )
    model.load_state_dict(bank, strict=False)
    require(
        all(torch.equal(model.state_dict()[n].cpu(), v) for n, v in bank.items()), "Exact restore"
    )
    model.requires_grad_(False).eval()


def load_model(config, record, asset_root):
    import torch

    from scripts import agrimoe_direct_residual_protocol_v4 as old
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import no_setup_forwards
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint
    from scripts.run_agrimoe_track_b import seed_everything

    original, original_out = verify_run_assets(config, record, asset_root)
    parent = read(checked(asset_root, original["parent_registration"]))
    old.validate(parent, True)
    seed_everything(record["seed"])
    with original_asset_paths(asset_root):
        model, base, collator, unused, crop, blind = old.shared.load_parent(parent)
    del unused
    expected_initial = read(original_out / "runtime.json")["arms"]["candidate"]["initial_full"]
    require(
        fingerprint(model.state_dict()) == expected_initial,
        "Original full initialization differs; no generation allowed",
    )
    saved = torch.load(
        checked(asset_root, record["checkpoint"]), map_location="cpu", weights_only=False
    )
    bank = saved["trainable_model"]
    require(set(bank) == set(base), "Candidate small-bank topology differs")
    with no_setup_forwards():
        restore_bank(model, bank)
    del saved, bank, base
    return model, collator, crop, blind


def collect_pair(
    model,
    samples,
    make_batch,
    guard,
    expected,
    observed,
    seed,
    device="cuda:0",
    controls=None,
    on_progress=None,
):
    """All inputs/checkpoint/prompt identical, only the registered scalar varies."""
    import torch

    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint
    from scripts.run_agrimoe_track_b import seed_everything

    require(len(expected) == len(samples), "Replay row count")
    model.requires_grad_(False).eval()
    before = fingerprint(model.state_dict())
    settings = controls(model) if controls else None
    raw, prompts = {}, []
    for minimum in (2, 1):
        seed_everything(seed)
        if on_progress:
            on_progress(minimum, 0)
        rows = []
        for i, sample in enumerate(samples):
            batch = make_batch(sample)
            require(batch.answers == ("__INFERENCE_ONLY__",), "Answer passed to generation")
            ph = prompt_hash(batch.questions[0])
            if minimum == 2:
                prompts.append({"sample_id": sample.stage2.sample_id, "prompt_sha256": ph})
            else:
                require(
                    prompts[i] == {"sample_id": sample.stage2.sample_id, "prompt_sha256": ph},
                    "Paired prompt changed",
                )
            guard(model)
            observed.begin("gen", f"seed{seed}_min{minimum}", "correct", i)
            context = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if str(device).startswith("cuda")
                else nullcontext()
            )
            with torch.no_grad(), context:
                answer = model.generate(batch, max_new_tokens=96, min_new_tokens=minimum)
            observed.end()
            require(len(answer) == 1 and isinstance(answer[0], str), "Generation shape")
            rows.append({"sample_id": sample.stage2.sample_id, "prediction": answer[0]})
            if on_progress and ((i + 1) % 25 == 0 or i + 1 == len(samples)):
                on_progress(minimum, i + 1)
        guard(model)
        require(
            not any(p.requires_grad or p.grad is not None for p in model.parameters()),
            "Generation acquired gradients",
        )
        require(not any(m.training for m in model.modules()), "Model mode changed")
        require((controls(model) if controls else None) == settings, "Runtime controls changed")
        require(fingerprint(model.state_dict()) == before, "Frozen model changed")
        if minimum == 2:
            require(rows == expected, "Original min2 replay differs; intervention blocked")
        raw[f"seed{seed}_min{minimum}"] = rows
    return (
        raw,
        prompts,
        {
            "before": before,
            "after": fingerprint(model.state_dict()),
            "controls_before": settings,
            "controls_after": controls(model) if controls else None,
        },
    )


def trace_budget(trace, seeds=SEEDS, count=2283):
    expected = [(f"seed{seed}_min{m}", i) for seed in seeds for m in (2, 1) for i in range(count)]
    require(len(trace) == len(expected), "Request count")
    for row, (arm, position) in zip(trace, expected):
        require(
            row["kind"] == "gen"
            and row["arm"] == arm
            and row["condition"] == "correct"
            and row["position"] == position
            and type(row["stage2"]) is int
            and row["stage2"] == 1
            and type(row["lm"]) is int
            and 1 <= row["lm"] <= 96,
            "Unexpected request/work",
        )
    return {
        "generation_requests": len(trace),
        "stage2_forwards": len(trace),
        "generation_lm_forwards": sum(r["lm"] for r in trace),
        "optimizer_updates": 0,
        "backward_calls": 0,
    }


def controller_binding(config, config_sha, asset_root):
    controller = asset_root.parent / "autoresearch"
    path = (asset_root / config["controller_plan"]).resolve()
    require(path.parent == controller / "plans", "Controller plan escape")
    plan = read(path)
    require(
        plan["execution_enabled"] is True
        and plan["approved_by_user"] is True
        and plan["runtime_registration_sha256"] == config_sha
        and plan["source_tree_sha256"] == config["source_tree_sha256"]
        and plan["resource"] == config["resource"]
        and plan["test_native_access"] is False,
        "Controller execution not authorized",
    )
    return {
        "controller_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=controller, text=True
        ).strip(),
        "controller_plan_sha256": digest(path),
    }


def worker(config, path, asset_root):
    import torch

    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest
    from scripts.train_agrimoe_mean_residual_v1 import Requests

    out = validate(config, True)
    require(
        os.environ.get("AGRIMOE_DECODE_WORKER") == str(out)
        and os.environ.get("CUDA_VISIBLE_DEVICES") == config["resource"]["gpu_uuid"],
        "Launcher required",
    )
    fd = int(os.environ.get("AGRIMOE_DECODE_LEASE_FD", "-1"))
    require(fd >= 0, "Inherited lease required")
    held, wanted = os.fstat(fd), (out / "launcher.lock").stat()
    require((held.st_dev, held.st_ino) == (wanted.st_dev, wanted.st_ino), "Lease inode")
    require(
        digest(path) == digest(out / "registration.json")
        and tree_digest() == config["source_tree_sha256"],
        "Frozen config/source changed",
    )
    pro = read(out / "provenance.json")
    require(
        all(pro[k] == v for k, v in controller_binding(config, digest(path), asset_root).items()),
        "Controller provenance changed",
    )
    props = torch.cuda.get_device_properties(0)
    require(
        torch.cuda.device_count() == 1
        and normalized_uuid(props.uuid) == config["resource"]["gpu_uuid"],
        "Actual GPU",
    )
    torch.cuda.set_per_process_memory_fraction(
        config["resource"]["allocator_cap_bytes"] / props.total_memory
    )
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(1)
    samples, refs = preflight(config, asset_root)
    raw, selections, banks, trace = {}, {}, {}, []
    for record in config["runs"]:
        model, collator, crop, blind = load_model(config, record, asset_root)
        _, original_out = verify_run_assets(config, record, asset_root)
        expected = read(original_out / "private_predictions.json")["candidate_correct"]

        def batch(sample, collate=collator, condition=crop, contract=blind):
            value = collate(condition.base.blind([sample])).to("cuda:0")
            contract.assert_label_blind(value)
            require(
                torch.equal(value.stage2.visual_tokens[0].cpu(), sample.stage2.visual_tokens),
                "Conditioned visual changed",
            )
            return value

        with Requests(model, out / f"partial_trace_seed{record['seed']}.json") as observed:
            from agrimoe.data.stage4_cache import atomic_write_json
            from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract

            def progress(minimum, completed):
                state = {
                    "seed": record["seed"],
                    "min_new_tokens": minimum,
                    "completed": completed,
                    "total": len(samples),
                }
                atomic_write_json(out / "progress.json", state)
                print(json.dumps(state, sort_keys=True), flush=True)

            generated, selected, bank = collect_pair(
                model,
                samples,
                batch,
                crop.mode_guard,
                expected,
                observed,
                record["seed"],
                controls=runtime_contract,
                on_progress=progress,
            )
            trace.extend(observed.records)
        raw.update(generated)
        selections[str(record["seed"])] = selected
        banks[str(record["seed"])] = bank
        del observed, batch, model, collator, crop, blind
        gc.collect()
        torch.cuda.empty_cache()
    runtime = {
        **trace_budget(trace),
        "banks": banks,
        "gpu_uuid": config["resource"]["gpu_uuid"],
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    for name, value in (
        ("selection.json", selections),
        ("private_predictions.json", raw),
        ("private_references.json", refs),
        ("request_trace.json", trace),
        ("runtime.json", runtime),
    ):
        write(out / name, value)
    require(tree_digest() == config["source_tree_sha256"], "Source changed during run")
    write(
        out / "measurement_seal.json",
        {"sealed_before_scoring": True, "artifacts": {name: digest(out / name) for name in SEALED}},
    )


def launch(config, path, asset_root, uuid):
    import fcntl

    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_update_stability_v1 import tree_digest
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    out = validate(config, True)
    require(uuid == config["resource"]["gpu_uuid"], "Explicit GPU UUID required")
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    require(tree_digest() == config["source_tree_sha256"], "Source not frozen")
    bound = controller_binding(config, digest(path), asset_root)
    _clean_git(asset_root.parent / "autoresearch", [config["controller_plan"].split("/", 2)[-1]])
    check_gpu_resource(
        {
            "gpu_uuid": uuid,
            "min_free_bytes": config["resource"]["minimum_free_bytes"],
            "require_no_compute_apps": False,
        }
    )
    require(not out.exists(), "No overwrite/retry")
    out.mkdir(parents=True)
    (out / "registration.json").write_bytes(path.read_bytes())
    write(
        out / "provenance.json",
        {
            **bound,
            "config_sha256": digest(path),
            "source_tree_sha256": tree_digest(),
            "asset_root": str(asset_root),
            "project_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
        },
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {"GITHUB_TOKEN", "GH_TOKEN", "OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
    }
    env.update(
        CUDA_VISIBLE_DEVICES=uuid,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        AGRIMOE_DECODE_WORKER=str(out),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scripts.compare_agrimoe_short_decode_v1",
        "--mode",
        "worker",
        "--config",
        str(path),
        "--config-sha256",
        digest(path),
        "--asset-root",
        str(asset_root),
    ]
    start = time.monotonic()
    code = None
    try:
        with (out / "launcher.lock").open("x") as lease, (out / "run.log").open("x") as log:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            env["AGRIMOE_DECODE_LEASE_FD"] = str(lease.fileno())
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lease.fileno(),),
            )
            try:
                code = proc.wait(
                    timeout=max(0, config["resource"]["seconds"] - (time.monotonic() - start))
                )
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                code = proc.returncode
                raise
    finally:
        elapsed = time.monotonic() - start
        good = (
            code == 0
            and elapsed <= config["resource"]["seconds"]
            and (out / "measurement_seal.json").exists()
        )
        receipt = {
            "config_sha256": digest(path),
            "exit_code": code,
            "elapsed_seconds": elapsed,
            "launcher_succeeded": good,
            "provenance_sha256": digest(out / "provenance.json"),
        }
        if (out / "measurement_seal.json").exists():
            receipt["measurement_seal_sha256"] = digest(out / "measurement_seal.json")
        if not good:
            write(out / "failure.json", {"exit_code": code, "automatic_retry": False})
        write(out / "completion_receipt.json", receipt)
    require(good, "Worker failed or incomplete; no automatic retry")


def verify_measurement(config, path, out):
    require(not (out / "failure.json").exists(), "Failed decode run")
    require(
        read(out / "registration.json") == config
        and digest(out / "registration.json") == digest(path),
        "Registration mismatch",
    )
    seal = read(out / "measurement_seal.json")
    receipt = read(out / "completion_receipt.json")
    pro = read(out / "provenance.json")
    require(
        seal["sealed_before_scoring"] is True and set(seal["artifacts"]) == set(SEALED),
        "Seal fields",
    )
    require(
        all(digest(out / name) == value for name, value in seal["artifacts"].items()),
        "Sealed artifact changed",
    )
    require(
        receipt["launcher_succeeded"] is True
        and receipt["exit_code"] == 0
        and receipt["config_sha256"] == digest(path)
        and receipt["measurement_seal_sha256"] == digest(out / "measurement_seal.json")
        and receipt["provenance_sha256"] == digest(out / "provenance.json")
        and type(receipt["elapsed_seconds"]) in (int, float)
        and math.isfinite(receipt["elapsed_seconds"])
        and 0 <= receipt["elapsed_seconds"] <= config["resource"]["seconds"],
        "Launcher receipt",
    )
    require(
        pro["config_sha256"] == digest(path)
        and pro["source_tree_sha256"] == config["source_tree_sha256"],
        "Provenance",
    )


def format_diagnostics(rows):
    """Post-seal counts only; never use a gold label to choose decoding inputs."""
    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer

    counts = {
        "binary_reference_n": 0,
        "binary_exact": 0,
        "binary_correct_first_word_with_extra_tokens": 0,
        "empty_normalized_prediction": 0,
    }
    for row in rows:
        pred = normalize_vqa_answer(row["prediction"])
        gold = normalize_vqa_answer(row["reference"])
        counts["empty_normalized_prediction"] += int(not pred)
        if (
            row["dataset"] == "plantexpertvqa"
            and row["answer_mode"] == "short"
            and gold in ("yes", "no")
        ):
            counts["binary_reference_n"] += 1
            counts["binary_exact"] += int(pred == gold)
            counts["binary_correct_first_word_with_extra_tokens"] += int(
                len(pred.split()) > 1 and pred.split()[0] == gold
            )
    return counts


def audit(config, path, asset_root):
    require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU audit visibility")
    out = validate(config, True)
    verify_measurement(config, path, out)
    require(not (out / "audit_summary.json").exists(), "Audit result already exists")
    samples, refs = preflight(config, asset_root)
    require(read(out / "private_references.json") == refs, "Pinned references changed")
    selections = read(out / "selection.json")
    raw = read(out / "private_predictions.json")
    expected_groups = {f"seed{s}_min{m}" for s in SEEDS for m in (2, 1)}
    require(
        set(raw) == expected_groups and set(selections) == {str(s) for s in SEEDS},
        "Groups incomplete",
    )
    runtime = read(out / "runtime.json")
    budget = trace_budget(read(out / "request_trace.json"))
    require(
        all(runtime[k] == v for k, v in budget.items())
        and runtime["gpu_uuid"] == config["resource"]["gpu_uuid"]
        and runtime["peak_reserved_bytes"] <= config["resource"]["allocator_cap_bytes"],
        "Runtime budget",
    )
    from scripts.agrimoe_development_repair import sanitize_sample

    expected_selection = [
        {
            "sample_id": s.stage2.sample_id,
            "prompt_sha256": prompt_hash(sanitize_sample(s, format_question=True).question),
        }
        for s in samples
    ]
    for record in config["runs"]:
        seed = record["seed"]
        bank = runtime["banks"][str(seed)]
        require(
            bank["before"] == bank["after"]
            and sha(bank["before"])
            and bank["controls_before"] == bank["controls_after"],
            "Frozen fingerprint/controls",
        )
        require(selections[str(seed)] == expected_selection, "Prompt/order identity")
        _, original_out = verify_run_assets(config, record, asset_root)
        require(
            raw[f"seed{seed}_min2"]
            == read(original_out / "private_predictions.json")["candidate_correct"],
            "Original min2 replay",
        )
        for minimum in (2, 1):
            rows = raw[f"seed{seed}_min{minimum}"]
            require(
                len(rows) == len(refs)
                and all(
                    set(r) == {"sample_id", "prediction"}
                    and r["sample_id"] == ref["sample_id"]
                    and isinstance(r["prediction"], str)
                    for r, ref in zip(rows, refs)
                ),
                "Prediction/order identity",
            )
    from scripts.aggregate_agrimoe_direct_residual_formal_v1 import compact_metrics
    from scripts.evaluate_uft_r2s_w24_development_answer_modes import grouped_metrics

    result = {
        "status": "CPU_AUDIT_PASS",
        "schema": "agrimoe.short_decode.result.v1",
        "budget": budget,
        "per_seed": {},
        "config_sha256": digest(path),
        "measurement_seal_sha256": digest(out / "measurement_seal.json"),
        "independent_confirmation": False,
        "promote": False,
        "claim_sota": False,
        "automatic_next_stage": False,
        "limitation": "CPU receipts and frozen fingerprint, not independent full GPU replay",
    }
    for seed in SEEDS:
        metrics, formats = {}, {}
        for minimum in (2, 1):
            rows = [
                {**ref, "prediction": r["prediction"]}
                for r, ref in zip(raw[f"seed{seed}_min{minimum}"], refs)
            ]
            metrics[str(minimum)] = compact_metrics(grouped_metrics(rows))
            formats[str(minimum)] = format_diagnostics(rows)
        a, b = metrics["2"]["primary"], metrics["1"]["primary"]
        result["per_seed"][str(seed)] = {
            "metrics": metrics,
            "format_diagnostics": formats,
            "min1_minus_min2": {
                "macro_dataset_task": b["macro_dataset_task"] - a["macro_dataset_task"],
                "dataset": {k: b["dataset"][k] - v for k, v in a["dataset"].items()},
            },
        }
        # Subset is defined by the original input answer_mode, never gold-answer length.
        plant_short = [
            i
            for i, r in enumerate(refs)
            if r["dataset"] == "plantexpertvqa" and r["answer_mode"] == "short"
        ]
        from agrimoe.evaluation.formal_vlm import score_prediction_rows

        short = {
            str(m): score_prediction_rows(
                [
                    {**refs[i], "prediction": raw[f"seed{seed}_min{m}"][i]["prediction"]}
                    for i in plant_short
                ]
            )["micro"]
            for m in (2, 1)
        }
        result["per_seed"][str(seed)]["plant_short"] = short
        result["per_seed"][str(seed)]["min1_minus_min2"]["plant_short_task_correct"] = (
            short["1"]["task_correct"] - short["2"]["task_correct"]
        )
    result["diagnostic_checks"] = {
        "both_seed_plant_short_improved": all(
            v["min1_minus_min2"]["plant_short_task_correct"] > 0
            for v in result["per_seed"].values()
        ),
        "no_cddm_task_drop_over_02": all(
            v["metrics"]["1"]["primary"]["dataset_task"][k] >= score - 0.02
            for v in result["per_seed"].values()
            for k, score in v["metrics"]["2"]["primary"]["dataset_task"].items()
            if k.startswith("cddm::")
        ),
        "no_empty_output_increase": all(
            v["format_diagnostics"]["1"]["empty_normalized_prediction"]
            <= v["format_diagnostics"]["2"]["empty_normalized_prediction"]
            for v in result["per_seed"].values()
        ),
    }
    write(out / "audit_summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("validate", "preflight", "run", "worker", "audit"), default="validate"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, default=ROOT)
    parser.add_argument("--config-sha256")
    parser.add_argument("--authorize-gpu-uuid")
    args = parser.parse_args(argv)
    path = args.config.resolve()
    asset_root = args.asset_root.resolve()
    config = read(path)
    validate(config, args.mode in ("run", "worker", "audit"))
    if args.mode == "validate":
        print("METADATA_VALID; no asset/model opened")
        return
    require(args.config_sha256 == digest(path), "Explicit config SHA required")
    if args.mode == "preflight":
        samples, _ = preflight(config, asset_root)
        print(f"CPU_PREFLIGHT_PASS: {len(samples)} rows; no model loaded")
    elif args.mode == "run":
        launch(config, path, asset_root, args.authorize_gpu_uuid)
    elif args.mode == "worker":
        worker(config, path, asset_root)
    else:
        audit(config, path, asset_root)
        print("CPU_AUDIT_PASS; no automatic SFT/DPO/GRPO")


if __name__ == "__main__":
    main()
