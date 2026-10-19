"""Bounded, Train-only single-step diagnostic. Validation never loads model weights."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"control": 1e-4, "candidate": 1e-5}
CONDITIONS = ("correct", "zero_visual", "wrong_visual")
BUDGET = {
    "optimizer_updates": 2,
    "backward_calls": 4,
    "training_stage2_sample_forwards": 8,
    "training_teacher_forced_sample_forwards": 16,
    "pair_evaluation_stage2_sample_forwards": 56,
    "pair_evaluation_teacher_forced_sample_forwards": 112,
    "fresh_generations": 0,
}
MEASUREMENT_ORDER = ("correct", "correct_replay", "zero_visual", "wrong_visual")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def tree_digest():
    h = hashlib.sha256()
    for directory in ("scripts", "agrimoe", "tests"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            h.update(str(path.relative_to(ROOT)).encode() + b"\0")
            h.update(digest(path).encode())
    return h.hexdigest()


def checked(spec, verify=True):
    require(isinstance(spec, dict) and set(spec) == {"path", "sha256"}, "invalid binding")
    path = (ROOT / spec["path"]).resolve()
    require(path.is_file(), "missing registered asset: " + str(path))
    require(isinstance(spec["sha256"], str) and len(spec["sha256"]) == 64, "missing SHA256")
    if verify:
        require(digest(path) == spec["sha256"], "asset SHA mismatch: " + str(path))
    return path


def validate(config, verify=False):
    require(config.get("schema") == "agrimoe.update_stability.v1", "wrong schema")
    require(
        config.get("budget") == BUDGET and config.get("learning_rates") == ARMS,
        "fixed budget/learning rates required",
    )
    require(
        config.get("timeout_seconds") == 1800 and config.get("max_retries") == 0,
        "fixed timeout/no-retry contract required",
    )
    require(
        config.get("scope")
        == {
            "train_only": True,
            "promote": False,
            "formal_test_used": False,
            "native_references_read": False,
        },
        "wrong scope",
    )
    require(
        config.get("replay_atol") == 1e-5 and config.get("replay_rtol") == 1e-5,
        "fixed replay tolerance required",
    )
    out = (ROOT / config["output_dir"]).resolve()
    require(
        out.parent == ROOT / "outputs" and out.name.startswith("agrimoe_update_stability_"),
        "new dedicated output directory required",
    )
    expected = {
        "pair_code",
        "crop_code",
        "blind_code",
        "selection",
        "parent",
        "train_pack",
        "source_config",
        "optimizer_audit",
        "base_bank",
    }
    require(set(config["bindings"]) == expected, "binding names differ")
    paths = {k: checked(v, verify) for k, v in config["bindings"].items()}
    source = read(paths["source_config"])
    for key in ("parent", "vocabulary", "query_config", "moe_config"):
        checked(source["inputs"][key], verify)
    for name, sha in source["qwen"]["files"].items():
        checked({"path": str(Path(source["qwen"]["path"]) / name), "sha256": sha}, verify)
    if verify:
        require(tree_digest() == config["source_tree_sha256"], "source tree differs")
    return paths, source, out


def fingerprint(state):
    import torch

    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        h.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def audited_update(model, optimizer, names, losses):
    """Exactly two scalar micro-loss backwards and one fresh-optimizer step."""
    import torch

    parameters = dict(model.named_parameters())
    require(
        names and len(names) == len(set(names)) and set(names) <= parameters.keys(),
        "invalid active parameter names",
    )
    require(
        {n for n, p in parameters.items() if p.requires_grad} == set(names),
        "trainable parameter whitelist differs",
    )
    optimized = [p for group in optimizer.param_groups for p in group["params"]]
    require(
        len(optimized) == len(names)
        and {id(p) for p in optimized} == {id(parameters[n]) for n in names},
        "optimizer whitelist differs",
    )
    require(not optimizer.state, "fresh optimizer required")
    frozen = {n: t for n, t in model.state_dict().items() if n not in names}
    frozen_sha = fingerprint(frozen)
    before = {n: parameters[n].detach().cpu().clone() for n in names}
    for p in parameters.values():
        p.grad = None
    count = 0
    values = []
    for loss in losses():
        require(count < 2, "backward budget exceeded")
        require(loss.ndim == 0 and bool(torch.isfinite(loss)), "nonfinite/scalar loss required")
        values.append(float(loss.detach()))
        (loss / 2).backward()
        count += 1
    require(count == 2, "exactly two micro-losses required")
    require(
        all(p.grad is None for n, p in parameters.items() if n not in names),
        "frozen gradient detected",
    )
    gradients = [p for p in optimized if p.grad is not None]
    require(
        gradients and all(bool(torch.isfinite(p.grad).all()) for p in gradients),
        "missing/nonfinite active gradient",
    )
    unused = [n for n in names if parameters[n].grad is None]
    norm = float(torch.nn.utils.clip_grad_norm_(optimized, 1.0, error_if_nonfinite=True))
    after_clip = math.sqrt(sum(float(p.grad.detach().double().square().sum()) for p in gradients))
    optimizer.step()
    require(all(bool(torch.isfinite(p).all()) for p in optimized), "nonfinite updated parameters")
    require(
        fingerprint({n: t for n, t in model.state_dict().items() if n not in names}) == frozen_sha,
        "frozen state changed",
    )
    delta_sq = base_sq = 0.0
    changed = elements = 0
    for n in names:
        current = parameters[n].detach().cpu()
        require(current.dtype == before[n].dtype, "active dtype changed")
        if n in unused:
            require(torch.equal(current, before[n]), "parameter without gradient changed")
        delta_sq += float((current.double() - before[n].double()).square().sum())
        base_sq += float(before[n].double().square().sum())
        changed += int((current != before[n]).sum())
        elements += current.numel()
    state_dtypes = set()
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                require(bool(torch.isfinite(value).all()), "nonfinite optimizer state")
                state_dtypes.add(str(value.dtype))
    return {
        "backward_calls": count,
        "optimizer_updates": 1,
        "micro_losses": values,
        "grad_norm_before_clip": norm,
        "grad_norm_after_clip": after_clip,
        "parameter_update_l2": math.sqrt(delta_sq),
        "relative_update_l2": math.sqrt(delta_sq / base_sq) if base_sq else None,
        "changed_element_fraction": changed / elements,
        "parameter_dtypes": sorted({str(p.dtype) for p in optimized}),
        "gradient_dtypes": sorted({str(p.grad.dtype) for p in gradients}),
        "parameters_without_gradient": unused,
        "optimizer_state_dtypes": sorted(state_dtypes),
        "frozen_invariant": True,
    }


def loss_from_rows(rows):
    require(len(rows) == 2, "two source matrices required")
    values = []
    for row in rows:
        m = row["matrix"]
        require(len(m) == 2 and all(len(r) == 2 for r in m), "matrix shape differs")
        require(
            all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                for r in m
                for x in r
            ),
            "nonfinite matrix",
        )
        values.append((m[0][0] + m[1][1]) / 2)
    return sum(values) / 2


def validate_baseline(before, config):
    require(set(before) == set(MEASUREMENT_ORDER), "baseline conditions differ")
    for rows in before.values():
        loss_from_rows(rows)
    # Compare cells, not only means: opposite replay errors must not cancel.
    for left, right in zip(before["correct"], before["correct_replay"]):
        for a, b in zip(left["matrix"], right["matrix"]):
            require(
                all(
                    math.isclose(x, y, abs_tol=config["replay_atol"], rel_tol=config["replay_rtol"])
                    for x, y in zip(a, b)
                ),
                "baseline replay differs",
            )


def measure_before_update(evaluate, config):
    before = {c: evaluate("correct" if c == "correct_replay" else c) for c in MEASUREMENT_ORDER}
    validate_baseline(before, config)
    return before


def summarize(measurements, config):
    require(set(measurements) == set(ARMS), "measurement arms differ")
    result = {}
    for arm in ARMS:
        data = measurements[arm]
        validate_baseline(data["before"], config)
        require(set(data["after"]) == set(CONDITIONS), "measurement conditions differ")
        for rows in data["after"].values():
            loss_from_rows(rows)
        before = loss_from_rows(data["before"]["correct"])
        replay = loss_from_rows(data["before"]["correct_replay"])
        after = loss_from_rows(data["after"]["correct"])
        result[arm] = {
            "before_crop_ce": before,
            "replay_crop_ce": replay,
            "after_crop_ce": after,
            "delta": after - before,
        }
    require(
        math.isclose(
            result["control"]["before_crop_ce"],
            result["candidate"]["before_crop_ce"],
            rel_tol=config["replay_rtol"],
            abs_tol=config["replay_atol"],
        ),
        "independent arm baselines differ",
    )
    gain = result["control"]["delta"] - result["candidate"]["delta"]
    tolerance = config["replay_atol"] + config["replay_rtol"] * max(
        abs(result[a]["before_crop_ce"]) for a in ARMS
    )
    return {
        "arms": result,
        "candidate_delta_advantage": gain,
        "supports_one_step_lr_sensitivity": gain > tolerance,
        "promote": False,
        "independent_confirmation": False,
    }


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worker(config):
    import torch

    from scripts.run_agrimoe_track_b import seed_everything

    paths, source, out = validate(config, verify=True)
    resource = config["resource"]
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == resource["gpu_uuid"], "GPU visibility differs"
    )
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    check_gpu_resource(
        resource
    )  # Before CUDA context creation: do not count this worker as an occupant.
    require(torch.cuda.device_count() == 1, "exactly one authorized GPU required")
    from scripts.diagnose_agrimoe_supervision import normalized_uuid

    require(
        normalized_uuid(torch.cuda.get_device_properties(0).uuid) == resource["gpu_uuid"],
        "actual GPU UUID differs",
    )
    pair = load_module("stability_pair", paths["pair_code"])
    crop = load_module("stability_crop", paths["crop_code"])
    blind = load_module("stability_blind", paths["blind_code"])
    # Resource policy is supplied by the new registration, not inherited authorization.
    cap = resource["cuda_allocator_cap_bytes"]
    require(0 < cap < torch.cuda.get_device_properties(0).total_memory, "invalid allocator cap")
    torch.cuda.set_per_process_memory_fraction(
        cap / torch.cuda.get_device_properties(0).total_memory
    )
    prepared = read(paths["selection"])
    records = prepared["selection"]["records"]
    indices = prepared["selection"]["indices"]
    require(
        len(records) == len(indices) == 4 and len(set(indices)) == 4,
        "four fixed Train rows required",
    )
    pack = torch.load(paths["train_pack"], map_location="cpu", weights_only=False)
    samples = [pack["train"][i] for i in indices]
    require(
        [crop.base.science.sample_id(s) for s in samples] == [r["sample_id"] for r in records],
        "Train identities differ",
    )
    require(all(s.answer == r["answer"] for s, r in zip(samples, records)), "Train answers differ")
    require(
        all(
            records[a]["source"] == records[b]["source"]
            and records[a]["entity"] != records[b]["entity"]
            for a, b in pair.PAIRS
        ),
        "invalid source pairing",
    )
    model, bank, collator = crop.shared.build(
        {"checkpoint": paths["base_bank"], "optimizer_audit": paths["optimizer_audit"]},
        source,
        {"parent": config["bindings"]["base_bank"], "adapted": config["bindings"]["base_bank"]},
    )
    del bank, pack
    crop.disable_language_checkpointing(model)
    initial = torch.load(paths["parent"], map_location="cpu", weights_only=False)["trainable_model"]
    names = read(paths["optimizer_audit"])["trainable_names"]
    counts = {key: 0 for key in BUDGET}
    all_measurements = {}
    initial_fingerprint = None
    initial_frozen = None

    def evaluate(condition):
        rows = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for indices in pair.PAIRS:
                m = pair.matrix_forward(
                    model,
                    collator,
                    pair.pair_views(crop, samples, indices, condition),
                    [samples[i].answer for i in indices],
                    [contracts[i] for i in indices],
                    crop,
                    blind,
                    counts,
                )
                rows.append({"matrix": m.float().cpu().tolist()})
        return rows

    for arm, lr in ARMS.items():
        model.requires_grad_(False)
        for parameter in model.parameters():
            parameter.grad = None
        model.load_state_dict(initial, strict=False)
        require(
            all(torch.equal(model.state_dict()[n].cpu(), t) for n, t in initial.items()),
            "small parent restore differs",
        )
        active = crop.activate_bridge(model, names, initial)
        crop.mode_guard(model)
        seed_everything(20261019)
        start = fingerprint({n: model.state_dict()[n] for n in active})
        frozen = {n: t for n, t in model.state_dict().items() if n not in active}
        frozen_start = fingerprint(frozen)
        require(initial_fingerprint in (None, start), "active arm reset differs")
        require(initial_frozen in (None, frozen_start), "frozen arm reset differs")
        initial_fingerprint, initial_frozen = start, frozen_start
        contracts = [
            crop.base.token_contract(
                model.tokenizer, s.answer, r["entity"], model.max_answer_tokens
            )
            for s, r in zip(samples, records)
        ]
        # Baseline replay is checked before constructing an optimizer; no fake after-state.
        before = measure_before_update(evaluate, config)
        optimizer = torch.optim.AdamW(
            [dict(model.named_parameters())[n] for n in active],
            lr=lr,
            weight_decay=0.01,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        def losses():
            for indices in pair.PAIRS:
                with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    matrix = pair.matrix_forward(
                        model,
                        collator,
                        pair.pair_views(crop, samples, indices, "correct"),
                        [samples[i].answer for i in indices],
                        [contracts[i] for i in indices],
                        crop,
                        blind,
                        counts,
                        training=True,
                    )
                    loss, _ = pair.objective(matrix, "crop_ce")
                yield loss

        update = audited_update(model, optimizer, active, losses)
        counts["optimizer_updates"] += 1
        counts["backward_calls"] += 2
        after = {c: evaluate(c) for c in CONDITIONS}
        require(
            fingerprint({n: t for n, t in model.state_dict().items() if n not in active})
            == frozen_start,
            "evaluation changed frozen state",
        )
        all_measurements[arm] = {
            "before": before,
            "after": after,
            "update": update,
            "initial_active_sha256": start,
            "initial_frozen_sha256": frozen_start,
        }
        torch.save(
            {"trainable_model": {n: model.state_dict()[n].detach().cpu() for n in initial}},
            out / (arm + ".pt"),
        )
        del optimizer
    require(counts == BUDGET, "actual operation counts differ")
    validate(config, verify=True)
    write(out / "measurements.json", all_measurements)
    write(out / "actual_budget.json", counts)
    artifacts = (
        "registration.json",
        "measurements.json",
        "actual_budget.json",
        "control.pt",
        "candidate.pt",
    )
    write(
        out / "measurement_seal.json",
        {
            "sealed_before_summary": True,
            "artifacts": {name: digest(out / name) for name in artifacts},
        },
    )
    write(out / "result.json", summarize(all_measurements, config))


def run(config, path, authorize):
    require(
        config.get("execution_enabled") is True and config.get("approved_by_user") is True,
        "execution is disabled or not approved",
    )
    resource = config["resource"]
    require(
        isinstance(authorize, str)
        and authorize.startswith("GPU-")
        and authorize == resource.get("gpu_uuid"),
        "explicit GPU UUID authorization required",
    )
    require(
        resource.get("min_free_bytes", 0) >= 24000 * 1024**2
        and resource.get("cuda_allocator_cap_bytes") == 20 * 1024**3
        and type(resource.get("require_no_compute_apps")) is bool,
        "resource limits incomplete",
    )
    # Require committed runtime source; leave ignored outputs and unrelated untracked files alone.
    changes = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "scripts",
            "agrimoe",
            "tests",
            "configs",
        ],
        cwd=ROOT,
    )
    require(not changes.strip(), "commit reviewed runtime source/registration before execution")
    _, _, out = validate(config)
    controller_plan = (ROOT / config["controller_plan"]).resolve()
    controller = controller_plan.parent.parent
    plan = read(controller_plan)
    require(
        plan.get("runtime_registration_sha256") == digest(path), "controller plan/config mismatch"
    )
    controller_changes = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "AGENTS.md",
            "program.md",
            "workflow.json",
            "plans",
            "tools",
            "tests",
            "docs",
            "README.md",
            ".gitignore",
        ],
        cwd=controller,
    )
    require(
        not controller_changes.strip(), "commit reviewed controller workflow/plan before execution"
    )
    out.mkdir(exist_ok=False)
    write(out / "registration.json", config)
    write(
        out / "provenance.json",
        {
            "config_sha256": digest(path),
            "source_tree_sha256": tree_digest(),
            "project_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "controller_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=controller, text=True
            ).strip(),
            "controller_plan_sha256": digest(controller_plan),
        },
    )
    command = [
        sys.executable,
        "-m",
        "scripts.diagnose_agrimoe_update_stability_v1",
        "--mode",
        "worker",
        "--config",
        str(path),
        "--config-sha256",
        digest(path),
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": authorize, "AGRIMOE_STABILITY_WORKER": str(out)}
    with (out / "run.log").open("x") as log:
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = process.wait(timeout=config["timeout_seconds"])
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            write(out / "failure.json", {"reason": "timeout", "automatic_retry": False})
            raise RuntimeError("diagnostic timed out; no retry")
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            write(
                out / "failure.json", {"reason": "launcher_interrupted", "automatic_retry": False}
            )
            raise
    if code != 0:
        write(
            out / "failure.json",
            {"reason": "worker_failed", "exit_code": code, "automatic_retry": False},
        )
        raise RuntimeError("diagnostic failed; see local run.log")


def audit(config):
    import torch

    out = (ROOT / config["output_dir"]).resolve()
    require(out.parent == ROOT / "outputs", "invalid output root")
    require(read(out / "registration.json") == config, "registration differs")
    seal = read(out / "measurement_seal.json")
    require(seal["sealed_before_summary"] is True, "measurement seal missing")
    expected = {
        "registration.json",
        "measurements.json",
        "actual_budget.json",
        "control.pt",
        "candidate.pt",
    }
    require(set(seal["artifacts"]) == expected, "sealed artifact names differ")
    for name, sha in seal["artifacts"].items():
        require(digest(out / name) == sha, "sealed artifact differs")
    require(read(out / "actual_budget.json") == BUDGET, "budget differs")
    measurements = read(out / "measurements.json")
    parent = torch.load(
        checked(config["bindings"]["parent"]), map_location="cpu", weights_only=False
    )["trainable_model"]
    names = read(checked(config["bindings"]["optimizer_audit"]))["trainable_names"]["bridge"]
    require(set(names) <= parent.keys() and names, "active parameter list differs")
    for arm in ARMS:
        saved = torch.load(out / (arm + ".pt"), map_location="cpu", weights_only=False)[
            "trainable_model"
        ]
        require(saved.keys() == parent.keys(), "checkpoint keys differ")
        update_sq = base_sq = 0.0
        changed = elements = 0
        for name, before in parent.items():
            after = saved[name]
            require(
                before.shape == after.shape
                and before.dtype == after.dtype
                and bool(torch.isfinite(after).all()),
                "checkpoint shape/dtype/finite mismatch",
            )
            if name not in names:
                require(torch.equal(before, after), "frozen small tensor changed")
            else:
                update_sq += float((after.double() - before.double()).square().sum())
                base_sq += float(before.double().square().sum())
                changed += int((after != before).sum())
                elements += after.numel()
        recorded = measurements[arm]["update"]
        require(
            recorded["optimizer_updates"] == 1
            and recorded["backward_calls"] == 2
            and recorded["frozen_invariant"] is True,
            "update audit differs",
        )
        require(
            math.isclose(
                math.sqrt(update_sq), recorded["parameter_update_l2"], rel_tol=1e-8, abs_tol=1e-10
            ),
            "recorded update norm differs",
        )
        require(
            changed / elements == recorded["changed_element_fraction"], "changed fraction differs"
        )
        relative = math.sqrt(update_sq / base_sq) if base_sq else None
        observed_relative = recorded["relative_update_l2"]
        require(
            (relative is None and observed_relative is None)
            or (
                relative is not None
                and observed_relative is not None
                and math.isclose(relative, observed_relative, rel_tol=1e-8, abs_tol=1e-10)
            ),
            "relative update norm differs",
        )
        require(
            fingerprint({n: parent[n] for n in names})
            == measurements[arm]["initial_active_sha256"],
            "initial active fingerprint differs",
        )
        require(
            measurements[arm]["initial_frozen_sha256"]
            == measurements["control"]["initial_frozen_sha256"],
            "initial frozen fingerprints differ",
        )
    summary = summarize(measurements, config)
    require(summary == read(out / "result.json"), "summary differs")
    write(
        out / "completion_audit.json",
        {
            "status": "CPU_AUDIT_PASS",
            "gpu_replayed": False,
            "small_checkpoint_tensor_audit": True,
            "full_frozen_base_audit": "runtime_only",
            "promote": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("validate", "run", "worker", "audit"), default="validate"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256")
    parser.add_argument("--verify-assets", action="store_true")
    parser.add_argument("--authorize-gpu-uuid")
    args = parser.parse_args()
    config = read(args.config)
    if args.mode != "validate":
        require(args.config_sha256 == digest(args.config), "explicit config SHA256 required")
    if args.mode == "validate":
        validate(config, args.verify_assets)
        print("VALIDATE_PASS: no model loaded; execution authorization not implied")
    elif args.mode == "run":
        run(config, args.config.resolve(), args.authorize_gpu_uuid)
    elif args.mode == "audit":
        audit(config)
    else:
        require(
            os.environ.get("AGRIMOE_STABILITY_WORKER")
            == str((ROOT / config["output_dir"]).resolve()),
            "worker must be launched through bounded run mode",
        )
        require(
            config.get("execution_enabled") is True and config.get("approved_by_user") is True,
            "worker execution is not approved",
        )
        worker(config)


if __name__ == "__main__":
    main()
