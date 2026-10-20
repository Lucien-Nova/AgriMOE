"""Bounded matched one-step crop CE versus paired image-grounding loss."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from scripts import agrimoe_grounding_step_protocol_v1 as p
from scripts import agrimoe_visual_condition_probe_v1 as probe
from scripts import diagnose_agrimoe_update_stability_v1 as legacy
from scripts.agrimoe_grounding_step_summary_v1 import summarize
from scripts.diagnose_agrimoe_prefix_ablation_v1 import no_setup_forwards, runtime_contract


class Counter:
    PHASES = (
        tuple("before/" + n for n in p.BEFORE) + ("train",) + tuple("after/" + n for n in p.AFTER)
    )

    def __init__(self, model):
        self.model, self.events, self.handles = model, [], []
        self.active = None
        self.completed = 0
        self.start_index = 0

    def start(self, arm, phase):
        expected = [(a, ph) for a in p.ARMS for ph in self.PHASES]
        p.require(
            self.active is None
            and self.completed < len(expected)
            and (arm, phase) == expected[self.completed],
            "Phase order differs",
        )
        self.active = (arm, phase)
        self.start_index = len(self.events)

    def end(self):
        p.require(
            self.active is not None and len(self.events) - self.start_index == 12,
            "Incomplete phase",
        )
        self.active = None
        self.completed += 1

    def observe(self, kind, args, kwargs):
        import torch

        p.require(self.active is not None, "Unregistered forward")
        arm, phase = self.active
        training = phase == "train"
        p.require(torch.is_grad_enabled() is training, "Forward gradient mode differs")
        suppressed = phase.endswith("no_prefix")
        p.require(self.model._suppress_visual_prefix is suppressed, "Prefix condition differs")
        if kind == "stage2":
            batch = int(args[0].task_ids.shape[0])
        else:
            p.require(
                set(kwargs) == {"inputs_embeds", "attention_mask", "use_cache"}
                and kwargs["use_cache"] is False,
                "Unexpected LM/generation call",
            )
            batch = int(kwargs["inputs_embeds"].shape[0])
        offset = len(self.events) - self.start_index
        p.require(
            batch == 1 and offset < 12 and kind == ("stage2", "lm", "lm")[offset % 3],
            "Forward count/order differs",
        )
        self.events.append(
            {
                "index": len(self.events),
                "arm": arm,
                "phase": phase,
                "kind": kind,
                "batch_size": batch,
                "grad_enabled": training,
                "prefix_suppressed": suppressed,
            }
        )

    def __enter__(self):
        try:
            for kind, module in (
                ("stage2", self.model.stage2_model),
                ("lm", self.model.language_model),
            ):
                self.handles.append(
                    module.register_forward_pre_hook(
                        lambda module, args, kwargs, kind=kind: self.observe(kind, args, kwargs),
                        with_kwargs=True,
                    )
                )
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def budget(self, updates):
        result = {key: 0 for key in p.BUDGET}
        for event in self.events:
            train = event["phase"] == "train"
            key = ("training_" if train else "pair_evaluation_") + (
                "stage2_sample_forwards"
                if event["kind"] == "stage2"
                else "teacher_forced_sample_forwards"
            )
            result[key] += event["batch_size"]
        result["optimizer_updates"] = sum(v["optimizer_updates"] for v in updates.values())
        result["backward_calls"] = sum(v["backward_calls"] for v in updates.values())
        return result


def training_loss(matrix, arm, config, pair):
    loss, _ = pair.objective(matrix, config["objectives"][arm])
    if config["schema"] == p.WEIGHTED_SCHEMA and arm == "candidate":
        ce, _ = pair.objective(matrix, "crop_ce")
        loss = ce + config["pair_scale"] * (loss - ce)
    return loss


def worker(config, path):
    # These checks precede torch imports and any data/weight access.
    out = p.validate(config, ready=True)
    p.authorize(config, path)
    p.require(os.environ.get("AGRIMOE_PREFIX_WORKER") == str(out), "Bounded launcher required")
    fd = int(os.environ.get("AGRIMOE_PREFIX_LEASE_FD", "-1"))
    lease_lock = out.parent / "agrimoe_campaign_budget_research_campaign_20261020_v1/run.lock"
    p.require(fd >= 0, "Inherited campaign lease required")
    inherited, locked = os.fstat(fd), lease_lock.stat()
    p.require(
        (inherited.st_dev, inherited.st_ino) == (locked.st_dev, locked.st_ino),
        "Inherited campaign lease required",
    )
    p.require(p.read(out / "registration.json") == config, "Registration changed")
    provenance = p.read(out / "provenance.json")
    p.require(provenance["config_sha256"] == p.digest(path), "Config provenance differs")
    p.require(
        provenance["source_tree_sha256"] == config["source_tree_sha256"] == legacy.tree_digest(),
        "Source tree changed",
    )
    controller, plan_path, campaign_path = p.authorize(config, path)
    for key, bound in (("controller_plan_sha256", plan_path), ("campaign_sha256", campaign_path)):
        p.require(p.digest(bound) == provenance[key], "Controller authorization changed")
    p.require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == config["resource"]["gpu_uuid"], "Wrong visibility"
    )
    paths = {key: legacy.checked(spec) for key, spec in config["bindings"].items()}
    source = p.read(paths["source_config"])
    for key in ("parent", "vocabulary", "query_config", "moe_config"):
        legacy.checked(source["inputs"][key])
    for name, sha in source["qwen"]["files"].items():
        legacy.checked({"path": str(Path(source["qwen"]["path"]) / name), "sha256": sha})

    import torch

    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    check_gpu_resource(config["resource"])
    p.require(
        torch.cuda.device_count() == 1
        and normalized_uuid(torch.cuda.get_device_properties(0).uuid)
        == config["resource"]["gpu_uuid"],
        "Actual GPU differs",
    )
    torch.cuda.set_per_process_memory_fraction(
        config["resource"]["cuda_allocator_cap_bytes"]
        / torch.cuda.get_device_properties(0).total_memory
    )
    pair = legacy.load_module("prefix_pair", paths["pair_code"])
    crop = legacy.load_module("prefix_crop", paths["crop_code"])
    blind = legacy.load_module("prefix_blind", paths["blind_code"])
    p.require(pair.PAIRS == ((0, 1), (2, 3)), "Historical pair order differs")
    selection = p.read(paths["selection"])["selection"]
    indices, records = selection["indices"], selection["records"]
    p.require(
        len(indices) == len(records) == len(set(indices)) == 4, "Four fixed Train IDs required"
    )
    pack = torch.load(paths["train_pack"], map_location="cpu", weights_only=False)
    samples = [pack["train"][index] for index in indices]
    p.require(
        [crop.base.science.sample_id(s) for s in samples] == [r["sample_id"] for r in records]
        and all(s.answer == r["answer"] for s, r in zip(samples, records)),
        "Train identity or supervision differs",
    )
    p.require(
        all(
            records[a]["source"] == records[b]["source"]
            and records[a]["entity"] != records[b]["entity"]
            for a, b in pair.PAIRS
        ),
        "Source pairing differs",
    )
    with no_setup_forwards():
        model, bank, collator = crop.shared.build(
            {"checkpoint": paths["base_bank"], "optimizer_audit": paths["optimizer_audit"]},
            source,
            {"parent": config["bindings"]["base_bank"], "adapted": config["bindings"]["base_bank"]},
        )
        del pack, bank
        crop.disable_language_checkpointing(model)
        initial = torch.load(paths["parent"], map_location="cpu", weights_only=False)[
            "trainable_model"
        ]
        model.load_state_dict(initial, strict=False)
        p.require(
            all(torch.equal(model.state_dict()[n].cpu(), t) for n, t in initial.items()),
            "Parent restore differs",
        )
    names = p.read(paths["optimizer_audit"])["trainable_names"]
    counts = {key: 0 for key in p.BUDGET}
    measurements, updates, runtime = {}, {}, {}
    first_active = first_frozen = first_full = None
    with Counter(model) as counter:
        for arm in p.ARMS:
            model.requires_grad_(False)
            for parameter in model.parameters():
                parameter.grad = None
            model.load_state_dict(initial, strict=False)
            p.require(
                all(torch.equal(model.state_dict()[n].cpu(), t) for n, t in initial.items()),
                "Independent parent reset differs",
            )
            initial_full = None
            if config["schema"] == p.PROJECTION_SCHEMA:
                initial_full = legacy.fingerprint(model.state_dict())
                p.require(first_full in (None, initial_full), "Full parent reset differs")
                first_full = initial_full
            bridge_names = crop.activate_bridge(model, names, initial)
            policy = p.trainable_policy(config, arm)
            active = p.select_trainable_names(bridge_names, policy)
            model.requires_grad_(False)
            parameters = dict(model.named_parameters())
            for name in active:
                parameters[name].requires_grad_(True)
            crop.mode_guard(model)
            seed_everything(config["seed"])
            contracts = [
                crop.base.token_contract(
                    model.tokenizer, sample.answer, row["entity"], model.max_answer_tokens
                )
                for sample, row in zip(samples, records)
            ]
            frozen = {n: t for n, t in model.state_dict().items() if n not in active}
            frozen_before = legacy.fingerprint(frozen)
            active_before = legacy.fingerprint({n: model.state_dict()[n] for n in active})
            if config["schema"] != p.PROJECTION_SCHEMA:
                p.require(
                    first_active in (None, active_before) and first_frozen in (None, frozen_before),
                    "Arm initialization differs",
                )
            first_active, first_frozen = active_before, frozen_before
            controls_before = runtime_contract(model)

            def evaluate(view):
                rows = []
                for subset in pair.PAIRS:
                    matrix = pair.matrix_forward(
                        model,
                        collator,
                        pair.pair_views(crop, samples, subset, view),
                        [samples[i].answer for i in subset],
                        [contracts[i] for i in subset],
                        crop,
                        blind,
                        counts,
                    )
                    rows.append({"matrix": matrix.float().cpu().tolist()})
                return rows

            before_index = 0

            def measured(view):
                nonlocal before_index
                counter.start(arm, "before/" + p.BEFORE[before_index])
                values = evaluate(view)
                counter.end()
                before_index += 1
                return values

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                before = probe.collect_conditions(model, measured)["measurements"]
            baseline_path = out / (arm + "_baseline.json")
            p.write(baseline_path, before)
            p.write(
                out / (arm + "_baseline_seal.json"),
                {"sealed_before_optimizer": True, "baseline_sha256": p.digest(baseline_path)},
            )
            baseline_summary = probe.summarize_conditions(before)
            for name, expected in p.PARENT_REPLAY_CE.items():
                p.require(
                    abs(baseline_summary["mean_crop_ce"][name] - expected)
                    <= 1e-5 + 1e-5 * abs(expected),
                    "Parent replay failed before optimizer",
                )
            optimizer = torch.optim.AdamW(
                [dict(model.named_parameters())[n] for n in active],
                lr=config["learning_rate"],
                weight_decay=0.01,
                betas=(0.9, 0.999),
                eps=1e-8,
            )

            train_matrices = []

            def losses():
                for subset in pair.PAIRS:
                    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        matrix = pair.matrix_forward(
                            model,
                            collator,
                            pair.pair_views(crop, samples, subset, "correct"),
                            [samples[i].answer for i in subset],
                            [contracts[i] for i in subset],
                            crop,
                            blind,
                            counts,
                            training=True,
                        )
                        loss = training_loss(matrix, arm, config, pair)
                        if config["schema"] == p.WEIGHTED_SCHEMA:
                            train_matrices.append(matrix.detach().float().cpu().tolist())
                    yield loss

            counter.start(arm, "train")
            update = legacy.audited_update(model, optimizer, active, losses)
            if config["schema"] == p.WEIGHTED_SCHEMA:
                update["training_matrices"] = train_matrices
            counter.end()
            counts["optimizer_updates"] += update["optimizer_updates"]
            counts["backward_calls"] += update["backward_calls"]
            after = {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for condition in p.AFTER:
                    context = (
                        model.without_visual_prefix() if condition == "no_prefix" else nullcontext()
                    )
                    with context:
                        counter.start(arm, "after/" + condition)
                        after[condition] = evaluate(
                            "correct" if condition == "no_prefix" else condition
                        )
                        counter.end()
            frozen_after = legacy.fingerprint(
                {n: t for n, t in model.state_dict().items() if n not in active}
            )
            p.require(
                frozen_after == frozen_before and runtime_contract(model) == controls_before,
                "Frozen state/controls changed",
            )
            measurements[arm] = {"before": before, "after": after}
            updates[arm] = update
            runtime[arm] = {
                "initial_full_state_sha256": initial_full,
                "trainable_policy": policy,
                "trainable_parameter_elements": sum(parameters[n].numel() for n in active),
                "initial_active_sha256": active_before,
                "initial_frozen_sha256": frozen_before,
                "after_frozen_sha256": frozen_after,
                "active_names": active,
                "controls": controls_before,
                "prefix_restored": model._suppress_visual_prefix is False,
                "device_uuid": config["resource"]["gpu_uuid"],
            }
            torch.save(
                {"trainable_model": {n: model.state_dict()[n].detach().cpu() for n in initial}},
                out / (arm + ".pt"),
            )
            del optimizer
        p.exact(counts, p.BUDGET, "Path budget")
        p.exact(counter.budget(updates), p.BUDGET, "Hook budget")
    p.require(legacy.tree_digest() == config["source_tree_sha256"], "Source changed")
    p.require(
        torch.cuda.max_memory_reserved() <= config["resource"]["cuda_allocator_cap_bytes"],
        "Allocator cap exceeded",
    )
    runtime["cuda_max_memory_reserved"] = torch.cuda.max_memory_reserved()
    for name, value in (
        ("measurements.json", measurements),
        ("updates.json", updates),
        ("actual_budget.json", counts),
        ("runtime_audit.json", runtime),
        ("forward_trace.json", counter.events),
    ):
        p.write(out / name, value)
    p.write(
        out / "measurement_seal.json",
        {
            "sealed_before_summary": True,
            "artifacts": {name: p.digest(out / name) for name in sorted(p.SEALED)},
        },
    )
    p.write(out / "result.json", summarize(measurements))


def _clean_git(root, paths):
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", *paths], cwd=root
    )
    p.require(
        not changes.strip(), "Commit reviewed source/config/controller files before execution"
    )


def run(config, path, gpu_uuid):
    out = p.validate(config, ready=True)
    p.require(
        gpu_uuid == config["resource"]["gpu_uuid"], "Explicit GPU UUID authorization required"
    )
    controller, plan_path, campaign_path = p.authorize(config, path)
    _clean_git(p.ROOT, ["agrimoe", "scripts", "tests", "configs"])
    _clean_git(controller, ["program.md", "AGENTS.md", "workflow.json", "plans", "tools", "tests"])
    p.require(
        legacy.tree_digest() == config["source_tree_sha256"], "Freeze current source tree first"
    )
    p.require(not out.exists(), "Output already exists; no retries/overwrites")
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    check_gpu_resource(config["resource"])
    with p.campaign_slot(config, p.digest(path)) as lease:
        out.mkdir(exist_ok=False)
        p.write(out / "registration.json", config)
        p.write(
            out / "provenance.json",
            {
                "config_sha256": p.digest(path),
                "source_tree_sha256": legacy.tree_digest(),
                "project_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=p.ROOT, text=True
                ).strip(),
                "controller_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=controller, text=True
                ).strip(),
                "controller_plan_sha256": p.digest(plan_path),
                "campaign_sha256": p.digest(campaign_path),
                "reservation_sha256": p.digest(lease["reservation"]),
            },
        )
        command = [
            sys.executable,
            "-m",
            "scripts.tune_agrimoe_grounding_step_v1",
            "--mode",
            "worker",
            "--config",
            str(path),
            "--config-sha256",
            p.digest(path),
        ]
        worker_environment = {
            key: value
            for key, value in os.environ.items()
            if key
            not in {
                "GITHUB_TOKEN",
                "GH_TOKEN",
                "OPENAI_API_KEY",
                "HF_TOKEN",
                "HUGGING_FACE_HUB_TOKEN",
            }
        }
        env = {
            **worker_environment,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "CUDA_VISIBLE_DEVICES": gpu_uuid,
            "AGRIMOE_PREFIX_WORKER": str(out),
            "AGRIMOE_PREFIX_LEASE_FD": str(lease["fd"]),
        }
        with (out / "run.log").open("x") as log:
            proc = subprocess.Popen(
                command,
                cwd=p.ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lease["fd"],),
            )
            try:
                code = proc.wait(timeout=max(0, lease["deadline"] - time.monotonic()))
            except BaseException as exc:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                p.write(
                    out / "failure.json", {"reason": type(exc).__name__, "automatic_retry": False}
                )
                raise
        if code != 0:
            p.write(
                out / "failure.json",
                {"reason": "worker_failed", "exit_code": code, "automatic_retry": False},
            )
            raise RuntimeError("Worker failed; preserve local evidence, no retry")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("validate", "run", "worker", "audit"), default="validate"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256")
    parser.add_argument("--authorize-gpu-uuid")
    args = parser.parse_args(argv)
    try:
        config = p.read(args.config)
        if args.mode != "validate":
            p.require(
                args.config_sha256 == p.digest(args.config), "Explicit config SHA256 required"
            )
        if args.mode == "validate":
            p.validate(config)
            print("METADATA_VALID: assets not opened; GPU authorization/readiness not implied")
        elif args.mode == "run":
            run(config, args.config.resolve(), args.authorize_gpu_uuid)
        elif args.mode == "worker":
            worker(config, args.config.resolve())
        else:
            from scripts.audit_agrimoe_grounding_step_v1 import audit

            audit(config, p.digest(args.config))
            print("CPU_AUDIT_PASS: no GPU replay or independent full-weight verification")
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        parser.exit(1, f"GROUNDING_STEP_FAILED: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
