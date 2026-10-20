"""Bounded frozen-parent Train prefix ablation. Default validation never opens assets."""

from __future__ import annotations

import argparse
import dataclasses
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from scripts import agrimoe_prefix_probe_protocol_v1 as p
from scripts import agrimoe_visual_condition_probe_v1 as probe
from scripts import diagnose_agrimoe_update_stability_v1 as legacy


class ForwardCounter:
    """Count real module entries; reject excess work before that forward executes."""

    def __init__(self, model):
        self.model, self.events, self.handles = model, [], []
        self.condition = None
        self.condition_index = 0
        self.start_index = 0

    def _observe(self, kind, args, kwargs):
        import torch

        p.require(self.condition is not None, "Forward outside registered condition")
        p.require(not torch.is_grad_enabled(), "Grad-enabled forward forbidden")
        suppressed = self.model._suppress_visual_prefix
        p.require(suppressed is (self.condition == "no_prefix"), "Prefix state differs")
        if kind == "stage2":
            p.require(len(args) == 1, "Unexpected Stage2 call signature")
            batch_size = int(args[0].task_ids.shape[0])
        else:
            p.require(
                set(kwargs) == {"inputs_embeds", "attention_mask", "use_cache"}
                and kwargs["use_cache"] is False,
                "Unexpected LM/generation call",
            )
            batch_size = int(kwargs["inputs_embeds"].shape[0])
        p.require(batch_size == 1, "Historical paired callback requires micro-batch one")
        within = self.events[self.start_index :]
        pattern = ("stage2", "lm", "lm") * 4
        p.require(len(within) < 12 and kind == pattern[len(within)], "Forward budget/order differs")
        self.events.append(
            {
                "index": len(self.events),
                "condition": self.condition,
                "kind": kind,
                "batch_size": batch_size,
                "prefix_suppressed": suppressed,
                "grad_enabled": False,
            }
        )

    def __enter__(self):
        for kind, module in (
            ("stage2", self.model.stage2_model),
            ("lm", self.model.language_model),
        ):
            try:
                self.handles.append(
                    module.register_forward_pre_hook(
                        lambda module, args, kwargs, kind=kind: self._observe(kind, args, kwargs),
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

    def measured(self, evaluate):
        def call(view):
            p.require(self.condition_index < len(p.CONDITIONS), "Too many callbacks")
            self.condition = p.CONDITIONS[self.condition_index]
            self.start_index = len(self.events)
            rows = evaluate(view)
            p.require(len(self.events) - self.start_index == 12, "Incomplete condition forwards")
            self.condition_index += 1
            self.condition = None
            return rows

        return call

    def budget(self):
        result = {key: 0 for key in p.BUDGET}
        result["pair_evaluation_stage2_sample_forwards"] = sum(
            e["batch_size"] for e in self.events if e["kind"] == "stage2"
        )
        result["pair_evaluation_teacher_forced_sample_forwards"] = sum(
            e["batch_size"] for e in self.events if e["kind"] == "lm"
        )
        return result


@contextmanager
def no_setup_forwards():
    """Reject hidden nn.Module inference during loading/setup instead of undercounting it."""
    from torch.nn.modules.module import register_module_forward_pre_hook

    def reject(module, args):
        raise RuntimeError("Unregistered forward during model setup")

    handle = register_module_forward_pre_hook(reject)
    try:
        yield
    finally:
        handle.remove()


def runtime_contract(model):
    """Record plain execution controls not covered by persistent state_dict tensors."""
    return {
        "any_training": any(module.training for module in model.modules()),
        "any_requires_grad": any(param.requires_grad for param in model.parameters()),
        "auxiliary_weight": model.auxiliary_weight,
        "vision_boundaries": model.use_vision_boundaries,
        "max_answer_tokens": model.max_answer_tokens,
        "max_sequence_tokens": model.max_sequence_tokens,
        "controller_type": type(model.moe_controller).__module__
        + "."
        + type(model.moe_controller).__qualname__,
        "router_locked": model.moe_controller.router_locked,
        "layers": [
            {
                "config": dataclasses.asdict(layer.config),
                "active_noise": layer.router.active_noise,
                "semantic_progress": getattr(layer.router, "semantic_progress", None),
            }
            for layer in model.moe_controller.layers
        ],
    }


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
        del initial
        model.requires_grad_(False)
        model.eval()
        crop.mode_guard(model)
        seed_everything(config["seed"])
        contracts = [
            crop.base.token_contract(
                model.tokenizer, sample.answer, row["entity"], model.max_answer_tokens
            )
            for sample, row in zip(samples, records)
        ]
        frozen_before = legacy.fingerprint(model.state_dict())
        controls_before = runtime_contract(model)
        counts = {key: 0 for key in p.BUDGET}

    def evaluate(condition):
        crop.mode_guard(model)
        rows = []
        for subset in pair.PAIRS:
            matrix = pair.matrix_forward(
                model,
                collator,
                pair.pair_views(crop, samples, subset, condition),
                [samples[i].answer for i in subset],
                [contracts[i] for i in subset],
                crop,
                blind,
                counts,
            )
            rows.append({"matrix": matrix.float().cpu().tolist()})
        return rows

    with (
        ForwardCounter(model) as counter,
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        measurements = probe.collect_conditions(model, counter.measured(evaluate))
    p.exact(counts, p.BUDGET, "Legacy path counts")
    p.exact(counter.budget(), p.BUDGET, "Module hook counts")
    frozen_after = legacy.fingerprint(model.state_dict())
    p.require(
        frozen_after == frozen_before and runtime_contract(model) == controls_before,
        "Frozen state or execution controls changed",
    )
    p.require(all(param.grad is None for param in model.parameters()), "Unexpected gradients")
    runtime = {
        "device_uuid": normalized_uuid(torch.cuda.get_device_properties(0).uuid),
        "before_state_dict_sha256": frozen_before,
        "after_state_dict_sha256": frozen_after,
        "controls_before": controls_before,
        "controls_after": runtime_contract(model),
        "setup_forwards_forbidden": True,
        "all_gradients_none": True,
        "prefix_restored": model._suppress_visual_prefix is False,
        "cuda_max_memory_allocated": torch.cuda.max_memory_allocated(),
        "cuda_max_memory_reserved": torch.cuda.max_memory_reserved(),
    }
    p.require(
        runtime["cuda_max_memory_reserved"] <= config["resource"]["cuda_allocator_cap_bytes"],
        "Allocator budget exceeded",
    )
    p.require(legacy.tree_digest() == config["source_tree_sha256"], "Runtime source changed")
    seal_measurements(
        out,
        measurements,
        counts,
        counter.events,
        runtime,
        parent_replay_ce=config["parent_replay_ce"],
    )


def seal_measurements(out, measurements, counts, events, runtime, *, parent_replay_ce=None):
    """Persist all raw measurement evidence before computing any aggregate summary."""
    p.write(out / "measurements.json", measurements)
    p.write(out / "actual_budget.json", counts)
    p.write(out / "forward_trace.json", events)
    p.write(out / "runtime_audit.json", runtime)
    p.write(
        out / "measurement_seal.json",
        {
            "sealed_before_summary": True,
            "artifacts": {name: p.digest(out / name) for name in sorted(p.SEALED)},
        },
    )
    result = probe.summarize_conditions(measurements["measurements"])
    if parent_replay_ce is not None:
        for name, expected in parent_replay_ce.items():
            observed = result["mean_crop_ce"][name]
            p.require(
                abs(observed - expected) <= 1e-5 + 1e-5 * abs(expected),
                "Historical parent baseline did not replay",
            )
    p.write(out / "result.json", result)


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
            "scripts.diagnose_agrimoe_prefix_ablation_v1",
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
            from scripts.audit_agrimoe_prefix_ablation_v1 import audit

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
        parser.exit(1, f"PREFIX_PROBE_FAILED: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
