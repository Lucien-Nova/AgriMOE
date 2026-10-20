"""Bounded Train64 matched residual architecture pilot with fixed probe generation."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from scripts import agrimoe_mean_residual_protocol_v1 as p
from scripts import diagnose_agrimoe_update_stability_v1 as legacy
from scripts.audit_agrimoe_visual_features_v1 import extract_pack
from scripts.diagnose_agrimoe_prefix_ablation_v1 import (
    _clean_git,
    no_setup_forwards,
    runtime_contract,
)


class Requests:
    def __init__(self, model, failure_path=None):
        self.model, self.records, self.active, self.handles = model, [], None, []
        self.failure_path = failure_path
        self.outer_depth = 0

    def begin(self, kind, arm, condition, index):
        p.require(self.active is None, "Nested model request")
        self.active = {
            "kind": kind,
            "arm": arm,
            "condition": condition,
            "position": index,
            "stage2": 0,
            "lm": 0,
        }

    def observe(self, kind, args, kwargs):
        import torch

        r = self.active
        p.require(r is not None, "Unregistered model call")
        p.require(
            self.model._suppress_visual_prefix is (r["condition"] == "no_prefix"),
            "Prefix state differs",
        )
        p.require(torch.is_grad_enabled() is (r["kind"] == "train"), "Gradient mode differs")
        if kind == "stage2":
            batch = int(args[0].task_ids.shape[0])
        else:
            value = kwargs.get("inputs_embeds")
            if value is None:
                value = kwargs.get("input_ids")
            p.require(value is not None, "Missing LM input")
            batch = int(value.shape[0])
            if r["kind"] != "gen":
                p.require(kwargs.get("use_cache") is False, "Teacher cache forbidden")
        p.require(batch == 1, "Fixed micro-batch one required")
        limits = (2, 4) if r["kind"] == "sentinel" else (1, 96) if r["kind"] == "gen" else (1, 1)
        p.require(r[kind] < limits[0 if kind == "stage2" else 1], "Request forward budget exceeded")
        r[kind] += 1

    def end(self):
        r = self.active
        p.require(r is not None, "No active request")
        expected = (2, 4) if r["kind"] == "sentinel" else (1, 1)
        p.require(
            r["stage2"] == expected[0]
            and (1 <= r["lm"] <= 96 if r["kind"] == "gen" else r["lm"] == expected[1]),
            "Incomplete request",
        )
        self.records.append(dict(r))
        self.active = None

    def _outer_pre(self, module, args, kwargs):
        self.observe("lm", args, kwargs)
        self.outer_depth += 1

    def _outer_post(self, module, args, output):
        # always_call also runs when a pre-hook rejects before depth increments.
        self.outer_depth = max(0, self.outer_depth - 1)

    def _base_pre(self, module, args, kwargs):
        if self.outer_depth == 0:
            self.observe("lm", args, kwargs)

    def __enter__(self):
        outer = self.model.language_model
        base = outer.get_base_model() if hasattr(outer, "get_base_model") else outer
        try:
            self.handles.append(
                self.model.stage2_model.register_forward_pre_hook(
                    lambda module, args, kwargs: self.observe("stage2", args, kwargs),
                    with_kwargs=True,
                )
            )
            if base is outer:
                self.handles.append(
                    outer.register_forward_pre_hook(self._base_pre, with_kwargs=True)
                )
            else:
                self.handles.append(
                    outer.register_forward_pre_hook(self._outer_pre, with_kwargs=True)
                )
                self.handles.append(outer.register_forward_hook(self._outer_post, always_call=True))
                self.handles.append(
                    base.register_forward_pre_hook(self._base_pre, with_kwargs=True)
                )
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is not None and self.failure_path is not None:
                p.write(
                    self.failure_path,
                    {
                        "completed_requests": self.records,
                        "active_request": self.active,
                        "error_type": exc_type.__name__,
                        "valid_performance_metrics": False,
                    },
                )
        finally:
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
            self.outer_depth = 0

    def budget(self, reports):
        return {
            "optimizer_updates": sum(x["optimizer_updates"] for v in reports.values() for x in v),
            "backward_calls": sum(x["backward_calls"] for v in reports.values() for x in v),
            "stage2_sample_forwards": sum(r["stage2"] for r in self.records),
            "teacher_lm_sample_forwards": sum(r["lm"] for r in self.records if r["kind"] != "gen"),
            "generation_requests": sum(r["kind"] == "gen" for r in self.records),
            "generation_lm_sample_forwards": sum(
                r["lm"] for r in self.records if r["kind"] == "gen"
            ),
        }


def worker(config, path):
    out = p.validate(config, True)
    ctrl, plan, campaign = p.authorize(config, path)
    p.require(
        os.environ.get("AGRIMOE_MEAN_RESIDUAL_WORKER") == str(out), "Bounded launcher required"
    )
    fd = int(os.environ.get("AGRIMOE_MEAN_RESIDUAL_FD", "-1"))
    p.require(fd >= 0, "Inherited lease required")
    held = os.fstat(fd)
    lock = (
        p.ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261020_v1/run.lock"
    ).stat()
    p.require((held.st_dev, held.st_ino) == (lock.st_dev, lock.st_ino), "Lease differs")
    pro = p.read(out / "provenance.json")
    p.require(
        p.read(out / "registration.json") == config
        and pro["config_sha256"] == p.digest(path)
        and pro["controller_plan_sha256"] == p.digest(plan)
        and pro["campaign_sha256"] == p.digest(campaign)
        and legacy.tree_digest() == config["source_tree_sha256"],
        "Registration/source changed",
    )
    paths = {key: legacy.checked(spec) for key, spec in config["bindings"].items()}
    source = p.read(paths["source_config"])
    for key in ("parent", "vocabulary", "query_config", "moe_config"):
        legacy.checked(source["inputs"][key])
    for name, sha in source["qwen"]["files"].items():
        legacy.checked({"path": str(Path(source["qwen"]["path"]) / name), "sha256": sha})
    import torch

    from agrimoe.models.language.cached_visual_prefix_residual_v1 import (
        install_cached_visual_prefix_residual,
    )
    from agrimoe.models.language.qwen_bridge import per_sample_causal_language_loss
    from scripts.agrimoe_accumulated_step_v1 import AccumulatedStepAudit
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    p.require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == config["resource"]["gpu_uuid"], "Wrong visibility"
    )
    check_gpu_resource(config["resource"])
    p.require(
        torch.cuda.device_count() == 1
        and normalized_uuid(torch.cuda.get_device_properties(0).uuid)
        == config["resource"]["gpu_uuid"],
        "Wrong actual device",
    )
    torch.cuda.set_per_process_memory_fraction(
        config["resource"]["cuda_allocator_cap_bytes"]
        / torch.cuda.get_device_properties(0).total_memory
    )
    pair = legacy.load_module("mean_pair", paths["pair_code"])
    crop = legacy.load_module("mean_crop", paths["crop_code"])
    blind = legacy.load_module("mean_blind", paths["blind_code"])
    pack = torch.load(paths["train_pack"], map_location="cpu", weights_only=False)
    extract_pack(pack)
    train, probe = pack["train"], pack["probe"]
    selected = p.read(paths["selection"])["selection"]
    sentinel = [train[i] for i in selected["indices"]]
    p.require(
        [crop.base.science.sample_id(s) for s in sentinel]
        == [r["sample_id"] for r in selected["records"]],
        "Sentinel identity differs",
    )
    metadata = pack["metadata"]
    donors = {}
    for i, row in enumerate(metadata["probe"]):
        candidates = [
            j
            for j, r in enumerate(metadata["probe"])
            if r["source"] == row["source"] and r["entity"] != row["entity"]
        ]
        donors[i] = min(candidates, key=lambda j: metadata["probe"][j]["sample_id"])
    with no_setup_forwards():
        model, bank, collator = crop.shared.build(
            {"checkpoint": paths["base_bank"], "optimizer_audit": paths["optimizer_audit"]},
            source,
            {"parent": config["bindings"]["base_bank"], "adapted": config["bindings"]["base_bank"]},
        )
        del bank
        crop.disable_language_checkpointing(model)
        parent = torch.load(paths["parent"], map_location="cpu", weights_only=False)[
            "trainable_model"
        ]
        model.load_state_dict(parent, strict=False)
        p.require(
            all(torch.equal(model.state_dict()[n].cpu(), v) for n, v in parent.items()),
            "Parent restore differs",
        )
        install_cached_visual_prefix_residual(model, 256)
        common = {**parent, p.EXTRA_NAME: model.state_dict()[p.EXTRA_NAME].detach().cpu().clone()}
        p.require(bool((common[p.EXTRA_NAME] == 0).all()), "Residual initialization not zero")
        names = p.read(paths["optimizer_audit"])["trainable_names"]
        model.requires_grad_(False)
        model.eval()
        seed_everything(20261019)
        crop.mode_guard(model)

    def batch(sample):
        return collator(crop.base.blind([sample])).to("cuda:0")

    def teacher(sample):
        b = batch(sample)
        blind.assert_label_blind(b)
        predictions = model.stage2_model(b.stage2)["predictions"]
        visual, mask = model._prepare_visual_prefix(predictions)
        inputs, attention, labels = model._language_inputs(
            visual, mask, b.questions, (sample.answer,)
        )
        with model.moe_controller.route(
            b.stage2,
            predictions["pooled_query"],
            decoder_visual_summary=model._decoder_visual_summary(b, predictions),
            decoder_expert_features=model._decoder_expert_features(b, predictions),
        ):
            logits = model.language_model(
                inputs_embeds=inputs, attention_mask=attention, use_cache=False
            ).logits
        return per_sample_causal_language_loss(logits, labels).mean()

    def condition_sample(index, condition):
        sample = probe[index]
        if condition == "zero_visual":
            return crop.base.transform_stage2_sample(sample, "zero_visual")
        if condition == "wrong_visual":
            return crop.base.transform_stage2_sample(
                sample, "wrong_visual", source=probe[donors[index]]
            )
        return sample

    raw, losses, reports, runtime = {}, {}, {}, {}
    with Requests(model, out / "partial_request_trace.json") as observed:
        contracts = [
            crop.base.token_contract(
                model.tokenizer, s.answer, r["entity"], model.max_answer_tokens
            )
            for s, r in zip(sentinel, selected["records"])
        ]
        sentinel_values = {}
        for condition in ("correct", "correct_replay", "zero_visual", "wrong_visual", "no_prefix"):
            context = model.without_visual_prefix() if condition == "no_prefix" else nullcontext()
            rows = []
            with context, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i, subset in enumerate(pair.PAIRS):
                    observed.begin("sentinel", "parent", condition, i)
                    count = {
                        key: 0
                        for key in (
                            "pair_evaluation_stage2_sample_forwards",
                            "pair_evaluation_teacher_forced_sample_forwards",
                        )
                    }
                    matrix = pair.matrix_forward(
                        model,
                        collator,
                        pair.pair_views(
                            crop,
                            sentinel,
                            subset,
                            "correct"
                            if condition in ("correct_replay", "no_prefix")
                            else condition,
                        ),
                        [sentinel[j].answer for j in subset],
                        [contracts[j] for j in subset],
                        crop,
                        blind,
                        count,
                    )
                    observed.end()
                    rows.append({"matrix": matrix.float().cpu().tolist()})
            sentinel_values[condition] = rows
        p.write(out / "sentinel.json", sentinel_values)
        p.write(
            out / "sentinel_seal.json",
            {"sealed_before_optimizer": True, "sentinel_sha256": p.digest(out / "sentinel.json")},
        )
        from scripts.agrimoe_visual_condition_probe_v1 import summarize_conditions

        sentinel_summary = summarize_conditions(sentinel_values)
        for key, expected in p.shared.PARENT_REPLAY_CE.items():
            p.require(
                abs(sentinel_summary["mean_crop_ce"][key] - expected)
                <= 1e-5 + 1e-5 * abs(expected),
                "Parent sentinel baseline differs",
            )

        def generate_group(arm, condition):
            key = arm + "_" + condition
            rows = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(16):
                    crop.mode_guard(model)
                    observed.begin("gen", arm, condition, i)
                    value = model.generate(
                        batch(condition_sample(i, condition)), max_new_tokens=96, min_new_tokens=2
                    )
                    observed.end()
                    p.require(
                        len(value) == 1 and isinstance(value[0], str),
                        "Generation count/type differs",
                    )
                    rows.append(
                        {"sample_id": metadata["probe"][i]["sample_id"], "prediction": value[0]}
                    )
            raw[key] = rows

        initial_full = legacy.fingerprint(model.state_dict())
        generate_group("parent", "correct")
        for arm in p.ARMS:
            model.requires_grad_(False)
            for parameter in model.parameters():
                parameter.grad = None
            model.load_state_dict(common, strict=False)
            model.eval()
            p.require(
                legacy.fingerprint(model.state_dict()) == initial_full, "Initial full state differs"
            )
            active = crop.activate_bridge(model, names, parent)
            if arm == "candidate":
                dict(model.named_parameters())[p.EXTRA_NAME].requires_grad_(True)
                active = active + [p.EXTRA_NAME]
            crop.mode_guard(model)
            seed_everything(p.TRAINING["seed"])
            frozen_before = legacy.fingerprint(
                {n: v for n, v in model.state_dict().items() if n not in active}
            )
            controls = runtime_contract(model)
            optimizer = torch.optim.AdamW(
                [dict(model.named_parameters())[n] for n in active],
                lr=1e-5,
                weight_decay=0.01,
                betas=(0.9, 0.999),
                eps=1e-8,
            )
            audit = AccumulatedStepAudit(model, optimizer, active)
            reports[arm] = []
            for step in range(16):

                def micro_losses():
                    for i in range(step * 4, step * 4 + 4):
                        crop.mode_guard(model)
                        observed.begin("train", arm, "correct", i)
                        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                            value = teacher(train[i])
                        observed.end()
                        yield value

                reports[arm].append(audit.step(micro_losses))
            after_frozen = legacy.fingerprint(
                {n: v for n, v in model.state_dict().items() if n not in active}
            )
            p.require(
                after_frozen == frozen_before and runtime_contract(model) == controls,
                "Frozen state/controls changed",
            )
            values = {}
            for condition in ("correct", "zero_visual", "wrong_visual", "no_prefix"):
                context = (
                    model.without_visual_prefix() if condition == "no_prefix" else nullcontext()
                )
                with context, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    rows = []
                    for i in range(16):
                        observed.begin("teacher", arm, condition, i)
                        rows.append(float(teacher(condition_sample(i, condition))))
                        observed.end()
                values[condition] = rows
            losses[arm] = values
            for condition in ("correct", "zero_visual", "wrong_visual"):
                generate_group(arm, condition)
            p.require(
                legacy.fingerprint({n: v for n, v in model.state_dict().items() if n not in active})
                == frozen_before,
                "Eval changed frozen weights",
            )
            runtime[arm] = {
                "initial_full_sha256": initial_full,
                "frozen_before_sha256": frozen_before,
                "frozen_after_sha256": after_frozen,
                "controls": controls,
                "active_names": active,
                "device_uuid": normalized_uuid(torch.cuda.get_device_properties(0).uuid),
                "trainable_elements": sum(
                    dict(model.named_parameters())[n].numel() for n in active
                ),
                "prefix_restored": model._suppress_visual_prefix is False,
            }
            states = {
                n: {
                    k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                    for k, v in optimizer.state.get(dict(model.named_parameters())[n], {}).items()
                }
                for n in active
            }
            torch.save(
                {
                    "trainable_model": {n: model.state_dict()[n].detach().cpu() for n in common},
                    "optimizer_states": states,
                },
                out / (arm + ".pt"),
            )
            del optimizer, audit
        budget = observed.budget(reports)
        for key in (
            "optimizer_updates",
            "backward_calls",
            "stage2_sample_forwards",
            "teacher_lm_sample_forwards",
            "generation_requests",
        ):
            p.require(budget[key] == p.BUDGET[key], "Actual budget differs: " + key)
        p.require(
            budget["generation_lm_sample_forwards"]
            <= p.BUDGET["generation_lm_sample_forwards_max"],
            "Generation budget exceeded",
        )
    runtime["cuda_max_memory_reserved"] = torch.cuda.max_memory_reserved()
    p.require(
        runtime["cuda_max_memory_reserved"] <= config["resource"]["cuda_allocator_cap_bytes"]
        and legacy.tree_digest() == config["source_tree_sha256"],
        "Resource/source changed",
    )
    references = [
        {"sample_id": r["sample_id"], "source": r["source"], "reference": s.answer}
        for r, s in zip(metadata["probe"], probe)
    ]
    for name, value in (
        ("private_raw_generations.json", raw),
        ("private_references.json", references),
        ("private_teacher_losses.json", losses),
        ("private_step_reports.json", reports),
        ("request_trace.json", observed.records),
        ("runtime_audit.json", runtime),
        ("actual_budget.json", budget),
    ):
        p.write(out / name, value)
    p.write(
        out / "measurement_seal.json",
        {
            "sealed_before_scoring": True,
            "artifacts": {name: p.digest(out / name) for name in sorted(p.SEALED)},
        },
    )
    from scripts.agrimoe_mean_residual_metrics_v1 import summarize

    p.write(out / "result.json", summarize(raw, references))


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
    with p.shared.campaign_slot(config, p.digest(path)) as lease:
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
            "scripts.train_agrimoe_mean_residual_v1",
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
            "AGRIMOE_MEAN_RESIDUAL_WORKER": str(out),
            "AGRIMOE_MEAN_RESIDUAL_FD": str(lease["fd"]),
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
            from scripts.audit_agrimoe_mean_residual_v1 import audit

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
        parser.exit(1, f"MEAN_RESIDUAL_FAILED: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
