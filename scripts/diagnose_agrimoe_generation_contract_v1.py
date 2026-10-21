"""Bounded checkpoint/cache contract study on four consumed Train-derived probes."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from scripts import agrimoe_campaign_20261021_v1 as campaign
from scripts import agrimoe_mean_residual_protocol_v1 as previous
from scripts import diagnose_agrimoe_update_stability_v1 as legacy
from scripts.agrimoe_prefix_probe_protocol_v1 import digest, read, require, write

ROOT = campaign.ROOT
ARMS = ("parent", "control", "candidate")
CONDITIONS = ("correct", "zero_visual", "wrong_visual")
BUDGET = {
    "optimizer_updates": 0,
    "backward_calls": 0,
    "stage2_forwards": 36,
    "generation_requests": 36,
    "generation_lm_forwards_max": 3456,
    "replay_lm_forwards_max": 288,
}
SETTINGS = {
    "max_new_tokens": 96,
    "min_new_tokens": 2,
    "replay_steps": 8,
    "rows_per_source": 2,
    "atol": 0.125,
    "rtol": 0.01,
    "seed": 20261021,
    "do_sample": False,
    "batch_size": 1,
}
SEALED = ("registration.json", "provenance.json", "private_evidence.pt", "runtime.json")


def validate(config, ready=False):
    require(
        set(config)
        == {
            "schema",
            "experiment_id",
            "output_dir",
            "controller_plan",
            "execution_enabled",
            "approved_by_user",
            "authorization_reference",
            "resource",
            "budget",
            "settings",
            "bindings",
            "checkpoints",
            "source_tree_sha256",
        },
        "Config fields",
    )
    require(config["schema"] == "agrimoe.generation_contract.v1", "Schema")
    require(config["experiment_id"] == "agrimoe_generation_contract_20261021_v1", "Trial ID")
    require(config["output_dir"] == "outputs/" + config["experiment_id"], "Output")
    require(config["budget"] == BUDGET and config["settings"] == SETTINGS, "Fixed protocol")
    require(config["bindings"] == read(previous.shared.REFERENCE)["bindings"], "Pinned inputs")
    resource = config["resource"]
    require(
        resource == {**previous.shared.RESOURCE, "gpu_uuid": resource["gpu_uuid"]}
        and previous.shared.gpu_uuid(resource["gpu_uuid"]),
        "Resource differs",
    )
    require(set(config["checkpoints"]) == {"control", "candidate"}, "Checkpoint arms")
    for arm, spec in config["checkpoints"].items():
        require(
            spec["path"] == "outputs/agrimoe_mean_residual_20261020_gpu2_v3/" + arm + ".pt"
            and previous.shared.sha(spec["sha256"]),
            "Checkpoint binding",
        )
    if ready:
        require(
            config["execution_enabled"] is True
            and config["approved_by_user"] is True
            and bool(config["authorization_reference"])
            and previous.shared.sha(config["source_tree_sha256"]),
            "Not ready",
        )
    out = ROOT / config["output_dir"]
    require(out.resolve() == out, "Output symlink")
    return out


def select_rows(metadata):
    require(len(metadata) == 16, "Probe count")
    chosen = []
    for source in ("cddm", "plantexpertvqa"):
        rows = [i for i, row in enumerate(metadata) if row["source"] == source]
        require(len(rows) == 8, "Source count")
        chosen.extend(rows[:2])
    return chosen


def capture_request(model, batch, device):
    """Observe native bridge.generate; diagnostic outputs do not change its token policy."""
    import torch

    language = model.language_model
    base = language.get_base_model()
    captured, counts = {}, {"stage2": 0, "gen_lm": 0, "replay_lm": 0}
    phase = "gen"

    def stage_hook(module, args, output):
        counts["stage2"] += 1
        require(counts["stage2"] <= 1, "Stage2 cap")
        captured["predictions"] = output["predictions"]

    def lm_pre(module, args, kwargs):
        if phase != "gen":
            return
        counts["gen_lm"] += 1
        require(counts["gen_lm"] <= 96, "LM request cap")
        value = kwargs.get("inputs_embeds")
        if phase == "gen" and value is not None:
            require("inputs" not in captured, "Repeated prefill")
            captured["inputs"] = value.detach().clone()
            captured["attention"] = kwargs["attention_mask"].detach().clone()

    def replay_pre(module, args, kwargs):
        if phase == "replay":
            counts["replay_lm"] += 1
            require(
                counts["replay_lm"] <= 8 and kwargs.get("use_cache") is False, "Replay cap/cache"
            )

    original_generate = language.generate
    had_instance = "generate" in language.__dict__
    old_instance = language.__dict__.get("generate")

    def observe_generate(**kwargs):
        output = original_generate(
            **kwargs, return_dict_in_generate=True, output_logits=True, output_scores=True
        )
        captured["sequences"] = output.sequences.detach().cpu()
        captured["raw"] = [v.detach().float().cpu() for v in output.logits[:8]]
        captured["processed"] = [v.detach().float().cpu() for v in output.scores[:8]]
        return output.sequences

    handles = [
        model.stage2_model.register_forward_hook(stage_hook),
        base.register_forward_pre_hook(lm_pre, with_kwargs=True),
        language.register_forward_pre_hook(replay_pre, with_kwargs=True),
    ]
    language.generate = observe_generate
    try:
        model.generate(batch, max_new_tokens=96, min_new_tokens=2)
        require(counts["stage2"] == 1 and 2 <= counts["gen_lm"] <= 96, "Generation counts")
        require(captured["sequences"].shape == (1, counts["gen_lm"]), "Sequence count")
        predictions = captured["predictions"]
        visual, query_mask = model._prepare_visual_prefix(predictions)
        # Rebuild through the *teacher* packing branch. No target reaches generation.
        teacher_inputs, teacher_mask, labels = model._language_inputs(
            visual, query_mask, batch.questions, batch.answers
        )
        prefix_length = captured["inputs"].shape[1]
        prefix_equal = (
            torch.equal(teacher_inputs[:, :prefix_length], captured["inputs"])
            and torch.equal(teacher_mask[:, :prefix_length], captured["attention"])
            and bool((labels[:, :prefix_length] == -100).all())
        )
        replay = []
        phase = "replay"
        route = (
            model.moe_controller.route(
                batch.stage2,
                predictions["pooled_query"],
                decoder_visual_summary=model._decoder_visual_summary(batch, predictions),
                decoder_expert_features=model._decoder_expert_features(batch, predictions),
            )
            if model.moe_controller is not None
            else nullcontext()
        )
        with route:
            for step in range(len(captured["raw"])):
                history = captured["sequences"][:, :step].to(device)
                inputs = torch.cat(
                    (captured["inputs"], language.get_input_embeddings()(history)), 1
                )
                attention = torch.cat((captured["attention"], torch.ones_like(history)), 1)
                positions = attention.cumsum(-1) - 1
                positions.masked_fill_(attention == 0, 1)
                logits = language(
                    inputs_embeds=inputs,
                    attention_mask=attention,
                    position_ids=positions,
                    use_cache=False,
                ).logits[:, -1]
                replay.append(logits.detach().float().cpu())
        require(counts["replay_lm"] == len(replay), "PEFT replay accounting mismatch")
        return {
            "generated_ids": captured["sequences"],
            "raw": captured["raw"],
            "processed": captured["processed"],
            "replay": replay,
            "prefix_equal": prefix_equal,
            "counts": counts,
            "allowed_first_ids": tuple(model.alphanumeric_token_ids),
            "eos_id": model.tokenizer.eos_token_id,
        }
    finally:
        for handle in handles:
            handle.remove()
        if had_instance:
            language.generate = old_instance
        else:
            del language.generate


def worker(config, path):
    import torch

    from agrimoe.models.language.cached_visual_prefix_residual_v1 import (
        install_cached_visual_prefix_residual,
    )
    from scripts.audit_agrimoe_visual_features_v1 import extract_pack
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import no_setup_forwards, runtime_contract
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    out = validate(config, True)
    require(os.environ.get("AGRIMOE_CONTRACT_WORKER") == str(out), "Launcher required")
    campaign.authorize(config, path)
    inherited_fds = [int(x) for x in os.environ["AGRIMOE_CONTRACT_FDS"].split(",")]
    lock_paths = [
        ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261020_v1/run.lock",
        campaign.folder() / "run.lock",
    ]
    require(len(inherited_fds) == 2, "Both leases required")
    for fd, lock_path in zip(inherited_fds, lock_paths):
        inherited, locked = os.fstat(fd), lock_path.stat()
        require(
            (inherited.st_dev, inherited.st_ino) == (locked.st_dev, locked.st_ino),
            "Wrong lease inode",
        )
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == config["resource"]["gpu_uuid"], "Visibility")
    require(legacy.tree_digest() == config["source_tree_sha256"], "Source changed")
    require(read(out / "provenance.json")["config_sha256"] == digest(path), "Provenance")
    check_gpu_resource(config["resource"])
    require(
        torch.cuda.device_count() == 1
        and normalized_uuid(torch.cuda.get_device_properties(0).uuid)
        == config["resource"]["gpu_uuid"],
        "Actual GPU",
    )
    torch.cuda.set_per_process_memory_fraction(
        20 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    paths = {k: legacy.checked(v) for k, v in config["bindings"].items()}
    checkpoints = {k: legacy.checked(v) for k, v in config["checkpoints"].items()}
    source = read(paths["source_config"])
    for key in ("parent", "vocabulary", "query_config", "moe_config"):
        legacy.checked(source["inputs"][key])
    for name, sha in source["qwen"]["files"].items():
        legacy.checked({"path": str(Path(source["qwen"]["path"]) / name), "sha256": sha})
    crop = legacy.load_module("contract_crop", paths["crop_code"])
    blind = legacy.load_module("contract_blind", paths["blind_code"])
    pack = torch.load(paths["train_pack"], map_location="cpu", weights_only=False)
    extract_pack(pack)
    probes, metadata = pack["probe"], pack["metadata"]["probe"]
    chosen = select_rows(metadata)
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
        install_cached_visual_prefix_residual(model, 256)
        parent = {
            **parent,
            previous.EXTRA_NAME: torch.zeros_like(model.state_dict()[previous.EXTRA_NAME]).cpu(),
        }
        model.requires_grad_(False)
        model.eval()
    evidence, runtime = [], {}
    for arm in ARMS:
        state = (
            parent
            if arm == "parent"
            else torch.load(checkpoints[arm], map_location="cpu", weights_only=False)[
                "trainable_model"
            ]
        )
        require(set(state) == set(parent), "Checkpoint parameter keys differ")
        model.load_state_dict(state, strict=False)
        require(
            all(torch.equal(model.state_dict()[n].cpu(), v) for n, v in state.items()),
            "Restore differs",
        )
        model.eval()
        crop.mode_guard(model)
        controls = runtime_contract(model)
        before = legacy.fingerprint(model.state_dict())
        seed_everything(SETTINGS["seed"])
        for condition in CONDITIONS:
            for index in chosen:
                sample = probes[index]
                if condition == "zero_visual":
                    sample = crop.base.transform_stage2_sample(sample, "zero_visual")
                elif condition == "wrong_visual":
                    donors = [
                        i
                        for i, r in enumerate(metadata)
                        if r["source"] == metadata[index]["source"]
                        and r["entity"] != metadata[index]["entity"]
                    ]
                    donor = min(donors, key=lambda i: metadata[i]["sample_id"])
                    sample = crop.base.transform_stage2_sample(
                        sample, "wrong_visual", source=probes[donor]
                    )
                batch = collator(crop.base.blind([sample])).to("cuda:0")
                blind.assert_label_blind(batch)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    row = capture_request(model, batch, "cuda:0")
                evidence.append(
                    {
                        "arm": arm,
                        "condition": condition,
                        "position": index,
                        "source": metadata[index]["source"],
                        **row,
                    }
                )
        after = legacy.fingerprint(model.state_dict())
        require(before == after and runtime_contract(model) == controls, "Evaluation changed state")
        runtime[arm] = {"state_before": before, "state_after": after, "controls": controls}
    torch.save(evidence, out / "private_evidence.pt")
    write(
        out / "runtime.json",
        {
            "arms": runtime,
            "chosen_positions": chosen,
            "gpu_uuid": config["resource"]["gpu_uuid"],
            "optimizer_updates": 0,
            "backward_calls": 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
    )
    write(
        out / "measurement_seal.json",
        {
            "sealed_before_analysis": True,
            "artifacts": {name: digest(out / name) for name in SEALED},
        },
    )


def run(config, path, uuid):
    out = validate(config, True)
    require(uuid == config["resource"]["gpu_uuid"], "Explicit UUID required")
    plan = campaign.authorize(config, path)
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    _clean_git(ROOT, ["agrimoe", "scripts", "tests", "configs"])
    _clean_git(
        campaign.CAMPAIGN.parent.parent, ["plans", "workflow.json", "program.md", "AGENTS.md"]
    )
    require(legacy.tree_digest() == config["source_tree_sha256"], "Source not frozen")
    require(not out.exists(), "No overwrite/retry")
    check_gpu_resource(config["resource"])
    with campaign.reserve(config, digest(path)) as lease:
        out.mkdir(exist_ok=False)
        write(out / "registration.json", config)
        controller = campaign.CAMPAIGN.parent.parent
        write(
            out / "provenance.json",
            {
                "config_sha256": digest(path),
                "project_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                "controller_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=controller, text=True
                ).strip(),
                "source_tree_sha256": legacy.tree_digest(),
                "plan_sha256": digest(plan),
                "campaign_sha256": digest(campaign.CAMPAIGN),
                "reservation_sha256": digest(lease["reservation"]),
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
            CUDA_VISIBLE_DEVICES=uuid,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            AGRIMOE_CONTRACT_WORKER=str(out),
            AGRIMOE_CONTRACT_FDS=",".join(map(str, lease["fds"])),
        )
        cmd = [
            sys.executable,
            "-m",
            "scripts.diagnose_agrimoe_generation_contract_v1",
            "--mode",
            "worker",
            "--config",
            str(path),
            "--config-sha256",
            digest(path),
        ]
        with (out / "run.log").open("x") as log:
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=lease["fds"],
            )
            try:
                code = proc.wait(timeout=max(0, lease["deadline"] - time.monotonic() - 10))
                require(code == 0, "Worker failed; preserve evidence, no automatic retry")
            except BaseException as exc:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                write(
                    out / "failure.json",
                    {
                        "reason": type(exc).__name__,
                        "automatic_retry": False,
                        "exit_code": proc.returncode,
                    },
                )
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("validate", "run", "worker", "audit"), default="validate"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256")
    parser.add_argument("--authorize-gpu-uuid")
    args = parser.parse_args(argv)
    config = read(args.config)
    validate(config, args.mode != "validate")
    if args.mode != "validate":
        require(args.config_sha256 == digest(args.config), "Explicit registration SHA required")
    if args.mode == "run":
        run(config, args.config.resolve(), args.authorize_gpu_uuid)
    elif args.mode == "worker":
        worker(config, args.config.resolve())
    elif args.mode == "audit":
        from scripts.audit_agrimoe_generation_contract_v1 import audit

        audit(config, digest(args.config))
        print("CPU_AUDIT_PASS: logits contract diagnostic, not accuracy or SOTA")
    else:
        print("METADATA_VALID: no model or data loaded")


if __name__ == "__main__":
    main()
