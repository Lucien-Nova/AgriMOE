"""Shared fixed-input loading and bounded launching for the new campaign only."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from scripts import agrimoe_campaign_20261022_v5 as campaign
from scripts import agrimoe_mean_residual_protocol_v1 as prior
from scripts import diagnose_agrimoe_update_stability_v1 as legacy
from scripts.agrimoe_prefix_probe_protocol_v1 import digest, read, require, write

ROOT = campaign.ROOT


def validate_common(config, trial, schema, ready=False):
    require(
        config["schema"] == schema and config["experiment_id"] == trial,
        "Trial identity",
    )
    require(config["output_dir"] == "outputs/" + trial, "Output identity")
    require(
        digest(prior.shared.REFERENCE) == prior.shared.REFERENCE_SHA,
        "Pinned reference changed",
    )
    require(
        config["bindings"] == read(prior.shared.REFERENCE)["bindings"], "Input bindings"
    )
    r = config["resource"]
    require(
        r == {**prior.shared.RESOURCE, "gpu_uuid": r["gpu_uuid"]}
        and prior.shared.gpu_uuid(r["gpu_uuid"]),
        "Resource contract",
    )
    if ready:
        require(
            config["execution_enabled"] is True
            and config["approved_by_user"] is True
            and bool(config["authorization_reference"])
            and prior.shared.sha(config["source_tree_sha256"]),
            "Not ready",
        )
    out = ROOT / config["output_dir"]
    require(out.resolve() == out, "Output escape")
    return out


def run(config, path, uuid, module, validate):
    out = validate(config, True)
    require(uuid == config["resource"]["gpu_uuid"], "Explicit device required")
    plan = campaign.authorize(config, path)
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    _clean_git(ROOT, ["agrimoe", "scripts", "tests", "configs"])
    controller = campaign.CAMPAIGN.parent.parent
    _clean_git(controller, ["plans", "workflow.json", "program.md", "AGENTS.md"])
    require(legacy.tree_digest() == config["source_tree_sha256"], "Source not frozen")
    require(not out.exists(), "No retry/overwrite")
    check_gpu_resource(config["resource"])
    with campaign.reserve(config, digest(path)) as lease:
        out.mkdir(exist_ok=False)
        write(out / "registration.json", config)
        write(
            out / "provenance.json",
            {
                "config_sha256": digest(path),
                "source_tree_sha256": legacy.tree_digest(),
                "project_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                "controller_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=controller, text=True
                ).strip(),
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
            AGRIMOE_CHECKPOINT_WORKER=str(out),
            AGRIMOE_CHECKPOINT_FDS=",".join(map(str, lease["fds"])),
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        cmd = [
            sys.executable,
            "-m",
            module,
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
                code = proc.wait(
                    timeout=max(0, lease["deadline"] - time.monotonic() - 10)
                )
                require(code == 0, "Worker failed; retain evidence, no automatic retry")
            except BaseException as exc:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                write(
                    out / "failure.json",
                    {
                        "reason": type(exc).__name__,
                        "exit_code": proc.returncode,
                        "automatic_retry": False,
                    },
                )
                raise


def worker_precheck(config, path, out):
    require(
        os.environ.get("AGRIMOE_CHECKPOINT_WORKER") == str(out), "Launcher required"
    )
    campaign.authorize(config, path)
    fds = [int(v) for v in os.environ["AGRIMOE_CHECKPOINT_FDS"].split(",")]
    locks = [
        ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261020_v1/run.lock",
        ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261021_v1/run.lock",
        ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261022_v1/run.lock",
        ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261022_v2/run.lock",
        ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261022_v3/run.lock",
        ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261022_v4/run.lock",
        campaign.folder() / "run.lock",
    ]
    require(len(fds) == 7, "All seven leases required")
    for fd, lock in zip(fds, locks):
        a, b = os.fstat(fd), lock.stat()
        require((a.st_dev, a.st_ino) == (b.st_dev, b.st_ino), "Lease inode")
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == config["resource"]["gpu_uuid"],
        "Visibility",
    )
    require(legacy.tree_digest() == config["source_tree_sha256"], "Source changed")
    require(
        read(out / "provenance.json")["config_sha256"] == digest(path), "Provenance"
    )
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    check_gpu_resource(config["resource"])
    import torch

    from scripts.diagnose_agrimoe_supervision import normalized_uuid

    require(
        torch.cuda.device_count() == 1
        and normalized_uuid(torch.cuda.get_device_properties(0).uuid)
        == config["resource"]["gpu_uuid"],
        "Actual GPU",
    )
    torch.cuda.set_per_process_memory_fraction(
        20 * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)


def load_parent(config):
    """Open only the authorized pinned training pack/base/parent; no evaluation assets."""
    import torch

    from agrimoe.models.language.cached_visual_prefix_residual_v1 import (
        install_cached_visual_prefix_residual,
    )
    from scripts.audit_agrimoe_visual_features_v1 import extract_pack
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import no_setup_forwards

    paths = {k: legacy.checked(v) for k, v in config["bindings"].items()}
    source = read(paths["source_config"])
    for k in ("parent", "vocabulary", "query_config", "moe_config"):
        legacy.checked(source["inputs"][k])
    for name, sha in source["qwen"]["files"].items():
        legacy.checked(
            {"path": str(Path(source["qwen"]["path"]) / name), "sha256": sha}
        )
    crop = legacy.load_module("checkpoint_crop", paths["crop_code"])
    blind = legacy.load_module("checkpoint_blind", paths["blind_code"])
    pack = torch.load(paths["train_pack"], map_location="cpu", weights_only=False)
    extract_pack(pack)
    with no_setup_forwards():
        model, bank, collator = crop.shared.build(
            {
                "checkpoint": paths["base_bank"],
                "optimizer_audit": paths["optimizer_audit"],
            },
            source,
            {
                "parent": config["bindings"]["base_bank"],
                "adapted": config["bindings"]["base_bank"],
            },
        )
        del bank
        crop.disable_language_checkpointing(model)
        state = torch.load(paths["parent"], map_location="cpu", weights_only=False)[
            "trainable_model"
        ]
        install_cached_visual_prefix_residual(model, 256)
        state = {
            **state,
            prior.EXTRA_NAME: torch.zeros_like(
                model.state_dict()[prior.EXTRA_NAME]
            ).cpu(),
        }
        model.load_state_dict(state, strict=False)
        require(
            all(torch.equal(model.state_dict()[n].cpu(), v) for n, v in state.items()),
            "Parent restore",
        )
        model.requires_grad_(False)
        model.eval()
        crop.mode_guard(model)
    return model, state, collator, pack, crop, blind


def condition_sample(pack, index, condition, crop):
    probes, metadata = pack["probe"], pack["metadata"]["probe"]
    sample = probes[index]
    if condition == "zero_visual":
        return crop.base.transform_stage2_sample(sample, "zero_visual")
    if condition == "wrong_visual":
        donors = [
            i
            for i, r in enumerate(metadata)
            if r["source"] == metadata[index]["source"]
            and r["entity"] != metadata[index]["entity"]
        ]
        donor = min(donors, key=lambda i: metadata[i]["sample_id"])
        return crop.base.transform_stage2_sample(
            sample, "wrong_visual", source=probes[donor]
        )
    require(condition == "correct", "Condition")
    return sample


def verify_seal_and_receipt(config, config_sha, out, sealed):
    require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU visibility")
    require(not (out / "failure.json").exists(), "Failed model run")
    require(
        read(out / "registration.json") == config
        and digest(out / "registration.json") == config_sha,
        "Registration",
    )
    seal = read(out / "measurement_seal.json")
    require(
        seal["sealed_before_analysis"] is True
        and set(seal["artifacts"]) == set(sealed),
        "Seal fields",
    )
    for name, sha in seal["artifacts"].items():
        require(digest(out / name) == sha, "Seal changed")
    pro = read(out / "provenance.json")
    require(
        pro["source_tree_sha256"] == config["source_tree_sha256"]
        and pro["config_sha256"] == config_sha,
        "Provenance",
    )
    reservation = campaign.folder() / (config["experiment_id"] + ".reservation.json")
    receipt = read(campaign.folder() / (config["experiment_id"] + ".completion.json"))
    require(
        pro["reservation_sha256"] == digest(reservation)
        and receipt["launcher_succeeded"] is True
        and receipt["config_sha256"] == config_sha
        and receipt["reserved_seconds"] == 7200
        and 0 <= receipt["elapsed_seconds"] <= 7200,
        "Receipt",
    )
    reservations = list(campaign.folder().glob("*.reservation.json"))
    require(
        len(reservations) <= 8
        and all(read(p)["reserved_seconds"] == 7200 for p in reservations)
        and not (campaign.folder() / "budget_overrun.json").exists(),
        "Campaign overrun",
    )
    return pro, receipt
