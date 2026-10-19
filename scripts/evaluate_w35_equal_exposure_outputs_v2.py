"""Registered Stage2Collator repair, composing the unchanged v1 CPU/GPU helpers.

Print a registration proposal with --print-registration-template; registration is manual.
Only output/logdir/gpu_lock are projected from the fixed source configuration. Legacy
artifacts retain SOURCE_SHA so v1's final registration replay remains intact. V2's
configuration SHA and CPU boundary audit live in logdir, outside the legacy terminal
artifact roster. Report mode is unsupported and fails before any artifact access.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path

from scripts import evaluate_w35_equal_exposure_outputs as v1
from scripts.w35_complete_monitor_audit import blind_monitor_batch

ROOT = v1.ROOT
SOURCE_PATH = ROOT / "configs/formal_comparisons/stage3/w35_equal_exposure_outputs_gpu2_v1.json"
SOURCE_SHA = "f79e2e8f41bdbc61f2ef260141643d728a146c136e8ffa35f83679a4b281c052"
SOURCE = {"path": str(SOURCE_PATH), "sha256": SOURCE_SHA}
OLD_OUTPUT = "outputs/w35_equal_exposure_monitor_outputs_20260908_v1"
OLD_LOGDIR = "logs/w35_equal_exposure_monitor_outputs_20260908_v1"
PATH_MAPPING = {
    "output": {"from": OLD_OUTPUT, "to": OLD_OUTPUT.removesuffix("v1") + "v2"},
    "logdir": {"from": OLD_LOGDIR, "to": OLD_LOGDIR.removesuffix("v1") + "v2"},
    "gpu_lock": {
        "from": OLD_LOGDIR + "/run.lock",
        "to": OLD_LOGDIR.removesuffix("v1") + "v2/run.lock",
    },
}
FAILURE_EVIDENCE = {
    "gpu_log": {
        "path": str(ROOT / OLD_LOGDIR / "GPU_OUTPUTS.log"),
        "sha256": "f1a0a742374bf38072f333f7a3994f555efd5dee17d99f7c342dab687f65771f",
    },
    "state": {
        "path": str(ROOT / OLD_OUTPUT / "state.json"),
        "sha256": "961d2b22c055347dcbcde832c082ee89454e4bc77e70aaa94116d32eb7685c98",
    },
    "model_identity": {
        "path": str(ROOT / OLD_OUTPUT / "gpu/model_identity.json"),
        "sha256": "8a9a486a3ea498d2b2d538c75b9297237ad7196e83c76c9edf339516893f37bc",
    },
}
IMPLEMENTATION = (
    Path(__file__).resolve(),
    ROOT / "tests/test_w35_equal_exposure_outputs_v2.py",
)
FIXED = {
    "schema_version": 1,
    "status": "EQUAL_EXPOSURE_OUTPUTS_V2_REGISTERED",
    "repair": "stage2_collator_injection_only",
    "artifact_config_sha256": SOURCE_SHA,
    "sample_count": 332,
    "sample_request_budget": 3652,
    "automatic_training": False,
    "automatic_promotion": False,
    **v1.ZERO_WORK,
}
BOUNDARY = {
    "sample_count": 332,
    "batches_checked": 332,
    "collator": "agrimoe.data.stage2.Stage2Collator",
    "sample_type": "VisionLanguageSample(Stage2Sample)",
    "batch_type": "VisionLanguageBatch(Stage2Batch)",
    "reference_passed_to_model": False,
    "concept_targets_zero": True,
    "concept_mask_zero": True,
    "model_forwards": 0,
}


@dataclass(frozen=True)
class Registration:
    path: Path
    digest: str
    record: dict
    config: dict
    train: dict
    training: dict
    bound: dict
    cases: list[dict]


def registration_template() -> dict:
    """Return a proposal without writing or registering anything."""
    return {
        **FIXED,
        "source_config": dict(SOURCE),
        "failure_evidence": copy.deepcopy(FAILURE_EVIDENCE),
        "path_mapping": copy.deepcopy(PATH_MAPPING),
        "implementation": [{"path": str(p), "sha256": v1.sha256(p)} for p in IMPLEMENTATION],
    }


def project_config(original: dict, mapping: dict) -> dict:
    if mapping != PATH_MAPPING:
        raise ValueError("Only the registered v1-to-v2 output path mapping is allowed")
    v1.source.require_fields(
        original,
        {
            **v1.FIXED,
            "sample_request_budget": 3652,
            **{k: v["from"] for k, v in PATH_MAPPING.items()},
        },
        "Original output scope",
    )
    for entry in mapping.values():
        path = ROOT / entry["to"]
        if path.resolve() != path:
            raise ValueError("Output mapping must not traverse symlinks")
    return {**copy.deepcopy(original), **{k: v["to"] for k, v in mapping.items()}}


def load_registration(path: Path, digest: str, mode: str) -> Registration:
    if mode not in ("cpu", "gpu"):
        raise ValueError("Unknown v2 mode")
    visible = v1.FIXED["gpu_uuid"] if mode == "gpu" else ""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != visible:
        raise PermissionError("Wrong CPU/GPU visibility")
    record = v1.source.read_bound({"path": str(path), "sha256": digest})
    if set(record) != set(FIXED) | {
        "source_config",
        "failure_evidence",
        "path_mapping",
        "implementation",
    }:
        raise ValueError("Unknown or missing v2 registration fields; no source overrides")
    v1.source.require_fields(record, FIXED, "V2 repair scope")
    v1.source.require_fields(
        record,
        {
            "source_config": SOURCE,
            "failure_evidence": FAILURE_EVIDENCE,
            "path_mapping": PATH_MAPPING,
        },
        "V2 frozen source/evidence/mapping",
    )
    entries = record["implementation"]
    if (
        not isinstance(entries, list)
        or len(entries) != 2
        or any(set(e) != {"path", "sha256"} for e in entries)
        or {e["path"] for e in entries} != {str(p) for p in IMPLEMENTATION}
    ):
        raise ValueError("Bind exactly the new v2 driver and CPU tests")
    v1.source.check_implementation(record)
    for entry in FAILURE_EVIDENCE.values():
        v1.checked(entry)
    # Replay the original registration, including implementation hashes and resource policy.
    original, train, training, bound, cases = v1.load_registration(SOURCE_PATH, SOURCE_SHA, mode)
    config = project_config(original, record["path_mapping"])
    if len(cases) != 11 or config["cases"] != cases:
        raise ValueError("All eleven original cases and 3652 requests are required")
    return Registration(path.resolve(), digest, record, config, train, training, bound, cases)


def preflight_batches(prepared: dict, torch) -> dict:
    from agrimoe.data import (
        Stage2Batch,
        Stage2Collator,
        Stage2Sample,
        VisionLanguageBatch,
        VisionLanguageSample,
    )

    records, plans, collator = (prepared[k] for k in ("records", "plans", "collator"))
    if type(collator) is not Stage2Collator:
        raise TypeError("Blind inference requires Stage2Collator")
    if len(records) != 332 or len(plans) != 332:
        raise ValueError("Preflight requires all 332 monitor samples")
    ids, modes = [], Counter()
    for record, plan in zip(records, plans):
        sample = record["sample"]
        if type(sample) is not VisionLanguageSample or type(sample.stage2) is not Stage2Sample:
            raise TypeError("Expected VisionLanguageSample(Stage2Sample)")
        stage2 = sample.stage2
        if any(
            isinstance(getattr(stage2, f.name), torch.Tensor)
            and getattr(stage2, f.name).device.type != "cpu"
            for f in fields(stage2)
        ):
            raise ValueError("Preflight inputs must already be on CPU")
        batch = blind_monitor_batch(sample, collator)
        if type(batch) is not VisionLanguageBatch or type(batch.stage2) is not Stage2Batch:
            raise TypeError("Expected VisionLanguageBatch(Stage2Batch)")
        if (
            batch.answers != ("",)
            or batch.stage2.concept_mask.any()
            or batch.stage2.concept_targets.any()
        ):
            raise ValueError("Reference or concepts crossed the inference boundary")
        if any(
            isinstance(getattr(batch.stage2, f.name), torch.Tensor)
            and getattr(batch.stage2, f.name).device.type != "cpu"
            for f in fields(batch.stage2)
        ):
            raise ValueError("Preflight batches must remain on CPU")
        if (
            batch.questions != (sample.question,)
            or batch.answer_modes != (sample.answer_mode,)
            or batch.options != (tuple(sample.options),)
            or batch.valid_letters != (tuple(sample.valid_letters),)
            or batch.stage2.sample_ids != (plan["sample_id"],)
            or plan["sample_id"] != stage2.sample_id
            or not torch.equal(batch.stage2.visual_tokens[0], stage2.visual_tokens)
            or not torch.equal(batch.stage2.modality_ids[0], stage2.modality_ids)
        ):
            raise ValueError("Public monitor identity or inputs changed during collation")
        ids.append(stage2.sample_id)
        modes[sample.answer_mode] += 1
    if len(set(ids)) != 332:
        raise ValueError("Monitor sample identities must be unique")
    return {**BOUNDARY, "sample_ids_sha256": v1.source.json_digest(ids), "mode_counts": dict(modes)}


def prepare(reg: Registration, torch, w29) -> tuple[dict, dict]:
    from agrimoe.data import ConceptVocabulary, Stage2Collator

    prepared = v1.prepare(
        reg.config,
        reg.train,
        reg.training,
        reg.bound,
        reg.cases,
        SOURCE_SHA,
        torch,
        w29,
        ConceptVocabulary,
        Stage2Collator,
    )
    return prepared, preflight_batches(prepared, torch)


def identity(reg: Registration) -> dict:
    return {
        "v2_config_sha256": reg.digest,
        "artifact_config_sha256": SOURCE_SHA,
        "path_mapping": reg.record["path_mapping"],
        "failure_evidence": reg.record["failure_evidence"],
    }


@contextmanager
def stage_lock(reg: Registration, *, create: bool = False):
    logdir = ROOT / reg.config["logdir"]
    if create:
        logdir.mkdir(parents=True, exist_ok=True)
    with (logdir / "v2.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def cpu_binding(reg: Registration, preflight: dict) -> dict:
    return {
        "status": "V2_CPU_PREFLIGHT_PASS",
        **identity(reg),
        "preflight": preflight,
        "cpu_audit_sha256": v1.sha256(ROOT / reg.config["output"] / "cpu_audit.json"),
    }


def write_cpu(reg: Registration, prepared: dict, preflight: dict) -> None:
    out, logdir = ROOT / reg.config["output"], ROOT / reg.config["logdir"]
    if (logdir / "v2_cpu_audit.json").exists():
        raise FileExistsError("Never replace a v2 CPU audit")
    out.mkdir(parents=True, exist_ok=False)
    v1.write_json(out / "cpu_audit.json", prepared["cpu"])
    binding = cpu_binding(reg, preflight)
    v1.write_json(logdir / "v2_cpu_audit.json", binding)
    v1.write_json(
        out / "state.json",
        {
            "phase": "CPU_PREFLIGHT_PASS",
            "config_sha256": SOURCE_SHA,
            "cpu_audit_sha256": binding["cpu_audit_sha256"],
        },
    )


def verify_cpu(reg: Registration, prepared: dict, preflight: dict) -> dict:
    out = ROOT / reg.config["output"]
    binding = json.loads((ROOT / reg.config["logdir"] / "v2_cpu_audit.json").read_text())
    if binding != cpu_binding(reg, preflight):
        raise ValueError("V2 CPU boundary audit did not replay")
    cpu = v1.source.read_bound(
        {"path": str(out / "cpu_audit.json"), "sha256": binding["cpu_audit_sha256"]}
    )
    if cpu != prepared["cpu"]:
        raise ValueError("Original complete CPU audit did not replay")
    state = json.loads((out / "state.json").read_text())
    v1.source.require_fields(
        state,
        {
            "phase": "CPU_PREFLIGHT_PASS",
            "config_sha256": SOURCE_SHA,
            "cpu_audit_sha256": binding["cpu_audit_sha256"],
        },
        "V2 launch requires the unreplaced CPU pass",
    )
    if {p.name for p in out.iterdir()} != {"cpu_audit.json", "state.json"}:
        raise FileExistsError("Never restart or mix prior output artifacts")
    return state


def completion_binding(reg: Registration) -> dict:
    return {
        "status": "V2_OUTPUTS_COMPLETED",
        **identity(reg),
        "completion_sha256": v1.sha256(ROOT / reg.config["output"] / "completion.json"),
        "v2_cpu_audit_sha256": v1.sha256(ROOT / reg.config["logdir"] / "v2_cpu_audit.json"),
    }


def revalidate(reg: Registration, mode: str) -> None:
    if load_registration(reg.path, reg.digest, mode) != reg:
        raise ValueError("V2 registration changed during execution")


def run_gpu(
    reg: Registration, prepared: dict, preflight: dict, torch, np, w29, w35, visual, common
) -> None:
    state = verify_cpu(reg, prepared, preflight)
    revalidate(reg, "gpu")
    # This is the sole projection. The legacy loop retains its lock, resource checks,
    # frozen guards, all-case reference barrier, and original final SHA replay.
    runtime = {
        **reg.config,
        "cpu_audit_sha256": state["cpu_audit_sha256"],
        "registration_path": str(SOURCE_PATH),
    }
    v1.run_gpu(
        runtime,
        reg.train,
        reg.training,
        reg.cases,
        prepared,
        SOURCE_SHA,
        torch,
        np,
        w29,
        w35,
        visual,
        common,
    )
    revalidate(reg, "gpu")
    v1.write_json(ROOT / reg.config["logdir"] / "v2_completion.json", completion_binding(reg))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--mode", choices=("cpu", "gpu", "report"))
    parser.add_argument("--print-registration-template", action="store_true")
    args = parser.parse_args(argv)
    if args.print_registration_template:
        if args.config or args.sha256 or args.mode:
            parser.error("Template printing cannot execute a registered mode")
        print(json.dumps(registration_template(), indent=2, ensure_ascii=False))
        return
    if not args.config or not args.sha256 or not args.mode:
        parser.error("Registered execution requires --config, --sha256 and --mode")
    if args.mode == "report":
        raise NotImplementedError("V2 report requires a separately registered compatible entry")
    reg = load_registration(args.config, args.sha256, args.mode)
    v1.install_registered_bridge(v1.checked(reg.bound["frozen"]["runtime_snapshot"]))
    import torch

    from scripts import train_uft_r2s_w29_unified_batch1 as w29

    prepared, preflight = prepare(reg, torch, w29)
    with stage_lock(reg, create=args.mode == "cpu"):
        if args.mode == "cpu":
            write_cpu(reg, prepared, preflight)
        else:
            import numpy as np

            from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
            from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35
            from scripts import w35_visual_dependence as visual

            run_gpu(reg, prepared, preflight, torch, np, w29, w35, visual, common)
    print(json.dumps({"mode": args.mode, **identity(reg), "automatic_promotion": False}))


if __name__ == "__main__":
    main()
