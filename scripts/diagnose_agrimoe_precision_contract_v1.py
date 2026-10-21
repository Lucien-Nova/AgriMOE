"""Same-checkpoint BF16/FP32 cache replay diagnostic; no parameter updates."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

from scripts import agrimoe_bounded_checkpoint_v2 as shared
from scripts.diagnose_agrimoe_generation_contract_v1 import capture_request, select_rows

TRIAL = "agrimoe_precision_contract_20261021_v1"
BUDGET = {
    "optimizer_updates": 0,
    "backward_calls": 0,
    "stage2_forwards": 24,
    "generation_requests": 24,
    "generation_lm_forwards_max": 2304,
    "replay_lm_forwards_max": 192,
}
SETTINGS = {
    "precisions": ["bf16", "fp32"],
    "rows_per_source": 2,
    "max_new_tokens": 96,
    "min_new_tokens": 2,
    "replay_steps": 8,
    "seed": 20261021,
    "bf16_atol": 0.125,
    "bf16_rtol": 0.01,
    "fp32_atol": 1e-4,
    "fp32_rtol": 1e-5,
    "processor_atol": 2e-6,
    "processor_rtol": 2e-7,
    "repetition_penalty": 1.05,
    "disable_tf32": True,
}
SEALED = ("registration.json", "provenance.json", "private_evidence.pt", "runtime.json")


def validate(config, ready=False):
    out = shared.validate_common(config, TRIAL, "agrimoe.precision_contract.v1", ready)
    shared.require(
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
            "source_tree_sha256",
        },
        "Config fields",
    )
    shared.require(config["budget"] == BUDGET and config["settings"] == SETTINGS, "Protocol")
    return out


def worker(config, path):
    out = validate(config, True)
    shared.worker_precheck(config, path, out)
    import torch

    from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract
    from scripts.run_agrimoe_track_b import seed_everything

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, state, collator, pack, crop, blind = shared.load_parent(config)
    del state
    chosen = select_rows(pack["metadata"]["probe"])
    evidence, runtime = [], {}
    for precision in SETTINGS["precisions"]:
        if precision == "fp32":
            model.float()
        model.eval()
        crop.mode_guard(model)
        before = shared.legacy.fingerprint(model.state_dict())
        controls = runtime_contract(model)
        seed_everything(SETTINGS["seed"])
        for condition in ("correct", "zero_visual", "wrong_visual"):
            for index in chosen:
                sample = shared.condition_sample(pack, index, condition, crop)
                batch = collator(crop.base.blind([sample])).to("cuda:0")
                blind.assert_label_blind(batch)
                context = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if precision == "bf16"
                    else nullcontext()
                )
                with torch.no_grad(), context:
                    row = capture_request(model, batch, "cuda:0")
                evidence.append(
                    {
                        "precision": precision,
                        "condition": condition,
                        "position": index,
                        "source": pack["metadata"]["probe"][index]["source"],
                        **row,
                    }
                )
        after = shared.legacy.fingerprint(model.state_dict())
        shared.require(
            before == after and controls == runtime_contract(model), "State/controls changed"
        )
        runtime[precision] = {
            "state_before": before,
            "state_after": after,
            "controls": controls,
            "language_parameter_dtype": str(next(model.language_model.parameters()).dtype),
        }
    torch.save(evidence, out / "private_evidence.pt")
    shared.write(
        out / "runtime.json",
        {
            "precisions": runtime,
            "chosen_positions": chosen,
            "gpu_uuid": config["resource"]["gpu_uuid"],
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "optimizer_updates": 0,
            "backward_calls": 0,
            "tf32_enabled": False,
        },
    )
    shared.write(
        out / "measurement_seal.json",
        {
            "sealed_before_analysis": True,
            "artifacts": {name: shared.digest(out / name) for name in SEALED},
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("validate", "run", "worker", "audit"), default="validate"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256")
    parser.add_argument("--authorize-gpu-uuid")
    args = parser.parse_args(argv)
    config = shared.read(args.config)
    validate(config, args.mode != "validate")
    if args.mode != "validate":
        shared.require(args.config_sha256 == shared.digest(args.config), "Explicit config SHA")
    if args.mode == "run":
        shared.run(
            config,
            args.config.resolve(),
            args.authorize_gpu_uuid,
            "scripts.diagnose_agrimoe_precision_contract_v1",
            validate,
        )
    elif args.mode == "worker":
        worker(config, args.config.resolve())
    elif args.mode == "audit":
        from scripts.audit_agrimoe_precision_contract_v1 import audit

        audit(config, args.config_sha256)
        print("CPU_AUDIT_PASS: precision diagnostic, not promotion")
    else:
        print("METADATA_VALID: no model/data opened")


if __name__ == "__main__":
    main()
