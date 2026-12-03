"""Audit actual v9 expert dispatch on the matched PlantExpertVQA sample."""
from __future__ import annotations

import argparse
import os
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import torch

from scripts import agrimoe_four_dataset_ablation_v1 as ablation
from scripts.agrimoe_paper_campaign_v1 import plain_controls
from scripts.compare_agrimoe_short_decode_v1 import digest

ROOT = Path(__file__).resolve().parents[1]
LAYERS = tuple(range(24, 36))


def count_routes(indices, weights, num_experts=4):
    """Count Top-2 candidates and positive-weight dispatches in a dense, unpadded batch."""
    if indices.shape != weights.shape or indices.ndim != 3 or indices.shape[0] != 1:
        raise ValueError("Expected matching batch-one route tensors")
    if indices.shape[-1] != 2:
        raise ValueError("Expected two candidate routes per token")
    ids = indices.detach().cpu().reshape(-1)
    admitted = weights.detach().cpu().reshape(-1) > 0
    if bool((ids < 0).any()) or bool((ids >= num_experts).any()):
        raise ValueError("Invalid expert index")
    return torch.stack(
        (
            torch.bincount(ids, minlength=num_experts),
            torch.bincount(ids[admitted], minlength=num_experts),
        )
    )


def run(registration, expected_sha):
    from agrimoe.data.stage4_cache import atomic_write_json
    from scripts import agrimoe_lora_scale_data_v1 as data
    from scripts.agrimoe_deterministic_update_v1 import strict_determinism
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import _clean_git
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint, tree_digest
    from scripts.run_agrimoe_track_b import seed_everything
    from scripts.train_agrimoe_lora_scale_v1 import seal_directory
    from scripts.train_agrimoe_mean_residual_v1 import Requests
    from scripts.tune_agrimoe_regularizer_lifecycle_v1 import check_gpu_resource

    d = ablation.shared.d
    d.require(digest(registration) == expected_sha, "Frozen registration bytes")
    c = d.read(registration)
    _clean_git(ROOT, ["scripts", "agrimoe", "tests", "configs"])
    d.require(
        tree_digest() == c["source_tree_sha256"] and c["prefills"] == 576,
        "Registered source and budget",
    )
    source_path = d.checked(ROOT, c["ablation_registration"])
    source_config = d.read(source_path)
    origin = d.read(d.checked(ROOT, c["ablation_audit"]))
    d.require(
        origin["status"] == "CPU_EVIDENCE_AUDIT_PASS"
        and origin["audited_requests"] == 25088,
        "Completed source ablation",
    )
    _, _, _, meta, cohort = ablation.planned_inputs(source_config)
    d.require(
        ablation.cohort_digest(cohort)
        == source_config["cohort_sha256"]
        == origin["cohort_sha256"],
        "Exact ablation cohort",
    )
    rows = [
        (i, task, sample_id)
        for i, dataset, task, sample_id in cohort
        if dataset == "PlantExpertVQA"
    ]
    counts = Counter(task for _, task, _ in rows)
    d.require(len(counts) == 9 and set(counts.values()) == {64}, "Nine strata of 64")
    cache = source_config["test_cache"]
    samples = ablation.test_samples(cache["path"], cache["sha256"])

    root = ROOT / c["output_dir"]
    root.mkdir(exist_ok=False)
    (root / "registration.json").write_bytes(registration.read_bytes())

    def progress(phase, completed=0):
        atomic_write_json(
            root / "progress.json",
            dict(phase=phase, completed=completed, total=len(rows)),
        )

    progress("loading")
    uuid = c["gpu_uuid"]
    d.require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == uuid, "Registered GPU visibility"
    )
    check_gpu_resource(
        dict(
            gpu_uuid=uuid, min_free_bytes=24 * 1024 ** 3, require_no_compute_apps=False
        )
    )
    props = torch.cuda.get_device_properties(0)
    d.require(
        torch.cuda.device_count() == 1 and normalized_uuid(props.uuid) == uuid,
        "Registered GPU identity",
    )
    torch.cuda.set_per_process_memory_fraction(20 * 1024 ** 3 / props.total_memory)
    torch.set_num_threads(1)

    with strict_determinism():
        frozen = d.read(d.checked(ROOT, source_config["model_freeze"]))
        balance = d.read(d.checked(ROOT, frozen["source_registration"]))
        source, record, _, _, _, _ = data.base_inputs(balance)
        model, collator, crop, blind = d.load_model(
            source, record, Path(balance["asset_root"])
        )
        bank = torch.load(
            d.checked(ROOT, frozen["checkpoint"]),
            map_location="cpu",
            weights_only=False,
        )
        d.restore_bank(model, bank["trainable_model"])
        del bank
        before = fingerprint(model.state_dict())
        controls = plain_controls(model)
        previous = d.read(
            Path(frozen["completed_run"]) / "candidate/final_runtime.json"
        )
        d.require(
            before == previous["after_model"]
            and controls["runtime"] == previous["after_controls"],
            "Exact frozen v9 runtime",
        )
        controller = model.moe_controller
        d.require(tuple(controller.layer_indices) == LAYERS, "Registered MoE layers")
        d.require(
            all(len(layer.specialists) == 4 for layer in controller.layers),
            "Four experts per layer",
        )
        totals = {task: torch.zeros((12, 2, 4), dtype=torch.int64) for task in counts}
        route_rows = {}
        expert_batches = torch.zeros((12, 4), dtype=torch.int64)

        def observe_router(layer_index):
            def observe(module, args, output):
                indices, weights, diagnostics = output
                d.require(layer_index not in route_rows, "One router call per layer")
                value = count_routes(indices, weights)
                dropped = round(float(diagnostics.dropped_fraction) * indices.numel())
                d.require(
                    int(value[0].sum() - value[1].sum()) == dropped,
                    "Capacity accounting differs",
                )
                route_rows[layer_index] = value

            return observe

        def observe_expert(layer_index, expert_index):
            def observe(module, args):
                expert_batches[layer_index, expert_index] += args[0].shape[0]

            return observe

        with ExitStack() as stack, Requests(model) as observed:
            for j, layer in enumerate(controller.layers):
                stack.callback(
                    layer.router.register_forward_hook(observe_router(j)).remove
                )
                for k, expert in enumerate(layer.specialists):
                    stack.callback(
                        expert.register_forward_pre_hook(observe_expert(j, k)).remove
                    )
            for position, (index, task, sample_id) in enumerate(rows):
                sample = samples[index]
                d.require(
                    sample.stage2.sample_id == sample_id == meta[index]["sample_id"]
                    and visual_sha(sample) == meta[index]["visual_sha256"],
                    "Frozen visual identity",
                )
                clean = replace(
                    sanitize_sample(sample, format_question=False),
                    answer="__INFERENCE_ONLY__",
                )
                batch = collator([clean]).to("cuda:0")
                blind.assert_label_blind(batch)
                d.require(
                    batch.questions == (sample.question,)
                    and d.prompt_hash(batch.questions[0])
                    == meta[index]["prompt_sha256"],
                    "Frozen prompt",
                )
                crop.mode_guard(model)
                route_rows.clear()
                expert_batches.zero_()
                seed_everything(20261117 + index)
                observed.begin("gen", "v9", "correct", position)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    # One generated token requires only prefill. Its text is never saved or scored.
                    model.generate(batch, max_new_tokens=1, min_new_tokens=1)
                observed.end()
                trace = observed.records.pop()
                d.require(
                    trace["lm"] == trace["stage2"] == 1
                    and set(route_rows) == set(range(12)),
                    "Exactly one prefill across all layers",
                )
                layer_counts = torch.stack([route_rows[j] for j in range(12)])
                d.require(
                    torch.equal(layer_counts[:, 1, :], expert_batches),
                    "Actual expert calls match active routes",
                )
                d.require(
                    layer_counts[:, 0, :].sum(-1).unique().numel() == 1,
                    "Valid token count agrees across layers",
                )
                totals[task] += layer_counts
                if (position + 1) % 16 == 0:
                    progress("prefill", position + 1)
        d.require(
            fingerprint(model.state_dict()) == before
            and plain_controls(model) == controls,
            "Frozen model and router controls",
        )
        summary = dict(
            status="CPU_EVIDENCE_AUDIT_PASS",
            experiment_id=c["experiment_id"],
            optimizer_updates=0,
            prefill_forward_count=len(rows),
            layer_indices=LAYERS,
            model_sha256=before,
            cohort_sha256=origin["cohort_sha256"],
            gpu_uuid=uuid,
            by_task={
                task: dict(
                    samples=counts[task],
                    candidate=value[:, 0].tolist(),
                    dispatched=value[:, 1].tolist(),
                )
                for task, value in sorted(totals.items())
            },
        )
        atomic_write_json(root / "audit_summary.json", summary)
        seal_directory(
            root, "measurement_seal.json", ["registration.json", "audit_summary.json"]
        )
        progress("complete", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    args = parser.parse_args()
    run(args.config.resolve(), args.config_sha256)
