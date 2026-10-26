"""Matched bridge+LoRA arms, with train-only semantic alignment as the single factor."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

from scripts import agrimoe_direct_residual_protocol_v4 as p
from scripts.agrimoe_accumulated_step_v1 import AccumulatedStepAudit
from scripts.train_agrimoe_mean_residual_v1 import Requests
from scripts.agrimoe_training_targets_v1 import training_batch
from scripts.agrimoe_direct_residual_order_v4 import training_order


def active_names(model, roles, arm, parent):
    names = roles["bridge"] + roles["lora"]
    if arm == "candidate":
        names = names + [p.shared.prior.EXTRA_NAME]
    p.shared.require(
        arm in ("control", "candidate") and names and len(names) == len(set(names)),
        "Active roles",
    )
    p.shared.require(
        set(names) <= set(parent) and all("lora_" in n for n in roles["lora"]),
        "Role topology",
    )
    parameters = dict(model.named_parameters())
    p.shared.require(set(names) <= set(parameters), "Parameters absent")
    model.requires_grad_(False)
    for name in names:
        parameters[name].requires_grad_(True)
    return names


def full_answer_loss(model, batch, semantic, expected_answers, receipts):
    from scripts.agrimoe_training_targets_v1 import assert_original_answers, assert_causal_targets
    assert_original_answers(batch.answers, expected_answers)
    from agrimoe.models.language.qwen_bridge import per_sample_causal_language_loss

    predictions = model.stage2_model(batch.stage2)["predictions"]
    visual, mask = model._prepare_visual_prefix(predictions)
    inputs, attention, labels = model._language_inputs(
        visual, mask, batch.questions, batch.answers
    )
    p.shared.require(model.max_answer_tokens == 256, "Answer token limit")
    actual = assert_causal_targets(labels, model.tokenizer, expected_answers, 256)
    receipts.extend({"sample_id": sid, "answer_token_ids": ids}
                    for sid, ids in zip(batch.stage2.sample_ids, actual))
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
        logits = model.language_model(
            inputs_embeds=inputs, attention_mask=attention, use_cache=False
        ).logits
    ce = per_sample_causal_language_loss(logits, labels).mean()
    from scripts.agrimoe_visual_semantic_targets_v1 import alignment_loss

    table, target, weight = semantic
    auxiliary = alignment_loss(visual, mask, table, target)
    total = ce + weight * auxiliary
    return (
        total,
        {
            "ce": float(ce.detach()),
            "auxiliary": float(auxiliary.detach()),
            "weight": weight,
            "total": float(total.detach()),
        },
    )


def train_arm(
    model,
    names,
    batches,
    observed,
    arm,
    updates=128,
    device="cuda:0",
    supervision=None,
    components=None,
    expected_answers=None,
    receipts=None,
    semantic_receipts=None,
    shuffle_seed=20261033,
    residual_learning_rate=1e-3,
):
    import torch

    p.shared.require(isinstance(expected_answers, list) and len(expected_answers) > 0
                     and isinstance(receipts, list) and isinstance(components, list)
                     and isinstance(semantic_receipts, list), "Original targets/receipts required")
    stream = training_order(shuffle_seed, len(expected_answers), max(1, (updates * 4 + len(expected_answers) - 1) // len(expected_answers)))
    parameters = dict(model.named_parameters())
    shared_names = [n for n in names if n != p.shared.prior.EXTRA_NAME]
    groups = [{"params": [parameters[n] for n in shared_names], "lr": 1e-5}]
    if p.shared.prior.EXTRA_NAME in names:
        groups.append({"params": [parameters[p.shared.prior.EXTRA_NAME]], "lr": residual_learning_rate})
    optimizer = torch.optim.AdamW(groups, lr=1e-5, weight_decay=0.01,
                                  betas=(0.9, 0.999), eps=1e-8)
    stepper = AccumulatedStepAudit(model, optimizer, names)
    reports = []
    for step in range(updates):

        def micro_losses():
            for micro in range(4):
                index = stream[step * 4 + micro]
                batch = batches(index)
                observed.begin("train", arm, "correct", step * 4 + micro)
                context = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if device.startswith("cuda")
                    else nullcontext()
                )
                with torch.enable_grad(), context:
                    loss, component = full_answer_loss(
                        model, batch, supervision[index], (expected_answers[index],), receipts
                    )
                semantic_receipts.append({"sample_id": batch.stage2.sample_ids[0],
                                          "target": supervision[index][1],
                                          "table_sha256": p.shared.legacy.fingerprint({"table": supervision[index][0].detach().cpu()}),
                                          "weight": supervision[index][2]})
                if components is not None:
                    components.append(component)
                observed.end()
                yield loss

        report = stepper.step(micro_losses)
        by_id = {id(parameters[n]): n for n in names}
        report["optimizer_groups"] = [
            {"names": [by_id[id(value)] for value in group["params"]],
             "lr": group["lr"], "weight_decay": group["weight_decay"],
             "betas": list(group["betas"]), "eps": group["eps"]}
            for group in optimizer.param_groups
        ]
        reports.append(report)
    states = {
        n: {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in optimizer.state.get(parameters[n], {}).items()
        }
        for n in names
    }
    return reports, states


def worker(config, path):
    out = p.validate(config, True)
    p.shared.worker_precheck(config, path, out)
    import torch

    from scripts import agrimoe_mean_residual_metrics_v1 as metrics
    from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract
    from scripts.run_agrimoe_track_b import seed_everything

    model, parent, collator, pack, crop, blind = p.shared.load_parent(config)
    roles = p.shared.read(
        p.shared.ROOT / config["bindings"]["optimizer_audit"]["path"]
    )["trainable_names"]
    metadata = pack["metadata"]["probe"]
    references = [
        {"sample_id": r["sample_id"], "source": r["source"], "reference": s.answer}
        for r, s in zip(metadata, pack["probe"])
    ]
    raw, reports, runtime = {}, {}, {}
    from scripts.agrimoe_visual_semantic_targets_v1 import build_spec, build_tables

    target_spec = build_spec(pack["metadata"]["train"], model.tokenizer)
    with torch.no_grad():
        targets = build_tables(
            target_spec,
            lambda ids: model.language_model.get_input_embeddings()(
                torch.tensor(ids, dtype=torch.long, device="cuda:0")
            )
            .detach()
            .float()
            .cpu(),
        )
    torch.save(
        {"spec": target_spec, "tables": targets}, out / "private_semantic_targets.pt"
    )
    components = {}
    target_receipts = {}
    semantic_receipts = {}
    common_fingerprint = p.shared.legacy.fingerprint(model.state_dict())

    def batch(sample):
        value = collator(crop.base.blind([sample])).to("cuda:0")
        blind.assert_label_blind(value)
        return value

    with Requests(model, out / "partial_request_trace.json") as observed:

        def generate(arm, condition):
            rows = []
            for i in range(len(metadata)):
                crop.mode_guard(model)
                sample = p.shared.condition_sample(pack, i, condition, crop)
                observed.begin("gen", arm, condition, i)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    answer = model.generate(
                        batch(sample), max_new_tokens=96, min_new_tokens=2
                    )
                observed.end()
                p.shared.require(
                    len(answer) == 1 and isinstance(answer[0], str), "Generation output"
                )
                rows.append(
                    {"sample_id": metadata[i]["sample_id"], "prediction": answer[0]}
                )
            raw[arm + "_" + condition] = rows

        seed_everything(config["training"]["seed"])
        generate("parent", "correct")
        for arm in ("control", "candidate"):
            model.requires_grad_(False)
            for parameter in model.parameters():
                parameter.grad = None
            model.load_state_dict(parent, strict=False)
            model.eval()
            p.shared.require(
                p.shared.legacy.fingerprint(model.state_dict()) == common_fingerprint,
                "Common init changed",
            )
            names = active_names(model, roles, arm, parent)
            crop.mode_guard(model)
            controls = runtime_contract(model)
            frozen_before = p.shared.legacy.fingerprint(
                {n: v for n, v in model.state_dict().items() if n not in names}
            )
            active_before = p.shared.legacy.fingerprint(
                {n: model.state_dict()[n] for n in names}
            )
            seed_everything(config["training"]["seed"])
            components[arm] = []
            target_receipts[arm] = []
            semantic_receipts[arm] = []
            reports[arm], states = train_arm(
                model,
                names,
                lambda i: training_batch([pack["train"][i]], collator).to("cuda:0"),
                observed,
                arm,
                supervision=[
                    (
                        targets[r["source"]].to("cuda:0"),
                        target_spec["classes"][r["source"]].index(r["entity"]),
                        p.TRAINING["semantic_weight_" + arm],
                    )
                    for r in pack["metadata"]["train"]
                ],
                components=components[arm],
                expected_answers=[sample.answer for sample in pack["train"]],
                receipts=target_receipts[arm],
                semantic_receipts=semantic_receipts[arm],
                shuffle_seed=config["training"]["seed"],
                residual_learning_rate=config["training"]["residual_learning_rate"],
            )
            frozen_after = p.shared.legacy.fingerprint(
                {n: v for n, v in model.state_dict().items() if n not in names}
            )
            p.shared.require(
                frozen_before == frozen_after and controls == runtime_contract(model),
                "Frozen state changed",
            )
            model.requires_grad_(False)
            for condition in ("correct", "zero_visual", "wrong_visual"):
                generate(arm, condition)
            # Runtime controls above include requires_grad; compare before freezing only.
            p.shared.require(
                p.shared.legacy.fingerprint(
                    {n: v for n, v in model.state_dict().items() if n not in names}
                )
                == frozen_before,
                "Eval changed frozen state",
            )
            runtime[arm] = {
                "active_names": names,
                "trainable_elements": sum(
                    dict(model.named_parameters())[n].numel() for n in names
                ),
                "frozen_before": frozen_before,
                "frozen_after": frozen_after,
                "active_before": active_before,
                "active_after": p.shared.legacy.fingerprint(
                    {n: model.state_dict()[n] for n in names}
                ),
                "initial_full": common_fingerprint,
                "controls": controls,
            }
            torch.save(
                {
                    "trainable_model": {
                        n: model.state_dict()[n].detach().cpu().clone() for n in parent
                    },
                    "optimizer_states": states,
                },
                out / (arm + ".pt"),
            )
        trace = observed.records
    p.shared.write(out / "private_raw_generations.json", raw)
    p.shared.write(out / "private_references.json", references)
    p.shared.write(out / "private_step_reports.json", reports)
    p.shared.write(out / "private_loss_components.json", components)
    p.shared.write(out / "private_training_target_receipts.json", target_receipts)
    p.shared.write(out / "private_train_order.json", training_order(config["training"]["seed"]))
    p.shared.write(out / "private_semantic_receipts.json", semantic_receipts)
    p.shared.write(out / "request_trace.json", trace)
    p.shared.write(
        out / "runtime.json",
        {
            "arms": runtime,
            "gpu_uuid": config["resource"]["gpu_uuid"],
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "optimizer_updates": 256,
            "backward_calls": 1024,
        },
    )
    p.shared.write(
        out / "measurement_seal.json",
        {
            "sealed_before_analysis": True,
            "artifacts": {name: p.shared.digest(out / name) for name in p.SEALED},
        },
    )
    p.shared.write(out / "metrics.json", metrics.summarize(raw, references))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("validate", "run", "worker", "audit"), default="validate"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256")
    parser.add_argument("--authorize-gpu-uuid")
    args = parser.parse_args(argv)
    config = p.shared.read(args.config)
    p.validate(config, args.mode != "validate")
    if args.mode != "validate":
        p.shared.require(
            args.config_sha256 == p.shared.digest(args.config), "Explicit SHA"
        )
    if args.mode == "run":
        p.shared.run(
            config,
            args.config.resolve(),
            args.authorize_gpu_uuid,
            "scripts.train_agrimoe_direct_visual_residual_v4",
            p.validate,
        )
    elif args.mode == "worker":
        worker(config, args.config.resolve())
    elif args.mode == "audit":
        from scripts.audit_agrimoe_direct_visual_residual_v4 import audit

        audit(config, args.config_sha256)
        print("CPU_AUDIT_PASS: pilot result separate; no SOTA/promotion")
    else:
        print("METADATA_VALID: no model/data opened")


if __name__ == "__main__":
    main()
