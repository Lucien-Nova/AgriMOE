"""Fixed eight-pass visual-semantic alignment experiment, not an official benchmark."""

from scripts import agrimoe_bounded_checkpoint_v6 as shared

TRIALS = {f"agrimoe_direct_residual_{family}_20261022_seed{seed}_v4": (seed, lr)
          for family, lr, seeds in (("replicate", 1e-3, (20261033, 20261034, 20261035)),
                                    ("low_lr", 3e-4, (20261033, 20261034, 20261035, 20261036)))
          for seed in seeds}
TRAINING = {
    "updates_per_arm": 128,
    "max_answer_tokens": 256,
    "micro_batch": 1,
    "accumulation": 4,
    "train_rows": 64,
    "probe_rows": 16,
    "epochs": 8,
    "learning_rate": 1e-5,
    "residual_learning_rate": 1e-3,
    "weight_decay": 0.01,
    "clip": 1.0,
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "seed": 20261030,
    "objective": "full_answer_ce_semantic_alignment_direct_residual",
    "semantic_weight_control": 0.1,
    "semantic_weight_candidate": 0.1,
    "semantic_temperature": 0.1,
    "semantic_targets": "source_eight_train_entity_mean_frozen_input_embeddings",
    "checkpoint": "fixed_final_128",
    "control_roles": ["bridge", "lora"],
    "candidate_roles": ["bridge", "lora", "cached_visual_residual"],
    "model_mode": "eval_with_grad_bf16",
    "stream": "python_random_seeded_shuffle_fresh64_each_epoch",
}
BUDGET = {
    "optimizer_updates": 256,
    "backward_calls": 1024,
    "training_lm_forwards": 1024,
    "stage2_forwards": 1136,
    "generation_requests": 112,
    "generation_lm_forwards_max": 10752,
}
GENERATION = {
    "max_new_tokens": 96,
    "min_new_tokens": 2,
    "do_sample": False,
    "batch_size": 1,
}
SEALED = (
    "registration.json",
    "provenance.json",
    "private_raw_generations.json",
    "private_references.json",
    "private_step_reports.json",
    "request_trace.json",
    "control.pt",
    "candidate.pt",
    "runtime.json",
    "private_semantic_targets.pt",
    "private_loss_components.json",
    "private_training_target_receipts.json",
    "private_train_order.json",
    "private_semantic_receipts.json",
)


def validate(config, ready=False):
    shared.require(config["experiment_id"] in TRIALS, "Unregistered semantic trial")
    out = shared.validate_common(
        config, config["experiment_id"], "agrimoe.direct_visual_residual_train64.v4", ready
    )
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
            "training",
            "generation",
            "bindings",
            "source_tree_sha256",
        },
        "Config fields",
    )
    shared.require(
        config["budget"] == BUDGET
        and config["training"] == {**TRAINING, "seed": TRIALS[config["experiment_id"]][0],
                                  "residual_learning_rate": TRIALS[config["experiment_id"]][1]}
        and config["generation"] == GENERATION,
        "Fixed protocol",
    )
    return out
