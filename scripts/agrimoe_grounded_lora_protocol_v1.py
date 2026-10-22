"""Fixed eight-pass decoder-LoRA trainability experiment, not an official benchmark."""

from scripts import agrimoe_bounded_checkpoint_v4 as shared

TRIALS = {
    f"agrimoe_grounded_lora_20261022_seed{seed}_v1": seed
    for seed in (20261024, 20261025, 20261026)
}
TRAINING = {
    "updates_per_arm": 128,
    "max_answer_tokens": 256,
    "micro_batch": 1,
    "accumulation": 4,
    "train_rows": 64,
    "probe_rows": 16,
    "epochs": 8,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "clip": 1.0,
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "seed": 20261024,
    "objective": "ce_plus_wrong_visual_softplus_margin",
    "contrast_weight": 0.5,
    "contrast_margin": 0.2,
    "checkpoint": "fixed_final_128",
    "control_roles": ["bridge", "lora"],
    "candidate_roles": ["bridge", "lora"],
    "model_mode": "eval_with_grad_bf16",
    "stream": "python_random_seeded_shuffle_fresh64_each_epoch",
}
BUDGET = {
    "optimizer_updates": 256,
    "backward_calls": 1024,
    "training_lm_forwards": 1536,
    "stage2_forwards": 1648,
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
    "private_training_target_receipts.json",
    "private_train_order.json",
    "private_contrast_reports.json",
    "private_visual_receipts.json",
)


def validate(config, ready=False):
    shared.require(config["experiment_id"] in TRIALS, "Unregistered grounded trial")
    out = shared.validate_common(
        config, config["experiment_id"], "agrimoe.grounded_lora.v1", ready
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
        and config["training"] == {**TRAINING, "seed": TRIALS[config["experiment_id"]]}
        and config["generation"] == GENERATION,
        "Fixed protocol",
    )
    return out
