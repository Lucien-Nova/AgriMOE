"""Fixed one-pass supervised-target contract validation, not an official benchmark."""

from scripts import agrimoe_bounded_checkpoint_v8 as shared

TRIALS = {f"agrimoe_target_contract_20261024_v6_{i}" for i in range(1, 9)}
TRAINING = {
    "updates_per_arm": 16,
    "max_answer_tokens": 256,
    "micro_batch": 1,
    "accumulation": 4,
    "train_rows": 64,
    "probe_rows": 16,
    "epochs": 1,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "clip": 1.0,
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "seed": 20261021,
    "objective": "sample_balanced_full_answer_ce",
    "checkpoint": "fixed_final_16",
    "control_roles": ["bridge"],
    "candidate_roles": ["bridge", "lora"],
    "model_mode": "eval_with_grad_bf16",
    "stream": "original_pack_train_order",
}
BUDGET = {
    "optimizer_updates": 32,
    "backward_calls": 128,
    "training_lm_forwards": 128,
    "stage2_forwards": 240,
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
)


def validate(config, ready=False):
    out = shared.validate_common(
        config, config["experiment_id"], "agrimoe.target_contract_train64.v2", ready
    )
    shared.require(config["experiment_id"] in TRIALS, "Registered v6 target-contract trial")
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
        and config["training"] == TRAINING
        and config["generation"] == GENERATION,
        "Fixed protocol",
    )
    return out
