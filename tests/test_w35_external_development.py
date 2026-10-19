import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from scripts.audit_w35_external_native_load import (
    audit_geochat_load,
    interpolate_positions,
    require_equal,
    restore_legacy_rotary_buffers,
)
from scripts.prepare_w35_external_development_lock import source_tree
from scripts.queue_w35_external_gpu1 import (
    W35_CHECKPOINT_SHA,
    W35_CONFIG_SHA,
    process_start_ticks,
    require_w35_completion,
)
from scripts.run_w35_external_development import (
    MODELS,
    REFERENCE_SHA,
    REQUEST_SHA,
    digest,
    join_references,
    model_input,
    request_identity,
    resume_rows,
    validate_policy,
    validate_requests,
    verify_tree,
)


def request():
    return {
        "sample_id": "sample", "question_id": "q", "dataset": "CDDM",
        "partition": "development", "task_category": "health_assessment", "answer_mode": "short",
        "prompt": {"system": "system", "user": "Is this healthy?", "max_new_tokens": 32},
        "options": [], "valid_letters": [], "image_paths": ["opaque.png"], "image_sha256": ["h"],
    }


def policy():
    return {
        "status": "W35_EXTERNAL_RGB_DEVELOPMENT_REGISTERED", "sample_count": 4683,
        "parameter_updates": 0, "test_allowed": False, "holdout_allowed": False,
        "w36_allowed": False, "reference_passed_to_model": False, "batch_size": 1,
        "seed": 20260830, "gpu_uuid": "GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25",
        "comparison_track": "official_base_vs_domain_trained_not_equal_budget_track_b",
        "models": dict.fromkeys(MODELS, {}), "requests": {"sha256": REQUEST_SHA},
        "references": {"sha256": REFERENCE_SHA},
    }


@pytest.mark.parametrize("key,value", [
    ("test_allowed", True), ("holdout_allowed", True), ("parameter_updates", 1),
    ("w36_allowed", True), ("reference_passed_to_model", True), ("sample_count", 100),
    ("gpu_uuid", "GPU-other"), ("comparison_track", "equal_budget_track_b"),
])
def test_policy_rejects_boundary_and_claim_drift(key, value):
    config = policy()
    validate_policy(config)
    with pytest.raises(PermissionError):
        validate_policy({**config, key: value})


def test_model_view_has_no_reference_and_keeps_exact_prompt():
    sample, prompt = model_input(request())
    assert not {"answer", "reference", "crop", "disease"}.intersection(asdict(sample))
    assert sample.question == prompt.user == request()["prompt"]["user"]
    assert prompt.max_new_tokens == 32
    for field in ("reference", "answer", "crop", "image_reference"):
        with pytest.raises(ValueError):
            model_input({**request(), field: "forbidden"})


def test_complete_cohort_and_identity_are_required():
    with pytest.raises(ValueError, match="Incomplete"):
        validate_requests([request()])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_requests([request(), request()], full_cohort=False)
    with pytest.raises(PermissionError):
        validate_requests([{**request(), "partition": "test"}], full_cohort=False)


def test_runtime_tree_detects_edits_and_added_modules(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("value = 1\n")
    tree = source_tree(tmp_path)
    verify_tree(tree)
    source.write_text("value = 2\n")
    with pytest.raises(ValueError, match="drift"):
        verify_tree(tree)
    source.write_text("value = 1\n")
    (tmp_path / "new.py").write_text("pass\n")
    with pytest.raises(ValueError, match="topology"):
        verify_tree(tree)


def test_resume_pins_entire_request_and_model_identity(tmp_path):
    path = tmp_path / "predictions.jsonl"
    row = {"sample_id": "sample", "model_id": MODELS[0], "prediction": "no",
           "request_sha256": request_identity(request())}
    path.write_text(json.dumps(row) + "\n")
    assert resume_rows(path, [request()], MODELS[0]) == [row]
    for changed in ({**request(), "image_sha256": ["drift"]},
                    {**request(), "prompt": {**request()["prompt"], "max_new_tokens": 96}}):
        with pytest.raises(ValueError):
            resume_rows(path, [changed], MODELS[0])
    with pytest.raises(ValueError):
        resume_rows(path, [request()], MODELS[1])


def test_reference_join_cannot_change_inference_or_reduce_cohort():
    inputs = request()
    gold = {key: inputs[key] for key in (
        "sample_id", "dataset", "task_category", "answer_mode", "options", "valid_letters"
    )}
    prediction = {"sample_id": "sample", "prediction": "no"}
    rows = join_references([prediction], [inputs], [{**gold, "reference": "yes"}])
    assert rows[0]["prediction"] == "no" and rows[0]["reference"] == "yes"
    assert "reference" not in inputs and "reference" not in prediction
    with pytest.raises(ValueError):
        join_references([prediction], [inputs], [])
    with pytest.raises(ValueError):
        join_references([prediction], [inputs], [{**gold, "reference": "yes", "options": ["a"]}])


def test_native_loader_audit_checks_effective_weights_not_just_shapes(tmp_path):
    weight = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    actual = {"model.projector.weight": torch.ones(2, 2)}
    tower = {"vision_model.embeddings.position_embedding.weight": interpolate_positions(weight, 36)}
    source_state = {**actual, "model.layers.0.self_attn.rotary_emb.inv_freq": torch.ones(2)}
    torch.save(source_state, tmp_path / "shard.bin")
    (tmp_path / "pytorch_model.bin.index.json").write_text(json.dumps({
        "weight_map": {key: "shard.bin" for key in source_state}
    }))
    torch.save({"vision_model.embeddings.position_embedding.weight": weight},
               tmp_path / "pytorch_model.bin")
    rotary = torch.nn.Module()
    rotary.register_buffer("inv_freq", torch.zeros(2), persistent=False)
    model = SimpleNamespace(
        state_dict=lambda: actual,
        named_buffers=lambda: [("model.rotary_emb.inv_freq", rotary.inv_freq)],
        config=SimpleNamespace(num_hidden_layers=1, rope_scaling=None),
        get_submodule=lambda name: rotary,
        get_vision_tower=lambda: SimpleNamespace(
            vision_tower=SimpleNamespace(state_dict=lambda: tower)
        ),
    )
    spec = {"path": str(tmp_path), "vision_tower_path": str(tmp_path)}
    with pytest.raises(ValueError, match="tensor mismatch"):
        audit_geochat_load(SimpleNamespace(model=model), spec)
    fix = restore_legacy_rotary_buffers(SimpleNamespace(model=model), spec)
    assert fix["layer_buffer_count"] == 1 and fix["max_abs_before_restore"] == 1.0
    assert torch.equal(rotary.inv_freq, rotary.original_inv_freq)
    audit = audit_geochat_load(SimpleNamespace(model=model), spec)
    assert audit["status"] == "PASS" and audit["verified_legacy_rotary_buffer_count"] == 1
    actual["model.projector.weight"] = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="tensor mismatch"):
        audit_geochat_load(SimpleNamespace(model=model), spec)
    with pytest.raises(ValueError):
        require_equal(torch.zeros(2), torch.ones(2), "fixture")


def test_queue_requires_verified_full_w35_completion(tmp_path):
    result = {
        "identity": {"config_sha256": W35_CONFIG_SHA,
                     "checkpoint": {"sha256": W35_CHECKPOINT_SHA}},
        "composite_predictions": [{"sample_id": str(i)} for i in range(4867)],
        "sample_count": 4867, "candidate_sample_count": 1018,
        "policy_audit": {"parameter_updates": 0, "test_forwards": 0,
                         "reference_passed_to_model": False, "input_concepts": "unavailable",
                         "w36_used": False, "parameters_unchanged": True},
    }
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    completion = {"status": "W35_FROZEN_LABEL_BLIND_DEVELOPMENT_COMPLETED",
                  "sample_count": 4867, "parameter_updates": 0, "test_forwards": 0,
                  "result_sha256": digest(path)}
    (tmp_path / "completion.json").write_text(json.dumps(completion))
    replay = {"status": "PASS", "sample_count": 26, "rows": [{"match": True}] * 26}
    (tmp_path / "replay.json").write_text(json.dumps(replay))
    require_w35_completion(tmp_path)
    path.write_text(json.dumps({**result, "sample_count": 100}))
    with pytest.raises(ValueError):
        require_w35_completion(tmp_path)
    assert process_start_ticks(999999999) is None
