from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from scripts import diagnose_agrimoe_joint_group_rollback_v1 as diagnostic


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.zeros(2))
        self.beta = torch.nn.Parameter(torch.zeros(2))
        self.gamma = torch.nn.Parameter(torch.zeros(2))
        self.frozen = torch.nn.Parameter(torch.tensor([9.]), requires_grad=False)
        self.register_buffer("buffer", torch.tensor([7.]))


def states():
    # Deliberately no role substrings in these actual registered names.
    groups = {"bridge": ["alpha"], "lora": ["beta"], "moe": ["gamma"]}
    fixed = {n: torch.full((2,), float(i)) for i, n in enumerate(("alpha", "beta", "gamma"))}
    joint = {n: v + 10 for n, v in fixed.items()}
    return groups, fixed, joint


@pytest.mark.parametrize("change", [
    {"bridge": ["alpha", "alpha"], "lora": ["beta"], "moe": ["gamma"]},
    {"bridge": ["alpha"], "lora": ["alpha"], "moe": ["gamma"]},
    {"bridge": ["unknown"], "lora": ["beta"], "moe": ["gamma"]},
    {"bridge": [], "lora": ["beta"], "moe": ["gamma"]},
    {"bridge": ["alpha"], "lora": ["beta"], "other": ["gamma"]},
])
def test_groups_reject_overlap_empty_unknown_and_unregistered_roles(change):
    with pytest.raises(ValueError):
        diagnostic.validate_groups(change, {"alpha", "beta", "gamma"})


@pytest.mark.parametrize("arm", diagnostic.ARMS)
def test_rollback_exact_and_all_non_target_joint_state_unchanged(arm):
    groups, fixed, joint = states()
    model = Tiny()
    audit = diagnostic.rollback(model, fixed, joint, groups, arm)
    targets = [] if arm == "joint_replay" else groups[arm.removeprefix("rollback_")]
    assert audit["replaced_keys"] == targets
    for name in joint:
        assert torch.equal(model.state_dict()[name], fixed[name] if name in targets else joint[name])
    assert torch.equal(model.frozen, torch.tensor([9.]))
    assert torch.equal(model.buffer, torch.tensor([7.]))
    assert audit["non_target_before"] == audit["non_target_after"]
    assert audit["replacement_fingerprint"] == diagnostic.connector.tensor_fingerprint(fixed, targets)
    assert audit["optimizer_updates"] == 0
    for value in fixed.values():
        assert (value < 10).all()  # Neither source checkpoint was mutated.
    for value in joint.values():
        assert (value >= 10).all()


def test_fresh_models_do_not_share_rollback_state():
    groups, fixed, joint = states()
    first, second = Tiny(), Tiny()
    diagnostic.rollback(first, fixed, joint, groups, "rollback_bridge")
    diagnostic.rollback(second, fixed, joint, groups, "rollback_moe")
    assert torch.equal(second.alpha, joint["alpha"])
    assert torch.equal(first.gamma, joint["gamma"])


@pytest.mark.parametrize("bad", ["unknown", "shape", "dtype", "extra_joint", "missing_fixed"])
def test_rollback_rejects_bad_arm_and_checkpoint_schema(bad):
    groups, fixed, joint = states()
    arm = "rollback_bridge"
    if bad == "unknown":
        arm = "train"
    elif bad == "shape":
        joint["alpha"] = torch.zeros(3)
    elif bad == "dtype":
        joint["alpha"] = joint["alpha"].double()
    elif bad == "extra_joint":
        joint["unexpected"] = torch.zeros(2)
    else:
        fixed.pop("alpha")
    with pytest.raises(ValueError):
        diagnostic.rollback(Tiny(), fixed, joint, groups, arm)


def test_inference_has_no_training_or_gradients():
    model = Tiny().train()
    diagnostic.freeze_inference(model)
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters())
    assert diagnostic.BUDGET["optimizer_updates"] == diagnostic.BUDGET["train_exposures"] == 0
    assert diagnostic.BUDGET["total_generations"] == 4 * 256
    assert diagnostic.SCOPE["exploratory"] is True
    assert diagnostic.SCOPE["promote"] is False


@pytest.mark.parametrize("change", ["updates", "exposures", "budget", "promote", "exploratory"])
def test_training_and_promotion_contracts_fail_before_io(change):
    config = {"schema": diagnostic.SCHEMA, "budget": dict(diagnostic.BUDGET), "scope": dict(diagnostic.SCOPE)}
    if change == "updates":
        config["budget"]["optimizer_updates"] = 1
    elif change == "exposures":
        config["budget"]["train_exposures"] = 1
    elif change == "budget":
        config["budget"]["total_generations"] = 1025
    else:
        config["scope"][change] = change == "promote"
    with pytest.raises(ValueError, match="zero-training"):
        diagnostic.validate(config)


def cohort():
    return [SimpleNamespace(stage2=SimpleNamespace(sample_id=f"d::{i}", semantics=SimpleNamespace(task_id=i % 12)),
                            answer=f"reference-{i}") for i in range(256)]


def write_prediction(path, samples):
    diagnostic.source._write_json(path, {"status": "SEALED", "ordered_id_hash": diagnostic.contracts.identity(samples),
        "rows": [{"sample_id": diagnostic.source._sample_id(s), "task": diagnostic.source._task_key(s),
                  "prediction": str(i)} for i, s in enumerate(samples)]})


@pytest.fixture
def sealed(tmp_path):
    samples = cohort()
    diagnostic.source._write_json(tmp_path / "registration.json", {"config": "frozen"})
    diagnostic.source._write_json(tmp_path / "prepare.json", {"identity": diagnostic.contracts.identity(samples)})
    for arm in diagnostic.ARMS:
        (tmp_path / arm).mkdir()
        write_prediction(tmp_path / arm / "predictions.json", samples)
        diagnostic.source._write_json(tmp_path / arm / "rollback_audit.json", {"arm": arm})
    joint, parent = tmp_path / "existing_joint.json", tmp_path / "existing_parent.json"
    write_prediction(joint, samples)
    write_prediction(parent, samples)
    diagnostic.seal_predictions(tmp_path, samples, {"joint_predictions": joint}, {"baseline_predictions": parent})
    return tmp_path, samples


@pytest.mark.parametrize("tamper", ["missing_seal", "unsealed", "prediction", "audit", "registration", "prepare", "incomplete"])
def test_common_seal_gates_every_scoring_call(sealed, monkeypatch, tamper):
    out, samples = sealed
    calls = []
    monkeypatch.setattr(diagnostic.source, "_score_seal", lambda *args: calls.append(args))
    seal_path = out / "prediction_seal.json"
    if tamper == "missing_seal":
        seal_path.unlink()
    elif tamper in ("unsealed", "incomplete"):
        value = diagnostic.json.loads(seal_path.read_text())
        if tamper == "unsealed":
            value["sealed_before_scoring"] = False
        else:
            value["artifacts"].pop("rollback_moe/rollback_audit.json")
        diagnostic.source._write_json(seal_path, value)
    else:
        name = {"prediction": "rollback_lora/predictions.json", "audit": "rollback_bridge/rollback_audit.json",
                "registration": "registration.json", "prepare": "prepare.json"}[tamper]
        with (out / name).open("a") as f:
            f.write(" ")
    with pytest.raises((ValueError, FileNotFoundError)):
        diagnostic.score_sealed(out, samples)
    assert calls == []


def test_replay_mismatch_blocks_all_scoring_even_if_resealed(sealed, monkeypatch):
    out, samples = sealed
    path = out / "joint_replay/predictions.json"
    value = diagnostic.json.loads(path.read_text())
    value["rows"][17]["prediction"] = "different"
    diagnostic.source._write_json(path, value)
    seal_path = out / "prediction_seal.json"
    seal = diagnostic.json.loads(seal_path.read_text())
    seal["artifacts"]["joint_replay/predictions.json"] = diagnostic.source.sha256_file(path)
    diagnostic.source._write_json(seal_path, seal)
    calls = []
    monkeypatch.setattr(diagnostic.source, "_score_seal", lambda *args: calls.append(args))
    with pytest.raises(ValueError, match="replay"):
        diagnostic.score_sealed(out, samples)
    assert calls == []


def test_sealed_score_uses_original_answers_and_compares_every_arm(sealed, monkeypatch):
    out, samples = sealed
    calls, comparisons = [], []

    def score(path, actual):
        assert actual is samples
        assert actual[0].answer == "reference-0"
        calls.append(path)
        return [{"path": str(path)}]

    def compare(before, after):
        comparisons.append((before, after))
        return {"exploratory": True}

    monkeypatch.setattr(diagnostic.source, "_score_seal", score)
    monkeypatch.setattr(diagnostic.contracts, "compare", compare)
    result = diagnostic.score_sealed(out, samples)
    assert set(result) == set(diagnostic.ARMS)
    assert len(calls) == 6
    assert len(comparisons) == 8
    assert all(set(v) == {"vs_joint", "vs_parent"} for v in result.values())


def test_selection_uses_source_not_alignment_train_selection(monkeypatch):
    samples = cohort()
    monkeypatch.setattr(diagnostic.source, "_load_selection", lambda old: ([], samples))
    monkeypatch.setattr(diagnostic.connector, "data", lambda old: pytest.fail("Train selection forbidden"))
    monkeypatch.setattr(diagnostic, "prediction_rows", lambda path, actual: [])
    assert diagnostic.selection({}, {"cohort_id_sha256": diagnostic.contracts.identity(samples)},
                                {"joint_predictions": "joint"}, {"baseline_predictions": "parent"}) is samples


@dataclass
class Sample:
    stage2: object
    answer: str


def test_run_passes_reference_blind_inference_and_rebuilds_every_arm(tmp_path, monkeypatch):
    samples = [Sample(s.stage2, s.answer) for s in cohort()]
    config = {"output_dir": str(tmp_path), "resource": {"gpu_uuid": "UUID"}}
    diagnostic.source._write_json(tmp_path / "registration.json", config)
    record = {"groups": {}, "protected_assets": []}
    diagnostic.source._write_json(tmp_path / "prepare.json", record)
    monkeypatch.setattr(diagnostic, "validate", lambda c: ({}, {}, {}, {}, {}))
    monkeypatch.setattr(diagnostic, "selection", lambda *args: samples)
    monkeypatch.setattr(diagnostic, "prepared_record", lambda *args: record)
    monkeypatch.setattr(diagnostic.source, "check_gpu_resource", lambda resource: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "UUID")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid="UUID"))
    from scripts import diagnose_agrimoe_supervision
    monkeypatch.setattr(diagnose_agrimoe_supervision, "normalized_uuid", lambda uuid: uuid)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(diagnostic.source, "protected_assets", lambda old: [])
    built, generated, scored = [], [], []

    def build(arm, *args):
        model = Tiny()
        diagnostic.freeze_inference(model)
        built.append(model)
        return model, None, "cpu", {"fixed_parent_fingerprint": "fixed", "joint_fingerprint": "joint"}

    def generate(model, inference, collator, device, path):
        assert all(s.answer == "__INFERENCE_ONLY__" for s in inference)
        assert all(s.answer.startswith("reference-") for s in samples)
        assert not model.training and all(not p.requires_grad for p in model.parameters())
        generated.append(path)

    monkeypatch.setattr(diagnostic, "build_arm", build)
    monkeypatch.setattr(diagnostic.source, "_generate_seal", generate)
    monkeypatch.setattr(diagnostic, "seal_predictions", lambda *args: scored.append("seal"))
    monkeypatch.setattr(diagnostic, "score_sealed", lambda *args: scored.append("score") or {})
    monkeypatch.setattr(torch.optim, "AdamW", lambda *args, **kwargs: pytest.fail("optimizer forbidden"))
    diagnostic.run(config)
    assert len(built) == len({id(m) for m in built}) == 4
    assert len(generated) == 4
    assert scored == ["seal", "score"]
    result = diagnostic.json.loads((tmp_path / "result.json").read_text())
    assert result["total_optimizer_updates"] == 0 and result["promote"] is False
