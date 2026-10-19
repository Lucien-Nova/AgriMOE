"""CPU-only contract tests; no data pack, GPU or reference answers required."""
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from scripts import tune_agrimoe_visual_margin_v1 as pilot


@dataclass(frozen=True)
class Stage:
    sample_id: str
    visual_tokens: torch.Tensor
    modality_ids: torch.Tensor
    semantics: object
    pair_id: str
    token_type_ids: torch.Tensor
    token_wavelengths: torch.Tensor


@dataclass(frozen=True)
class Sample:
    stage2: Stage
    answer: str
    question: str = "Which plant?"


def sample(index, answer, task=1, dataset="plants"):
    return Sample(Stage(f"{dataset}::{index}", torch.tensor([[float(index)]]),
                        torch.tensor([index]), SimpleNamespace(task_id=task), f"pair{index}",
                        torch.tensor([index]), torch.tensor([float(index)])), answer)


def prediction(losses, moe=0.3):
    return {"per_sample_language_loss": losses, "moe_loss": torch.tensor(moe, requires_grad=True),
            "stage2_loss": torch.tensor(7., requires_grad=True)}


def test_formula_fixed_micro_denominator_and_gradients():
    positive = torch.tensor([1., 2.], requires_grad=True)
    negative = torch.tensor([1., 0.], requires_grad=True)
    correct, wrong = prediction(positive), prediction(negative, 900.)
    total, language, vector, mean = pilot.margin_objective(correct, wrong, [1, 0], [True, False], "visual_margin")
    assert vector.tolist() == pytest.approx([.1, 0.])
    assert mean.item() == pytest.approx(.05)
    assert language.item() == pytest.approx(1.5)
    assert total.item() == pytest.approx(1.805)
    total.backward()
    assert positive.grad.tolist() == pytest.approx([.55, .5])
    assert negative.grad.tolist() == pytest.approx([-.05, 0.])
    assert correct["moe_loss"].grad.item() == 1.
    assert wrong["moe_loss"].grad is None


def test_joint_no_negative_branch_or_task_weights():
    positive = torch.tensor([1., 3.], requires_grad=True)
    negative = torch.tensor([0., 0.], requires_grad=True)
    correct, wrong = prediction(positive), prediction(negative)
    total, _, _, _ = pilot.margin_objective(correct, wrong, [1, 1], [True, True], "joint")
    assert total.item() == pytest.approx(2.3)
    total.backward()
    assert positive.grad.tolist() == [.5, .5]
    assert negative.grad is None
    assert wrong["moe_loss"].grad is None


def test_inactive_hinge_has_no_negative_gradient():
    positive = torch.tensor([1.], requires_grad=True)
    negative = torch.tensor([2.], requires_grad=True)
    total, _, vector, _ = pilot.margin_objective(prediction(positive), prediction(negative), [1], [True], "visual_margin")
    total.backward()
    assert vector.item() == 0.
    assert negative.grad.item() == 0.


def test_entity_filter():
    assert pilot.entity_signature("Tomato") == pilot.entity_signature("No, this is a tomato leaf.") == {"tomato"}
    assert not pilot.entity_signature("Yes/No")
    assert not pilot.entity_signature("plant " * 12 + "tomato")
    assert pilot.entity_signature("THE IMAGE SHOWS AN APPLE") == {"apple"}


def test_deterministic_donors_reuse_identity_and_payload():
    train = [sample(1, "Tomato"), sample(2, "This is a tomato leaf"), sample(3, "Apple"),
             sample(4, "Yes"), sample(5, "Pear", task=0)]
    plan = pilot.donor_plan(train)
    assert plan == pilot.donor_plan(train)
    assert plan["eligible_count"] == 3
    assert plan["donor_reuse_count"] == 1
    assert plan["rows"][0]["donor_id"] == train[2].stage2.sample_id
    swapped = pilot.wrong_samples(train, plan)
    for i, row in enumerate(plan["rows"]):
        assert swapped[i].answer == train[i].answer
        assert swapped[i].question == train[i].question
        assert swapped[i].stage2.sample_id == train[i].stage2.sample_id
        assert swapped[i].stage2.semantics is train[i].stage2.semantics
        if row["eligible"]:
            assert row["different_answer"] and row["different_visual"]
            assert set(row["signature"]).isdisjoint(row["donor_signature"])
            donor = train[row["donor_index"]].stage2
            for name in ("visual_tokens", "modality_ids", "token_type_ids", "token_wavelengths"):
                assert torch.equal(getattr(swapped[i].stage2, name), getattr(donor, name))
        else:
            assert swapped[i] is train[i]
    assert plan["train_id_sha256"] == pilot.contracts.identity(swapped)
    assert pilot.visual_sha(train[0]) != pilot.visual_sha(swapped[0])


@pytest.mark.parametrize("reason", ["signature", "pair", "visual", "dataset", "task", "long"])
def test_invalid_donor_stops_no_fallback(reason):
    first, second = sample(1, "Tomato"), sample(2, "Apple")
    if reason == "signature":
        second = replace(second, answer="This is a tomato leaf")
    elif reason == "pair":
        second = replace(second, stage2=replace(second.stage2, pair_id=first.stage2.pair_id))
    elif reason == "visual":
        second = replace(second, stage2=replace(second.stage2, visual_tokens=first.stage2.visual_tokens))
    elif reason == "dataset":
        second = sample(2, "Apple", dataset="other")
    elif reason == "task":
        second = sample(2, "Apple", task=0)
    elif reason == "long":
        second = replace(second, answer="apple " * 13)
    with pytest.raises(ValueError, match="no eligible donor"):
        pilot.donor_plan([first, second])


def test_forward_budget_rng_and_graph_only_difference():
    class Model(torch.nn.Module):
        def forward(self, value):
            return value * torch.rand_like(value)
    states = []
    for arm in pilot.ARMS:
        torch.manual_seed(123)
        model = Model()
        correct, wrong = pilot.paired_forward(model, torch.ones(2, requires_grad=True),
                                             torch.ones(2, requires_grad=True), arm)
        states.append((correct.detach(), wrong.detach(), torch.get_rng_state()))
        assert correct.requires_grad
        assert wrong.requires_grad == (arm == "visual_margin")
    assert all(torch.equal(a, b) for a, b in zip(*states))


def test_contracts_and_seal():
    assert pilot.ARMS == ("joint", "visual_margin")
    assert pilot.TRAINING["router_noise"] == 0.
    assert pilot.TRAINING["seed"] == 20261013
    assert len(pilot.SEALED_FILES) == 6
    assert len(pilot.COMMON_SEALED_FILES) == 3
    assert pilot.BUDGET["total_training_sample_forwards"] == 2048
    assert all(lr == 1e-4 for group in pilot.GROUP_LEARNING_RATES.values() for lr in group.values())


def test_supervision_source_and_summary_binding(tmp_path):
    import json

    def spec(name, payload):
        path = tmp_path / name
        path.write_text(json.dumps(payload))
        return {"path": str(path), "sha256": pilot.source.sha256_file(path)}

    config = {key: spec(key + ".json", {}) for key in
              ("source_registration", "source_result", "source_audit")}
    config["train_summary"] = spec("summary.json", {"schema": "agrimoe.plant_supervision.v1.train_summary"})
    report = {"schema": "agrimoe.plant_supervision.v1.report", "status": "AUDIT_PASS",
              "scope": {"formal_test_used": False, "native_references_read": False},
              **{key: config[key] for key in ("source_registration", "source_result", "source_audit")},
              "outputs": {"train_summary.json": config["train_summary"]}}
    config["supervision_report"] = spec("report.json", report)
    pilot.validate_supervision(config)
    report["source_result"] = spec("other-result.json", {"other": True})
    config["supervision_report"] = spec("report.json", report)
    with pytest.raises(ValueError, match="source_result differs"):
        pilot.validate_supervision(config)


def test_invalid_margin_mask_rejected():
    with pytest.raises(ValueError, match="invalid microbatch"):
        pilot.margin_objective(prediction(torch.ones(1)), prediction(torch.ones(1)), [0], [True], "visual_margin")
