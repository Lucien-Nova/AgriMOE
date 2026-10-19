from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from scripts import tune_agrimoe_plant_answer_margin_v1 as runner


def outputs():
    p = torch.tensor([.2, .8], requires_grad=True)
    n = torch.tensor([.1, 1.2], requires_grad=True)
    return {"per_sample_language_loss": p, "moe_loss": torch.tensor(.05)}, {"per_sample_language_loss": n}


def test_control_has_no_negative_gradient():
    p, n = outputs()
    loss, penalty = runner.margin_objective(p, n, "plant_ce")
    assert float(loss) == pytest.approx(.55)
    assert float(penalty) == pytest.approx(.1)
    loss.backward()
    assert n["per_sample_language_loss"].grad is None


def test_margin_gradient_uses_same_image_answer_separation():
    p, n = outputs()
    loss, _ = runner.margin_objective(p, n, "answer_margin")
    assert float(loss) == pytest.approx(.56)
    loss.backward()
    assert p["per_sample_language_loss"].grad.tolist() == pytest.approx([.55, .5])
    assert n["per_sample_language_loss"].grad.tolist() == pytest.approx([-.05, 0.])


def test_unknown_arm_fails():
    with pytest.raises(Exception): runner.margin_objective(*outputs(), "best")


@dataclass(frozen=True)
class Capacity:
    capacity_factor: float


def test_train_capacity_changes_layer_and_router():
    layer = SimpleNamespace(config=Capacity(2.), router=SimpleNamespace(config=Capacity(2.)))
    runner.set_capacity(SimpleNamespace(moe_controller=SimpleNamespace(layers=[layer])), 1.25)
    assert layer.config.capacity_factor == layer.router.config.capacity_factor == 1.25


def test_context_keeps_full_mixed_batch():
    samples = [SimpleNamespace(stage2=SimpleNamespace(semantics=SimpleNamespace(task_id=1 if i < 43 else 0)))
               for i in range(256)]
    assert runner.plant_context(samples) == list(range(0, 44, 2))


def test_context_fails_closed_on_unregistered_counts():
    samples = [SimpleNamespace(stage2=SimpleNamespace(semantics=SimpleNamespace(task_id=1))) for _ in range(44)]
    with pytest.raises(Exception): runner.plant_context(samples)


def test_raw_contains_only_predictions_and_order():
    rows = [{"sample_id": "a", "task": "cddm::task1", "prediction": "Tomato"}]
    raw = runner.raw_payload(rows)
    assert raw["ordered_id_hash"] == runner.packer.identity(["a"])
    assert "reference" not in raw["rows"][0]


def test_reference_replaced_before_inference_sanitization(monkeypatch):
    @dataclass
    class Item:
        answer: str

    observed = []

    def sanitize(sample, *, format_question):
        observed.append((sample.answer, format_question))
        return sample

    monkeypatch.setattr(runner, "sanitize_sample", sanitize)
    original = Item("secret Dev reference")
    result = runner.blind([original])
    assert observed == [("__INFERENCE_ONLY__", True)]
    assert result[0].answer == "__INFERENCE_ONLY__"
    assert original.answer == "secret Dev reference"


def config():
    return {"schema": "agrimoe.plant_answer_margin.v1", "promote": False,
        "scope": {"development_only": True, "previously_consumed": True,
                  "formal_test_used": False, "native_references_read": False,
                  "independent_confirmation": False, "sota_claim_supported": False},
        "resource": {"gpu_uuid": runner.shared.GPU0_UUID, "min_free_bytes": 24000 * 1024**2,
                     "require_no_compute_apps": False, "cuda_allocator_cap_bytes": 20 * 1024**3},
        "shared_authorization": "user_explicit_gpu0", "output_dir": "/tmp/new_plant_run",
        **{k: getattr(runner.packer, k.upper()) for k in
           ("selection", "training", "objective", "diagnostic_gate", "gate", "budget")}}


def test_scientific_contract_valid():
    runner.validate_config(config())


@pytest.mark.parametrize("field", ["training", "budget", "gate", "selection"])
def test_scientific_contract_rejects_changes(field):
    value = config()
    value[field] = {}
    with pytest.raises(Exception): runner.validate_config(value)


def test_shared_resource_cannot_change_gpu():
    value = config()
    value["resource"]["gpu_uuid"] = "GPU-other"
    with pytest.raises(Exception): runner.validate_config(value)


def test_seal_excludes_live_logs_and_binds_checkpoints(tmp_path):
    runner.write(tmp_path / "registration.json", {})
    (tmp_path / "checkpoint.pt").write_bytes(b"checkpoint")
    (tmp_path / "run.log").write_text("not finalized")
    runner.seal(tmp_path)
    seal = runner.read(tmp_path / "prediction_seal.json")
    assert seal["sealed_before_scoring"]
    assert set(seal["artifacts"]) == {"registration.json", "checkpoint.pt"}
