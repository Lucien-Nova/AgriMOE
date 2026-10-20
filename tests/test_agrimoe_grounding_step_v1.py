import json
import os
import subprocess
import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scripts import agrimoe_grounding_step_protocol_v1 as p
from scripts import agrimoe_grounding_step_summary_v1 as score
from scripts import audit_agrimoe_grounding_step_v1 as auditor
from scripts import tune_agrimoe_grounding_step_v1 as runner

CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs/development/agrimoe_grounding_step_20261020_v1.json"
)


@pytest.fixture
def draft():
    return p.read(CONFIG)


@pytest.fixture
def temporary_root(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(p, "ROOT", root)
    monkeypatch.setattr(p.shared, "ROOT", root)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    return root


def approved(draft):
    config = deepcopy(draft)
    config.update(
        execution_enabled=True,
        approved_by_user=True,
        authorization_reference="synthetic unit test only",
        source_tree_sha256="a" * 64,
    )
    return config


def controller_tree(root, config):
    controller = root.parent / "autoresearch"
    plans = controller / "plans"
    plans.mkdir(parents=True)
    path = root / "config.json"
    p.write(path, config)
    plan_path = (root / config["controller_plan"]).resolve()
    plan = {
        "execution_enabled": True,
        "approved_by_user": True,
        "experiment_id": config["experiment_id"],
        "runtime_registration_sha256": p.digest(path),
        "budget": p.BUDGET,
        "scope": p.SCOPE,
    }
    p.write(plan_path, plan)
    p.write(
        controller / "workflow.json",
        {"approved_run_plans": [str(plan_path.relative_to(controller))]},
    )
    campaign = {
        "execution_enabled": True,
        "proposed_resource_envelope": p.ENVELOPE,
        "approved_gpu_uuids": [config["resource"]["gpu_uuid"]],
        "data_scope": {"sealed_test_native_access": False},
        "approved_trial_ids": [config["experiment_id"]],
    }
    campaign_path = plans / "research_campaign_20261020_v1.json"
    p.write(campaign_path, campaign)
    return path, controller, plan_path, campaign_path


class Stage2(nn.Module):
    def forward(self, batch):
        return None


class LM(nn.Module):
    def forward(self, **kwargs):
        return None


class TinyBridge:
    def __init__(self):
        self.stage2_model = Stage2().eval()
        self.language_model = LM().eval()
        self._suppress_visual_prefix = False

    @contextmanager
    def without_visual_prefix(self):
        self._suppress_visual_prefix = True
        try:
            yield
        finally:
            self._suppress_visual_prefix = False


@pytest.mark.parametrize("trial_kind", ["original", "projection", "weighted"])
def test_cpu_synthetic_training_worker_and_independent_audit(
    draft, temporary_root, monkeypatch, trial_kind
):
    """Exercise orchestration only: every data/GPU/loader dependency is synthetic."""
    from contextlib import nullcontext
    from dataclasses import dataclass

    projection_trial = trial_kind == "projection"
    config = approved(draft)
    if trial_kind == "weighted":
        config = weighted_config(config)
    if projection_trial:
        config = projection_config(config)
    config_path, _, plan_path, campaign_path = controller_tree(temporary_root, config)
    sha = p.digest(config_path)
    paths = {key: temporary_root / (key + ".synthetic") for key in config["bindings"]}
    samples = [SimpleNamespace(answer=f"answer_{i}", sample_id=f"synthetic_{i}") for i in range(4)]
    records = [
        {"sample_id": s.sample_id, "answer": s.answer, "source": str(i // 2), "entity": str(i)}
        for i, s in enumerate(samples)
    ]
    p.write(paths["selection"], {"selection": {"indices": [0, 1, 2, 3], "records": records}})
    p.write(
        paths["source_config"],
        {
            "inputs": {
                key: {"path": "synthetic/" + key, "sha256": "d" * 64}
                for key in ("parent", "vocabulary", "query_config", "moe_config")
            },
            "qwen": {"files": {}, "path": "synthetic-unused"},
        },
    )
    aliases = {spec["path"]: paths[key] for key, spec in config["bindings"].items()}

    @dataclass
    class RouterConfig:
        capacity_factor: float = 2.0

    class FrozenTiny(nn.Module):
        without_visual_prefix = TinyBridge.without_visual_prefix

        def __init__(self):
            super().__init__()
            self.scalar = nn.Parameter(torch.ones(1))
            self.visual_to_language = nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                self.visual_to_language.weight.fill_(1.0)
            self.stage2_model, self.language_model = Stage2(), LM()
            self._suppress_visual_prefix = False
            self.use_vision_boundaries = False
            self.auxiliary_weight = 0.0
            self.max_answer_tokens, self.max_sequence_tokens = 128, 1024
            self.tokenizer = SimpleNamespace(eos_token_id=1)
            self.moe_controller = SimpleNamespace(
                router_locked=False,
                layers=[
                    SimpleNamespace(config=RouterConfig(), router=SimpleNamespace(active_noise=0.0))
                ],
            )

    model = FrozenTiny()

    def activate(model, names, initial):
        model.requires_grad_(False)
        model.scalar.requires_grad_(True)
        if projection_trial:
            model.visual_to_language.weight.requires_grad_(True)
        model.eval()
        return ["scalar", "visual_to_language.weight"] if projection_trial else ["scalar"]

    p.write(
        paths["optimizer_audit"],
        {
            "trainable_names": {
                "bridge": (
                    ["scalar", "visual_to_language.weight"] if projection_trial else ["scalar"]
                ),
                "lora": [],
                "moe": [],
            }
        },
    )
    original_load = torch.load
    parent = {name: value.clone() for name, value in model.state_dict().items()}
    loads = []

    def load(path, **kwargs):
        loads.append(path)
        assert kwargs == {"map_location": "cpu", "weights_only": False}
        if path == paths["train_pack"]:
            return {"train": samples}
        assert path == paths["parent"]
        return {"trainable_model": parent}

    def matrix(model, collator, views, answers, contracts, crop, blind, counts, training=False):
        for _ in range(2):
            model.stage2_model(SimpleNamespace(task_ids=torch.zeros(1, dtype=torch.long)))
            for _ in range(2):
                model.language_model(
                    inputs_embeds=torch.ones(1, 2, 3),
                    attention_mask=torch.ones(1, 2),
                    use_cache=False,
                )
        counts[
            "training_stage2_sample_forwards"
            if training
            else "pair_evaluation_stage2_sample_forwards"
        ] += 2
        counts[
            "training_teacher_forced_sample_forwards"
            if training
            else "pair_evaluation_teacher_forced_sample_forwards"
        ] += 4
        ce = 2.0 if model._suppress_visual_prefix else p.PARENT_REPLAY_CE[views]
        return torch.tensor([[ce, 3.0], [3.0, ce]]) + (
            model.scalar - 1 + model.visual_to_language.weight.reshape(1) - 1
        ) * torch.tensor([[1.0, -1.0], [-1.0, 1.0]])

    def objective(m, arm):
        ce = (m[0, 0] + m[1, 1]) / 2
        left, right = m[0, 1] - m[0, 0], m[1, 1] - m[1, 0]
        paired = (
            ce
            + 0.25 * (F.softplus(1 - left) + F.softplus(1 + right))
            + 0.5 * F.softplus(1 - (left - right))
        )
        return (ce + 0 * m.sum() if arm == "crop_ce" else paired), {}

    pair = SimpleNamespace(
        objective=objective,
        PAIRS=((0, 1), (2, 3)),
        matrix_forward=matrix,
        pair_views=lambda crop, samples, subset, condition: condition,
    )
    crop = SimpleNamespace(
        base=SimpleNamespace(
            science=SimpleNamespace(sample_id=lambda s: s.sample_id),
            token_contract=lambda *args: {},
        ),
        shared=SimpleNamespace(build=lambda *args: (model, None, None)),
        activate_bridge=activate,
        disable_language_checkpointing=lambda model: None,
        mode_guard=lambda model: None,
    )
    modules = {"pair_code": pair, "crop_code": crop, "blind_code": SimpleNamespace()}
    by_path = {paths[key]: module for key, module in modules.items()}
    monkeypatch.setattr(
        runner.legacy, "checked", lambda spec: aliases.get(spec["path"], temporary_root)
    )
    monkeypatch.setattr(runner.legacy, "load_module", lambda name, path: by_path[path])
    monkeypatch.setattr(runner.legacy, "tree_digest", lambda: config["source_tree_sha256"])
    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a: SimpleNamespace(uuid=config["resource"]["gpu_uuid"], total_memory=48 * 1024**3),
    )
    caps = []
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda value: caps.append(value)
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr("scripts.run_agrimoe_track_b.seed_everything", lambda *a: None)
    monkeypatch.setattr(
        "scripts.tune_agrimoe_regularizer_lifecycle_v1.check_gpu_resource", lambda *a: None
    )
    out = p.validate(config, ready=True)
    with p.campaign_slot(config, sha) as lease:
        out.mkdir()
        p.write(out / "registration.json", config)
        p.write(
            out / "provenance.json",
            {
                "config_sha256": sha,
                "source_tree_sha256": config["source_tree_sha256"],
                "controller_plan_sha256": p.digest(plan_path),
                "campaign_sha256": p.digest(campaign_path),
                "reservation_sha256": p.digest(lease["reservation"]),
                "project_commit": "1" * 40,
                "controller_commit": "2" * 40,
            },
        )
        monkeypatch.setenv("AGRIMOE_PREFIX_WORKER", str(out))
        monkeypatch.setenv("AGRIMOE_PREFIX_LEASE_FD", str(lease["fd"]))
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", config["resource"]["gpu_uuid"])
        runner.worker(config, config_path)
    assert loads == [paths["train_pack"], paths["parent"]]
    assert caps == [20 / 48]
    assert p.read(out / "actual_budget.json") == p.BUDGET
    assert model._suppress_visual_prefix is False and model.scalar.requires_grad
    assert not torch.equal(model.scalar, parent["scalar"])
    if projection_trial:
        assert not model.visual_to_language.weight.requires_grad
        assert torch.equal(model.visual_to_language.weight, parent["visual_to_language.weight"])
    torch.save({"trainable_model": parent}, paths["parent"])
    monkeypatch.setattr(torch, "load", original_load)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    auditor.audit(config, sha)
    report = p.read(out / "completion_audit.json")
    assert (
        report["gpu_replayed"] is False
        and report["small_checkpoints_independently_checked"] is True
    )
    if projection_trial:
        saved_bytes = (out / "candidate.pt").read_bytes()
        original_seal = (out / "measurement_seal.json").read_text()
        forged = torch.load(out / "candidate.pt", map_location="cpu", weights_only=False)
        forged["trainable_model"]["visual_to_language.weight"].add_(1.0)
        torch.save(forged, out / "candidate.pt")
        manifest = p.read(out / "measurement_seal.json")
        manifest["artifacts"]["candidate.pt"] = p.digest(out / "candidate.pt")
        (out / "measurement_seal.json").write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="Frozen/unused small tensor changed"):
            auditor.audit(config, sha)
        (out / "candidate.pt").write_bytes(saved_bytes)
        (out / "measurement_seal.json").write_text(original_seal)
    # Re-sealing a forged checkpoint must not bypass independent update-norm checks.
    saved = torch.load(out / "control.pt", map_location="cpu", weights_only=False)
    saved["trainable_model"]["scalar"].add_(1.0)
    torch.save(saved, out / "control.pt")
    seal = p.read(out / "measurement_seal.json")
    seal["artifacts"]["control.pt"] = p.digest(out / "control.pt")
    (out / "measurement_seal.json").write_text(json.dumps(seal))
    with pytest.raises(ValueError, match="Delta norm differs"):
        auditor.audit(config, sha)


def test_closed_template_no_model_or_asset_access(draft, monkeypatch):
    monkeypatch.setattr(runner.legacy, "checked", lambda *a, **k: pytest.fail("asset access"))
    p.validate(draft)
    with pytest.raises(ValueError, match="Execution disabled"):
        runner.run(draft, CONFIG, draft["resource"]["gpu_uuid"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("learning_rate", 1e-4),
        ("objectives", {"control": "species_pair", "candidate": "crop_ce"}),
        ("budget", {}),
        ("scope", {}),
        ("output_dir", "outputs/old"),
        ("execution_enabled", 1),
    ],
)
def test_contract_drift_fails(draft, field, value):
    draft[field] = value
    with pytest.raises(ValueError):
        p.validate(draft)


def data():
    before = {
        name: [
            {
                "matrix": [
                    [p.PARENT_REPLAY_CE.get(name, 6.8), 5.0],
                    [5.0, p.PARENT_REPLAY_CE.get(name, 6.8)],
                ]
            }
        ]
        * 2
        for name in p.BEFORE
    }
    before["correct_replay"] = deepcopy(before["correct"])
    return {
        arm: {
            "before": deepcopy(before),
            "after": {name: [{"matrix": [[3.8, 4.0], [4.0, 3.8]]}] * 2 for name in p.AFTER},
        }
        for arm in p.ARMS
    }


def test_independent_summary_matches_and_stays_nonpromoting():
    values = data()
    worker = score.summarize(values)
    independent = auditor.recompute(values)
    from scripts.audit_agrimoe_prefix_ablation_v1 import _compare

    _compare(worker, independent)
    assert worker["promote"] is False and worker["claim_sota"] is False
    assert worker["diagnostic_effect_gate"]["passed"] is False


def test_visual_margin_alone_cannot_hide_candidate_ce_regression():
    values = data()
    for row in values["candidate"]["after"]["correct"]:
        row["matrix"] = [[3.9, 7.0], [7.0, 3.9]]
    values["candidate"]["after"]["zero_visual"] = [{"matrix": [[5.0, 5.0], [5.0, 5.0]]}] * 2
    values["candidate"]["after"]["wrong_visual"] = [{"matrix": [[5.0, 5.0], [5.0, 5.0]]}] * 2
    result = score.summarize(values)
    assert result["diagnostic_effect_gate"]["checks"]["both_visual_advantages_improve"]
    assert not result["diagnostic_effect_gate"]["checks"]["candidate_ce_not_worse_than_control"]
    assert not result["diagnostic_effect_gate"]["passed"]


def test_per_cell_replay_and_independent_restore_required():
    values = data()
    values["candidate"]["before"]["correct_replay"][0]["matrix"][0][1] += 0.1
    with pytest.raises(ValueError):
        score.summarize(values)
    with pytest.raises(ValueError):
        auditor.recompute(values)


def test_metadata_cli_never_imports_torch():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys;from scripts.tune_agrimoe_grounding_step_v1 import main;"
            f"main(['--config',{str(CONFIG)!r}]);assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=CONFIG.parents[2],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("fault", ["order", "gradient", "extra", "incomplete", "batch"])
def test_counter_rejects_wrong_phase_or_budget(fault):
    model = TinyBridge()
    with runner.Counter(model) as counter, torch.no_grad():
        with pytest.raises(ValueError):
            if fault == "order":
                counter.start("candidate", "before/correct")
            else:
                counter.start("control", "before/correct")
                if fault == "gradient":
                    with torch.enable_grad():
                        model.stage2_model(
                            SimpleNamespace(task_ids=torch.zeros(1, dtype=torch.long))
                        )
                elif fault == "incomplete":
                    counter.end()
                elif fault == "batch":
                    model.stage2_model(SimpleNamespace(task_ids=torch.zeros(2, dtype=torch.long)))
                else:
                    for _ in range(4):
                        model.stage2_model(
                            SimpleNamespace(task_ids=torch.zeros(1, dtype=torch.long))
                        )
                        for _ in range(2):
                            model.language_model(
                                inputs_embeds=torch.ones(1, 2, 3),
                                attention_mask=torch.ones(1, 2),
                                use_cache=False,
                            )
                    model.stage2_model(SimpleNamespace(task_ids=torch.zeros(1, dtype=torch.long)))
    assert not model.stage2_model._forward_pre_hooks


def test_scalar_gate_can_pass_without_claiming_promotion():
    values = data()
    values["candidate"]["after"]["correct"] = [
        {"matrix": [[3.5, 5.0], [5.0, 3.5]]} for _ in range(2)
    ]
    for name in ("zero_visual", "wrong_visual"):
        values["candidate"]["after"][name] = [
            {"matrix": [[4.0, 4.0], [4.0, 4.0]]} for _ in range(2)
        ]
    result = score.summarize(values)
    assert result["diagnostic_effect_gate"]["passed"] is True
    assert result["promote"] is False and result["independent_confirmation"] is False
    from scripts.audit_agrimoe_prefix_ablation_v1 import _compare

    _compare(result, auditor.recompute(values))


def projection_config(config):
    result = deepcopy(config)
    result.update(
        schema=p.PROJECTION_SCHEMA,
        experiment_id="agrimoe_projection_freeze_step_synthetic",
        output_dir="outputs/agrimoe_projection_freeze_step_synthetic",
        objectives=dict(p.PROJECTION_OBJECTIVES),
        trainable_policy=dict(p.TRAINABLE_POLICY),
        controller_plan="../autoresearch/plans/projection_freeze_synthetic.json",
    )
    return result


def test_projection_policy_is_explicit_and_old_schema_unchanged(draft):
    new = projection_config(draft)
    p.validate(new)
    assert p.trainable_policy(draft, "candidate") == "full_bridge"
    assert p.trainable_policy(new, "candidate") == "freeze_language_projection"
    names = ["q.weight", "visual_to_language.0.weight", "visual_to_language.1.bias"]
    assert p.select_trainable_names(names, "full_bridge") == names
    assert p.select_trainable_names(names, "freeze_language_projection") == ["q.weight"]
    for bad in ([], ["q.weight"], ["visual_to_language.1.weight"]):
        with pytest.raises(ValueError):
            p.select_trainable_names(bad, "freeze_language_projection")
    altered = projection_config(draft)
    altered["objectives"] = dict(p.OBJECTIVES)
    with pytest.raises(ValueError, match="Training objective"):
        p.validate(altered)
    new["trainable_policy"]["candidate"] = "full_bridge"
    with pytest.raises(ValueError, match="Trainable policy"):
        p.validate(new)


def weighted_config(config):
    result = deepcopy(config)
    result.update(
        schema=p.WEIGHTED_SCHEMA,
        experiment_id="agrimoe_weighted_grounding_step_synthetic",
        output_dir="outputs/agrimoe_weighted_grounding_step_synthetic",
        controller_plan="../autoresearch/plans/weighted_grounding_synthetic.json",
        pair_scale=0.1,
    )
    return result


@pytest.mark.parametrize("scale", [0.0, 1.0, True, "0.1", float("nan"), float("inf")])
def test_weighted_scale_drift_rejected(draft, scale):
    config = weighted_config(draft)
    config["pair_scale"] = scale
    with pytest.raises(ValueError, match="paired-pressure scale"):
        p.validate(config)


def test_weighted_loss_value_gradient_and_independent_objective_audit(draft):
    config = weighted_config(draft)
    p.validate(config)
    assert p.trainable_policy(config, "candidate") == "full_bridge"
    matrix = torch.tensor([[2.0, 3.0], [3.5, 2.5]], dtype=torch.float64, requires_grad=True)

    def objective(m, arm):
        ce = (m[0, 0] + m[1, 1]) / 2
        left, right = m[0, 1] - m[0, 0], m[1, 1] - m[1, 0]
        paired = (
            ce
            + 0.25 * (F.softplus(1 - left) + F.softplus(1 + right))
            + 0.5 * F.softplus(1 - left + right)
        )
        return (ce + 0 * m.sum() if arm == "crop_ce" else paired), {}

    pair = SimpleNamespace(objective=objective)
    actual = runner.training_loss(matrix, "candidate", config, pair)
    ce, _ = objective(matrix, "crop_ce")
    raw, _ = objective(matrix, "species_pair")
    expected = ce + 0.1 * (raw - ce)
    assert torch.equal(actual, expected)
    got = torch.autograd.grad(actual, matrix, retain_graph=True)[0]
    want = torch.autograd.grad(expected, matrix, retain_graph=True)[0]
    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)
    assert torch.equal(runner.training_loss(matrix, "control", config, pair), ce)
    update = {
        "training_matrices": [matrix.detach().tolist()] * 2,
        "micro_losses": [float(actual.detach())] * 2,
    }
    auditor.verify_training_objective(update, "candidate", config)
    update["micro_losses"][1] += 0.01
    with pytest.raises(ValueError, match="training objective differs"):
        auditor.verify_training_objective(update, "candidate", config)
