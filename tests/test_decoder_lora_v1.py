from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import audit_agrimoe_decoder_lora_v1 as audit
from scripts import train_agrimoe_decoder_lora_v1 as runner
from scripts.train_agrimoe_mean_residual_v1 import Requests


class Stage(nn.Module):
    def forward(self, batch):
        return {"predictions": {"projected_queries": batch.value}}


class Language(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(4, 8)
        self.lora_adapter = nn.Linear(4, 8, bias=False)

    def forward(self, inputs_embeds, **kwargs):
        return SimpleNamespace(logits=self.base(inputs_embeds) + self.lora_adapter(inputs_embeds))


class Model(nn.Module):
    _suppress_visual_prefix = False
    moe_controller = None

    def __init__(self):
        super().__init__()
        self.stage2_model = Stage()
        self.bridge = nn.Linear(4, 4)
        self.language_model = Language()

    def _prepare_visual_prefix(self, predictions):
        return self.bridge(predictions["projected_queries"]), torch.ones(1, 3, dtype=torch.bool)

    def _language_inputs(self, visual, mask, questions, answers):
        return visual, torch.ones(1, 3, dtype=torch.long), torch.tensor([[-100, 2, 3]])


def test_real_backward_roles_persistent_steps_and_freeze():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        model = Model()
        parent = {n: v.detach().clone() for n, v in model.state_dict().items()}
        roles = {
            "bridge": ["bridge.weight", "bridge.bias"],
            "lora": ["language_model.lora_adapter.weight"],
        }

        def batches(i):
            return SimpleNamespace(
                stage2=SimpleNamespace(
                    value=torch.ones(1, 3, 4), task_ids=torch.ones(1, dtype=torch.long)
                ),
                questions=("q",),
                answers=("a",),
            )

        for arm in ("control", "candidate"):
            model.load_state_dict(parent)
            active = runner.active_names(model, roles, arm, parent)
            with Requests(model) as observed:
                reports, states = runner.train_arm(
                    model, active, batches, observed, arm, updates=2, device="cpu"
                )
            audit.check_reports(reports, active, states, updates=2)
            assert len(observed.records) == 8
            assert not torch.equal(model.bridge.weight, parent["bridge.weight"])
            assert torch.equal(
                model.language_model.base.weight, parent["language_model.base.weight"]
            )
            assert torch.equal(
                model.language_model.lora_adapter.weight,
                parent["language_model.lora_adapter.weight"],
            ) is (arm == "control")
            reports[1]["optimizer_parameter_steps"][active[0]] = 0
            with pytest.raises(ValueError, match="Persistent"):
                audit.check_reports(reports, active, states, updates=2)


def test_whitelist_and_protocol_refuse_changes():
    model = Model()
    parent = dict(model.state_dict())
    roles = {"bridge": ["bridge.weight"], "lora": ["language_model.base.weight"]}
    with pytest.raises(ValueError, match="topology"):
        runner.active_names(model, roles, "candidate", parent)
    from scripts import agrimoe_decoder_lora_protocol_v1 as p

    c = p.shared.read(p.shared.ROOT / "configs/development/agrimoe_decoder_lora_20261021_v1.json")
    p.validate(c)
    c["training"] = {**c["training"], "updates_per_arm": 256}
    with pytest.raises(ValueError, match="Fixed"):
        p.validate(c)


def test_expected_request_order_and_count():
    rows = audit.expected_trace()
    assert len(rows) == 1136
    assert rows[0] == ("gen", "parent", "correct", 0)
    assert rows[16] == ("train", "control", "correct", 0)
    assert sum(r[0] == "train" for r in rows) == 1024


def test_full_cpu_audit_with_real_optimizer_reports_and_tamper(tmp_path, monkeypatch):
    from scripts import agrimoe_campaign_20261021_v1 as campaign
    from scripts import agrimoe_decoder_lora_protocol_v1 as p
    from scripts import agrimoe_mean_residual_metrics_v1 as metrics
    from scripts import audit_agrimoe_visual_features_v1 as features

    shared = p.shared
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    monkeypatch.setattr(p, "validate", lambda *a: out)
    monkeypatch.setattr(features, "extract_pack", lambda pack: None)
    config = {
        "experiment_id": "agrimoe_synthetic_lora_audit",
        "source_tree_sha256": "a" * 64,
        "resource": {"gpu_uuid": "synthetic"},
        "bindings": {k: {"path": k} for k in ("parent", "optimizer_audit", "train_pack")},
    }
    shared.write(out / "registration.json", config)
    sha = shared.digest(out / "registration.json")
    model = Model()
    parent = {n: v.detach().clone() for n, v in model.state_dict().items()}
    roles = {
        "bridge": ["bridge.weight", "bridge.bias"],
        "lora": ["language_model.lora_adapter.weight"],
    }
    paths = {k: tmp_path / k for k in config["bindings"]}
    torch.save({"trainable_model": parent}, paths["parent"])
    shared.write(paths["optimizer_audit"], {"trainable_names": roles})
    pack = {
        "metadata": {
            "probe": [
                {"sample_id": str(i), "source": "cddm" if i < 8 else "plantexpertvqa"}
                for i in range(16)
            ]
        },
        "probe": [SimpleNamespace(answer="crop") for _ in range(16)],
    }
    torch.save(pack, paths["train_pack"])
    monkeypatch.setattr(shared.legacy, "checked", lambda spec: paths[spec["path"]])
    references = [
        {"sample_id": str(i), "source": m["source"], "reference": "crop"}
        for i, m in enumerate(pack["metadata"]["probe"])
    ]
    raw = {
        g: [{"sample_id": str(i), "prediction": "crop"} for i in range(16)]
        for g in (
            "parent_correct",
            "control_correct",
            "control_zero_visual",
            "control_wrong_visual",
            "candidate_correct",
            "candidate_zero_visual",
            "candidate_wrong_visual",
        )
    }
    trace = [
        {"kind": k, "arm": a, "condition": c, "position": i, "stage2": 1, "lm": 1}
        for k, a, c, i in audit.expected_trace()
    ]
    runtime = {
        "gpu_uuid": "synthetic",
        "peak_reserved_bytes": 0,
        "optimizer_updates": 256,
        "backward_calls": 1024,
        "arms": {},
    }
    reports = {}
    with campaign.reserve(config, sha) as lease:
        shared.write(
            out / "provenance.json",
            {
                "config_sha256": sha,
                "source_tree_sha256": "a" * 64,
                "reservation_sha256": shared.digest(lease["reservation"]),
                "project_commit": "c" * 40,
                "controller_commit": "d" * 40,
            },
        )
        for arm in ("control", "candidate"):
            model.load_state_dict(parent)
            active = runner.active_names(model, roles, arm, parent)
            before = shared.legacy.fingerprint({n: parent[n] for n in active})

            def batches(i):
                return SimpleNamespace(
                    stage2=SimpleNamespace(
                        value=torch.ones(1, 3, 4), task_ids=torch.ones(1, dtype=torch.long)
                    ),
                    questions=("q",),
                    answers=("a",),
                )

            with Requests(model) as observed:
                reports[arm], states = runner.train_arm(
                    model, active, batches, observed, arm, device="cpu"
                )
            values = {n: v.detach().clone() for n, v in model.state_dict().items()}
            values[shared.prior.EXTRA_NAME] = torch.zeros(4, 4)
            torch.save({"trainable_model": values, "optimizer_states": states}, out / (arm + ".pt"))
            runtime["arms"][arm] = {
                "active_names": active,
                "frozen_before": "same",
                "frozen_after": "same",
                "initial_full": "same-init",
                "active_before": before,
                "active_after": shared.legacy.fingerprint({n: values[n] for n in active}),
                "trainable_elements": sum(values[n].numel() for n in active),
            }
        for name, value in (
            ("runtime.json", runtime),
            ("request_trace.json", trace),
            ("private_raw_generations.json", raw),
            ("private_references.json", references),
            ("private_step_reports.json", reports),
        ):
            shared.write(out / name, value)
        shared.write(
            out / "measurement_seal.json",
            {
                "sealed_before_analysis": True,
                "artifacts": {name: shared.digest(out / name) for name in p.SEALED},
            },
        )
        shared.write(out / "metrics.json", metrics.summarize(raw, references))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    summary = audit.audit(config, sha)
    assert summary["status"] == "CPU_AUDIT_PASS" and summary["promote"] is False
    assert summary["training"]["candidate"]["lora_changed"] is True
    with (out / "private_step_reports.json").open("a") as stream:
        stream.write("tamper")
    with pytest.raises(ValueError, match="Seal changed"):
        audit.audit(config, sha)
