from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import audit_agrimoe_visual_semantic_alignment_v1 as audit
from scripts import train_agrimoe_visual_semantic_alignment_v1 as runner
from scripts.train_agrimoe_mean_residual_v1 import Requests


def supervision(arm):
    table = torch.nn.functional.normalize(
        torch.arange(32, dtype=torch.float32).reshape(8, 4) + 1, dim=-1
    )
    return [(table, i % 8, 0.1 if arm == "candidate" else 0.0) for i in range(64)]


class Stage(nn.Module):
    def forward(self, batch):
        return {"predictions": {"projected_queries": batch.value}}


class Language(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(4, 8)
        self.lora_adapter = nn.Linear(4, 8, bias=False)

    def forward(self, inputs_embeds, **kwargs):
        return SimpleNamespace(
            logits=self.base(inputs_embeds) + self.lora_adapter(inputs_embeds)
        )


class Model(nn.Module):
    _suppress_visual_prefix = False
    moe_controller = None

    def __init__(self):
        super().__init__()
        self.stage2_model = Stage()
        self.bridge = nn.Linear(4, 4)
        self.language_model = Language()

    def _prepare_visual_prefix(self, predictions):
        return (
            self.bridge(predictions["projected_queries"]),
            torch.ones(1, 3, dtype=torch.bool),
        )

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
                    model,
                    active,
                    batches,
                    observed,
                    arm,
                    updates=2,
                    device="cpu",
                    supervision=supervision(arm),
                )
            audit.check_reports(reports, active, states, updates=2)
            assert len(observed.records) == 8
            assert not torch.equal(model.bridge.weight, parent["bridge.weight"])
            assert torch.equal(
                model.language_model.base.weight, parent["language_model.base.weight"]
            )
            assert (
                torch.equal(
                    model.language_model.lora_adapter.weight,
                    parent["language_model.lora_adapter.weight"],
                )
                is False
            )
            reports[1]["optimizer_parameter_steps"][active[0]] = 0
            with pytest.raises(ValueError, match="Persistent"):
                audit.check_reports(reports, active, states, updates=2)


def test_whitelist_and_protocol_refuse_changes():
    model = Model()
    parent = dict(model.state_dict())
    roles = {"bridge": ["bridge.weight"], "lora": ["language_model.base.weight"]}
    with pytest.raises(ValueError, match="topology"):
        runner.active_names(model, roles, "candidate", parent)
    from scripts import agrimoe_visual_semantic_alignment_protocol_v1 as p

    c = p.shared.read(
        p.shared.ROOT
        / "configs/development/agrimoe_visual_semantic_alignment_20261021_v1.json"
    )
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
    from scripts import agrimoe_visual_semantic_alignment_protocol_v1 as p
    from scripts import agrimoe_mean_residual_metrics_v1 as metrics
    from scripts import audit_agrimoe_visual_features_v1 as features

    shared = p.shared
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    monkeypatch.setattr(p, "validate", lambda *a: out)
    monkeypatch.setattr(features, "extract_pack", lambda pack: None)
    from scripts import agrimoe_visual_semantic_targets_v1 as semantic

    monkeypatch.setattr(semantic, "audit_targets", lambda *args: None)
    config = {
        "experiment_id": "agrimoe_synthetic_lora_audit",
        "source_tree_sha256": "a" * 64,
        "resource": {"gpu_uuid": "synthetic"},
        "bindings": {
            k: {"path": k} for k in ("parent", "optimizer_audit", "train_pack")
        },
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
    components = {}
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
                        value=torch.ones(1, 3, 4),
                        task_ids=torch.ones(1, dtype=torch.long),
                    ),
                    questions=("q",),
                    answers=("a",),
                )

            components[arm] = []
            with Requests(model) as observed:
                reports[arm], states = runner.train_arm(
                    model,
                    active,
                    batches,
                    observed,
                    arm,
                    device="cpu",
                    supervision=supervision(arm),
                    components=components[arm],
                )
            values = {n: v.detach().clone() for n, v in model.state_dict().items()}
            values[shared.prior.EXTRA_NAME] = torch.zeros(4, 4)
            torch.save(
                {"trainable_model": values, "optimizer_states": states},
                out / (arm + ".pt"),
            )
            runtime["arms"][arm] = {
                "active_names": active,
                "frozen_before": "same",
                "frozen_after": "same",
                "initial_full": "same-init",
                "active_before": before,
                "active_after": shared.legacy.fingerprint(
                    {n: values[n] for n in active}
                ),
                "trainable_elements": sum(values[n].numel() for n in active),
            }
        torch.save({}, out / "private_semantic_targets.pt")
        for name, value in (
            ("runtime.json", runtime),
            ("request_trace.json", trace),
            ("private_raw_generations.json", raw),
            ("private_references.json", references),
            ("private_step_reports.json", reports),
            ("private_loss_components.json", components),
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


def test_semantic_gradient_mask_and_zero_weight_identity():
    from scripts.agrimoe_visual_semantic_targets_v1 import alignment_loss

    model = Model()
    batch = SimpleNamespace(
        stage2=SimpleNamespace(value=torch.randn(1, 3, 4)),
        questions=("q",),
        answers=("a",),
    )
    old = __import__(
        "scripts.train_agrimoe_decoder_lora_v1", fromlist=["full_answer_loss"]
    )
    ce = old.full_answer_loss(model, batch)
    total, parts = runner.full_answer_loss(model, batch, supervision("control")[0])
    assert torch.equal(ce, total) and parts["weight"] == 0
    visual = torch.randn(1, 3, 4, requires_grad=True)
    mask = torch.tensor([[True, False, True]])
    table, target, _ = supervision("candidate")[0]
    loss = alignment_loss(visual, mask, table, target)
    loss.backward()
    assert visual.grad[:, 1].eq(0).all() and visual.grad[:, 0].abs().sum() > 0
    assert table.grad is None
    with pytest.raises(ValueError, match="mask"):
        alignment_loss(visual, torch.zeros_like(mask), table, 0)
    with pytest.raises(ValueError, match="target index"):
        alignment_loss(visual, mask, table, 8)


def test_targets_from_train_only_and_independent_pinned_cpu_rows(tmp_path, monkeypatch):
    import json
    from safetensors.torch import save_file
    from transformers import AutoTokenizer
    from scripts import agrimoe_visual_semantic_targets_v1 as semantic
    from scripts import agrimoe_bounded_checkpoint_v2 as shared

    metadata = [
        {"sample_id": str(i), "source": source, "entity": str(i % 8)}
        for source in ("cddm", "plantexpertvqa")
        for i in range(32)
    ]
    # Identity is global; class labels are permitted only in supervised Train construction.
    for i, row in enumerate(metadata):
        row["sample_id"] = str(i)
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [int(text)])
    embedding = torch.arange(32, dtype=torch.float32).reshape(8, 4) + 1
    spec = semantic.build_spec(metadata, tokenizer)
    tables = semantic.build_tables(spec, lambda ids: embedding[ids])
    out = tmp_path / "out"
    out.mkdir()
    torch.save({"spec": spec, "tables": tables}, out / "private_semantic_targets.pt")
    save_file(
        {"model.embed_tokens.weight": embedding}, str(tmp_path / "weights.safetensors")
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": "weights.safetensors"}})
    )
    source = {
        "qwen": {
            "path": str(tmp_path),
            "files": {
                n: shared.digest(tmp_path / n)
                for n in ("weights.safetensors", "model.safetensors.index.json")
            },
        }
    }
    (tmp_path / "source.json").write_text(json.dumps(source))
    config = {
        "bindings": {
            "source_config": {
                "path": str(tmp_path / "source.json"),
                "sha256": shared.digest(tmp_path / "source.json"),
            }
        }
    }
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    semantic.audit_targets(config, {"metadata": {"train": metadata}}, out)
    tables["cddm"][0, 0] += 1
    torch.save({"spec": spec, "tables": tables}, out / "private_semantic_targets.pt")
    with pytest.raises(ValueError, match="frozen original embeddings"):
        semantic.audit_targets(config, {"metadata": {"train": metadata}}, out)
    with pytest.raises(ValueError, match="row count"):
        semantic.build_spec(metadata[:16], tokenizer)


def test_components_reject_wrong_aux_weight():
    from scripts.agrimoe_visual_semantic_targets_v1 import audit_components

    rows = [
        {"ce": 1.0, "auxiliary": 2.0, "weight": 0.1, "total": 1.2} for _ in range(512)
    ]
    reports = [{"micro_losses": [1.2] * 4} for _ in range(128)]
    audit_components(rows, reports, 0.1)
    rows[0]["weight"] = 0
    with pytest.raises(ValueError, match="values"):
        audit_components(rows, reports, 0.1)
