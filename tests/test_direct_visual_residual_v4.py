from types import SimpleNamespace
import pytest
import torch
from scripts import audit_agrimoe_direct_visual_residual_v4 as audit
from scripts import train_agrimoe_direct_visual_residual_v4 as runner
from scripts.train_agrimoe_mean_residual_v1 import Requests
from test_decoder_lora_v1 import Model as BaseModel
from agrimoe.models.language.cached_visual_prefix_residual_v1 import CachedVisualPrefixResidual


class Model(BaseModel):
    def __init__(self):
        super().__init__()
        self.cached_visual_prefix_residual = CachedVisualPrefixResidual(4, 4)

    def _prepare_visual_prefix(self, predictions):
        prefix, mask = super()._prepare_visual_prefix(predictions)
        mean = predictions["projected_queries"].mean(1)
        return self.cached_visual_prefix_residual(prefix, mask, mean), mask



@pytest.mark.parametrize("seed", [20261033, 20261034])
def test_full_cpu_audit_with_real_optimizer_reports_and_tamper(
    tmp_path, monkeypatch, seed
):
    from scripts import agrimoe_campaign_20261022_v4 as campaign
    from scripts import agrimoe_direct_residual_protocol_v4 as p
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
        "training": {"seed": seed, "residual_learning_rate": 1e-3 if seed == 20261033 else 3e-4},
        "source_tree_sha256": "a" * 64,
        "resource": {"gpu_uuid": "synthetic"},
        "bindings": {
            k: {"path": k}
            for k in ("parent", "optimizer_audit", "train_pack", "source_config")
        },
    }
    shared.write(out / "registration.json", config)
    sha = shared.digest(out / "registration.json")
    model = Model()
    model.tokenizer = SimpleNamespace(eos_token_id=3, encode=lambda text, **kw: [2])
    model.max_answer_tokens = 256
    from transformers import AutoTokenizer

    monkeypatch.setattr(
        AutoTokenizer, "from_pretrained", lambda *a, **kw: model.tokenizer
    )
    parent = {n: v.detach().clone() for n, v in model.state_dict().items()}
    roles = {
        "bridge": ["bridge.weight", "bridge.bias"],
        "lora": ["language_model.lora_adapter.weight"],
    }
    paths = {k: tmp_path / k for k in config["bindings"]}
    torch.save({"trainable_model": {n:v for n,v in parent.items() if n != shared.prior.EXTRA_NAME}}, paths["parent"])
    shared.write(paths["optimizer_audit"], {"trainable_names": roles})
    shared.write(paths["source_config"], {"qwen": {"path": "synthetic", "files": {}}})
    pack = {
        "metadata": {
            "probe": [
                {"sample_id": str(i), "source": "cddm" if i < 8 else "plantexpertvqa"}
                for i in range(16)
            ]
        },
        "probe": [SimpleNamespace(answer="crop") for _ in range(16)],
    }
    pack["train"] = [
        SimpleNamespace(answer="a", stage2=SimpleNamespace(sample_id=str(i)))
        for i in range(64)
    ]
    pack["metadata"]["train"] = [{"sample_id": str(i), "source": "cddm" if i < 32 else "plantexpertvqa", "entity": str(i % 8)} for i in range(64)]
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
    receipts = {}
    components = {}
    semantic_receipts = {}
    table = torch.nn.functional.normalize(torch.arange(32).float().reshape(8, 4) + 1, dim=-1)
    spec = {"classes": {source: [str(i) for i in range(8)] for source in ("cddm", "plantexpertvqa")}}
    from scripts import agrimoe_visual_semantic_targets_v1 as semantics

    def audit_prototypes(config, pack, out):
        saved = torch.load(out / "private_semantic_targets.pt", weights_only=False)
        assert saved["spec"] == spec
        assert torch.equal(saved["tables"]["cddm"], table)
    monkeypatch.setattr(semantics, "audit_targets", audit_prototypes)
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
                        value=torch.arange(12).float().reshape(1, 3, 4) + 1,
                        task_ids=torch.ones(1, dtype=torch.long),
                        sample_ids=(str(i),),
                    ),
                    questions=("q",),
                    answers=("a",),
                )

            receipts[arm] = []
            components[arm] = []
            semantic_receipts[arm] = []
            with Requests(model) as observed:
                reports[arm], states = runner.train_arm(
                    model,
                    active,
                    batches,
                    observed,
                    arm,
                    device="cpu",
                    expected_answers=["a"] * 64,
                    receipts=receipts[arm],
                    components=components[arm],
                    semantic_receipts=semantic_receipts[arm],
                    supervision=[(table, i % 8, 0.1) for i in range(64)],
                    shuffle_seed=seed,
                    residual_learning_rate=config["training"]["residual_learning_rate"],
                )
            values = {n: v.detach().clone() for n, v in model.state_dict().items()}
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
        torch.save({"spec": spec, "tables": {"cddm": table, "plantexpertvqa": table}}, out / "private_semantic_targets.pt")
        for name, value in (
            ("private_loss_components.json", components),
            ("private_semantic_receipts.json", semantic_receipts),
            ("runtime.json", runtime),
            ("request_trace.json", trace),
            ("private_raw_generations.json", raw),
            ("private_references.json", references),
            ("private_step_reports.json", reports),
            ("private_training_target_receipts.json", receipts),
            ("private_train_order.json", runner.training_order(seed)),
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
    semantic_path = out / "private_semantic_receipts.json"
    original_semantic = semantic_path.read_bytes()
    seal_path = out / "measurement_seal.json"
    original_seal = seal_path.read_bytes()
    altered = shared.read(semantic_path)
    altered["candidate"][0]["target"] = (altered["candidate"][0]["target"] + 1) % 8
    import json
    semantic_path.write_text(json.dumps(altered))
    seal = shared.read(seal_path)
    seal["artifacts"][semantic_path.name] = shared.digest(semantic_path)
    seal_path.write_text(json.dumps(seal))
    with pytest.raises(ValueError, match="Actual semantic targets"):
        audit.audit(config, sha)
    semantic_path.write_bytes(original_semantic)
    seal_path.write_bytes(original_seal)
    steps_path = out / "private_step_reports.json"
    original_steps = steps_path.read_bytes()
    changed = shared.read(steps_path)
    changed["candidate"][0]["optimizer_groups"][1]["lr"] = 1e-5
    steps_path.write_text(json.dumps(changed))
    seal = shared.read(seal_path)
    seal["artifacts"][steps_path.name] = shared.digest(steps_path)
    seal_path.write_text(json.dumps(seal))
    with pytest.raises(ValueError, match="Optimizer groups differ"):
        audit.audit(config, sha)
    steps_path.write_bytes(original_steps)
    seal_path.write_bytes(original_seal)
    with (out / "private_step_reports.json").open("a") as stream:
        stream.write("tamper")
    with pytest.raises(ValueError, match="Seal changed"):
        audit.audit(config, sha)


def test_shuffle_contract_and_target_tampering():
    from scripts.agrimoe_direct_residual_order_v4 import training_order, audit_targets

    a, b = training_order(20261033), training_order(20261034)
    assert a == training_order(20261033) and a != b
    for order in (a, b):
        assert len(order) == 512
        assert all(
            sorted(order[i : i + 64]) == list(range(64)) for i in range(0, 512, 64)
        )
    pack = {
        "train": [
            SimpleNamespace(answer="a", stage2=SimpleNamespace(sample_id=str(i)))
            for i in range(64)
        ],
        "metadata": {"train": [{"sample_id": str(i)} for i in range(64)]},
    }
    tok = SimpleNamespace(eos_token_id=3, encode=lambda text, **kw: [2])
    rows = [{"sample_id": str(i), "answer_token_ids": [2, 3]} for i in a]
    audit_targets({"control": rows, "candidate": rows}, a, pack, tok, 20261033)
    with pytest.raises(ValueError, match="shuffle"):
        audit_targets({"control": rows, "candidate": rows}, b, pack, tok, 20261033)
    with pytest.raises(ValueError, match="causal targets"):
        audit_targets(
            {"control": rows, "candidate": rows[::-1]}, a, pack, tok, 20261033
        )
    with pytest.raises(ValueError, match="Unregistered"):
        training_order(0)


def test_registered_replication_identity_and_seed_binding():
    from scripts import agrimoe_direct_residual_protocol_v4 as p

    for trial, (seed, lr) in p.TRIALS.items():
        f = (
            p.shared.ROOT
            / f"configs/development/{trial}.json"
        )
        c = p.shared.read(f)
        p.validate(c, True)
        c["training"] = {**c["training"], "seed": seed + 5}
        with pytest.raises(ValueError, match="Fixed protocol"):
            p.validate(c, True)
