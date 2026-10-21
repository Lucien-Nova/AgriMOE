from pathlib import Path

import pytest

from scripts import agrimoe_campaign_20261021_v1 as c
from scripts import diagnose_agrimoe_generation_contract_v1 as d


def test_new_budget_four_slots_no_refund(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path)
    for i in range(4):
        config = {"experiment_id": f"agrimoe_synthetic_{i}"}
        if i == 1:
            with pytest.raises(RuntimeError, match="synthetic"):
                with c.reserve(config, "a" * 64):
                    raise RuntimeError("synthetic")
        else:
            with c.reserve(config, "a" * 64) as lease:
                assert len(lease["fds"]) == 2
        value = c.read(c.folder() / (config["experiment_id"] + ".completion.json"))
        assert value["reserved_seconds"] == 7200
        assert value["launcher_succeeded"] is (i != 1)
    with pytest.raises(ValueError, match="exhausted"):
        with c.reserve({"experiment_id": "agrimoe_synthetic_4"}, "b" * 64):
            pass
    assert len(list(c.folder().glob("*.reservation.json"))) == 4


def test_no_duplicate_trial_or_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path)
    config = {"experiment_id": "agrimoe_duplicate"}
    with c.reserve(config, "a" * 64):
        pass
    with pytest.raises(FileExistsError):
        with c.reserve(config, "a" * 64):
            pass
    path = c.folder() / "bad.reservation.json"
    path.symlink_to(Path(__file__))
    with pytest.raises(ValueError, match="symlink"):
        with c.reserve({"experiment_id": "agrimoe_new"}, "a" * 64):
            pass


def test_original_order_source_selection():
    records = [{"source": s} for s in ("cddm", "plantexpertvqa") for _ in range(8)]
    assert d.select_rows(records) == [0, 1, 8, 9]
    with pytest.raises(ValueError):
        d.select_rows(records[:4])


def test_capture_actual_tiny_peft_bridge_and_independent_audit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from torch import nn
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
    from scripts import audit_agrimoe_generation_contract_v1 as audit
    from scripts.agrimoe_development_repair import install_generation_repair

    class Tokenizer:
        eos_token_id, pad_token_id = 1, 0

        def __len__(self):
            return 16

        def convert_ids_to_tokens(self, ids):
            return ["." if i < 2 else f"word{i}" for i in ids]

        def apply_chat_template(self, *args, **kwargs):
            return [2, 3, 4]

        def encode(self, *args, **kwargs):
            return [7, 8]

        def batch_decode(self, ids, **kwargs):
            return ["synthetic"]

    class Stage(nn.Module):
        def forward(self, batch):
            return {
                "predictions": {
                    "projected_queries": batch.queries,
                    "query_mask": torch.tensor([[True, False, True]]),
                }
            }

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        lm = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=16,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                eos_token_id=1,
                pad_token_id=0,
                max_position_embeddings=256,
                use_cache=False,
            )
        )
        language = get_peft_model(
            lm, LoraConfig(task_type=TaskType.CAUSAL_LM, r=2, target_modules=["q_proj", "v_proj"])
        )
        bridge = QwenVisionLanguageBridge(
            Stage(), language, Tokenizer(), 4, max_answer_tokens=8, max_sequence_tokens=256
        ).eval()
        install_generation_repair(bridge)
        batch = SimpleNamespace(
            stage2=SimpleNamespace(queries=torch.randn(1, 3, 4)),
            questions=("question",),
            answers=("answer",),
        )
        original = language.generate
        with torch.no_grad():
            result = d.capture_request(bridge, batch, "cpu")
        assert language.generate == original and "generate" not in language.__dict__
        assert not lm._forward_pre_hooks and not bridge.stage2_model._forward_hooks
        assert result["prefix_equal"] is True
        evidence = [
            {
                "arm": a,
                "condition": c,
                "position": i,
                "source": "cddm" if i < 2 else "plantexpertvqa",
                **result,
            }
            for a in d.ARMS
            for c in d.CONDITIONS
            for i in (0, 1, 8, 9)
        ]
        summary = audit.summarize(evidence)
        assert summary["all_steps_within_tolerance"] is True
        assert summary["all_prefixes_equal"] is True
        assert summary["promote"] is False
        monkeypatch.setattr(c, "ROOT", tmp_path)
        monkeypatch.setattr(audit.protocol, "validate", lambda *a: tmp_path / "run")
        out = tmp_path / "run"
        out.mkdir()
        config = {
            "experiment_id": "agrimoe_cpu_audit",
            "source_tree_sha256": "a" * 64,
            "resource": {"gpu_uuid": "synthetic"},
        }
        c.write(out / "registration.json", config)
        config_sha = c.digest(out / "registration.json")
        with c.reserve(config, config_sha) as lease:
            c.write(
                out / "provenance.json",
                {
                    "config_sha256": config_sha,
                    "source_tree_sha256": "a" * 64,
                    "reservation_sha256": c.digest(lease["reservation"]),
                    "project_commit": "c" * 40,
                    "controller_commit": "d" * 40,
                },
            )
            torch.save(evidence, out / "private_evidence.pt")
            c.write(
                out / "runtime.json",
                {
                    "arms": {
                        a: {"state_before": "frozen", "state_after": "frozen"} for a in d.ARMS
                    },
                    "chosen_positions": [0, 1, 8, 9],
                    "gpu_uuid": "synthetic",
                    "peak_reserved_bytes": 0,
                    "optimizer_updates": 0,
                    "backward_calls": 0,
                },
            )
            c.write(
                out / "measurement_seal.json",
                {
                    "sealed_before_analysis": True,
                    "artifacts": {name: c.digest(out / name) for name in d.SEALED},
                },
            )
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        assert audit.audit(config, config_sha)["status"] == "CPU_AUDIT_PASS"
        with (out / "private_evidence.pt").open("ab") as stream:
            stream.write(b"tamper")
        with pytest.raises(ValueError, match="Sealed"):
            audit.audit(config, config_sha)
        evidence[0] = {**evidence[0], "processed": [v.clone() for v in result["processed"]]}
        evidence[0]["processed"][0][0, 2] += 1
        with pytest.raises(ValueError, match="processors"):
            audit.summarize(evidence)


def test_launcher_provenance_reservation_and_completion(tmp_path, monkeypatch):
    from scripts import diagnose_agrimoe_prefix_ablation_v1 as prefix
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resource

    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(d, "ROOT", tmp_path)
    controller = tmp_path / "controller"
    controller.mkdir()
    path, plan = tmp_path / "config.json", controller / "plan.json"
    c.write(path, {"test": True})
    c.write(plan, {"test": True})
    monkeypatch.setattr(c, "CAMPAIGN", controller / "campaign.json")
    c.write(c.CAMPAIGN, {"test": True})
    monkeypatch.setattr(c, "authorize", lambda *a: plan)
    monkeypatch.setattr(prefix, "_clean_git", lambda *a: None)
    monkeypatch.setattr(resource, "check_gpu_resource", lambda *a: None)
    monkeypatch.setattr(d.legacy, "tree_digest", lambda: "a" * 64)
    out = tmp_path / "outputs/agrimoe_launcher_test"
    monkeypatch.setattr(d, "validate", lambda *a: out)
    monkeypatch.setattr(d.subprocess, "check_output", lambda *a, **k: "c" * 40)

    class Process:
        returncode = 0

        def __init__(self, command, **kwargs):
            assert len(kwargs["pass_fds"]) == 2
            assert "GITHUB_TOKEN" not in kwargs["env"]
            assert "--config-sha256" in command

        def wait(self, **kwargs):
            return 0

    monkeypatch.setattr(d.subprocess, "Popen", Process)
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic-secret-do-not-output")
    config = {
        "experiment_id": "agrimoe_launcher_test",
        "resource": {"gpu_uuid": "synthetic"},
        "source_tree_sha256": "a" * 64,
    }
    d.run(config, path, "synthetic")
    provenance = c.read(out / "provenance.json")
    assert provenance["config_sha256"] == c.digest(path)
    assert provenance["plan_sha256"] == c.digest(plan)
    receipt = c.read(c.folder() / "agrimoe_launcher_test.completion.json")
    assert receipt["launcher_succeeded"] is True
