"""CPU synthetic orchestration only; all loaders/CUDA are mocked, no real model/data."""

import importlib.util
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
from scripts import agrimoe_mean_residual_protocol_v1 as p
from scripts import audit_agrimoe_mean_residual_v1 as auditor
from scripts import train_agrimoe_mean_residual_v1 as runner


@dataclass
class RouterConfig:
    capacity_factor: float = 2.0


class Stage(nn.Module):
    def __init__(self):
        super().__init__()
        self.scalar = nn.Parameter(torch.ones(1))

    def forward(self, batch):
        mean = (batch.visual_tokens * batch.visual_mask[:, :, None]).sum(1) / batch.visual_mask.sum(
            1, keepdim=True
        )
        return {
            "predictions": {
                "projected_queries": (mean[:, :4] * self.scalar)[:, None, :].expand(-1, 2, -1),
                "query_mask": torch.ones(1, 2, dtype=torch.bool),
                "input_visual_mean": mean,
                "pooled_query": mean[:, :4],
            }
        }


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=2048)

    def get_base_model(self):
        return self

    def forward(self, inputs_embeds=None, input_ids=None, **kwargs):
        x = inputs_embeds.mean(-1) if inputs_embeds is not None else torch.zeros(1, 3)
        return SimpleNamespace(logits=torch.stack((x, -x), dim=-1))

    def generate(self, inputs):
        for _ in range(3):
            self(inputs_embeds=inputs, use_cache=True)
        return ["apple"]


class Model(nn.Module):
    _prepare_visual_queries = QwenVisionLanguageBridge._prepare_visual_queries
    _prepare_visual_prefix = QwenVisionLanguageBridge._prepare_visual_prefix
    without_visual_prefix = QwenVisionLanguageBridge.without_visual_prefix

    def __init__(self):
        super().__init__()
        self.stage2_model = Stage()
        self.language_model = LM()
        self.visual_to_language = nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 2048))
        self.predicted_concept_residual = self.predicted_concept_prefix = (
            self.cached_visual_prefix_residual
        ) = None
        self._suppress_visual_prefix = False
        self.use_vision_boundaries = False
        self.auxiliary_weight = 0.0
        self.max_answer_tokens = 256
        self.max_sequence_tokens = 1024
        self.tokenizer = SimpleNamespace(eos_token_id=1)

        @contextmanager
        def route(*a, **k):
            yield

        self.moe_controller = SimpleNamespace(
            route=route,
            router_locked=False,
            layers=[
                SimpleNamespace(config=RouterConfig(), router=SimpleNamespace(active_noise=0.0))
            ],
        )

    def _decoder_visual_summary(self, *a):
        return None

    def _decoder_expert_features(self, *a):
        return None

    def _language_inputs(self, visual, mask, questions, answers):
        inputs = (
            visual.mean(1)[:, None, :].expand(1, 3, 2048)
            if visual.shape[1]
            else torch.zeros(1, 3, 2048)
        )
        return (
            inputs,
            torch.ones(1, 3, dtype=torch.long),
            torch.tensor([[-100, 0, 1]]) if answers else None,
        )

    def generate(self, batch, **kwargs):
        predictions = self.stage2_model(batch.stage2)["predictions"]
        visual, mask = self._prepare_visual_prefix(predictions)
        inputs, _, _ = self._language_inputs(visual, mask, batch.questions, None)
        return self.language_model.generate(inputs)


def test_cpu_complete_training_generation_and_audit(tmp_path, monkeypatch):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _run(tmp_path, monkeypatch)
    finally:
        torch.set_num_threads(old_threads)


def _run(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "feature_fixture", Path(__file__).with_name("test_audit_agrimoe_visual_features_v1.py")
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    pack = fixture.synthetic_pack()
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(p, "ROOT", root)
    monkeypatch.setattr(p.shared, "ROOT", root)
    cfg = p.shared.read(
        Path(__file__).resolve().parents[1]
        / "configs/development/agrimoe_mean_residual_20261020_v1.json"
    )
    cfg.update(
        execution_enabled=True,
        approved_by_user=True,
        authorization_reference="synthetic test only",
        source_tree_sha256="a" * 64,
    )
    config = root / "config.json"
    p.write(config, cfg)
    sha = p.digest(config)
    ctrl = root.parent / "autoresearch"
    (ctrl / "plans").mkdir(parents=True)
    plan = (root / cfg["controller_plan"]).resolve()
    p.write(
        plan,
        {
            "execution_enabled": True,
            "approved_by_user": True,
            "experiment_id": cfg["experiment_id"],
            "runtime_registration_sha256": sha,
            "budget": p.BUDGET,
            "scope": p.SCOPE,
        },
    )
    cp = ctrl / "plans/research_campaign_20261020_v1.json"
    p.write(
        cp,
        {
            "execution_enabled": True,
            "approved_trial_ids": [cfg["experiment_id"]],
            "approved_gpu_uuids": [cfg["resource"]["gpu_uuid"]],
            "proposed_resource_envelope": p.shared.ENVELOPE,
            "data_scope": {"sealed_test_native_access": False},
        },
    )
    p.write(ctrl / "workflow.json", {"approved_run_plans": [str(plan.relative_to(ctrl))]})
    paths = {k: root / (k + ".synthetic") for k in cfg["bindings"]}
    p.write(
        paths["source_config"],
        {
            "inputs": {
                k: {"path": "synthetic/" + k, "sha256": "b" * 64}
                for k in ("parent", "vocabulary", "query_config", "moe_config")
            },
            "qwen": {"path": "synthetic-unused", "files": {}},
        },
    )
    selected = {
        "indices": [0, 4, 32, 36],
        "records": [pack["metadata"]["train"][i] for i in (0, 4, 32, 36)],
    }
    p.write(paths["selection"], {"selection": selected})
    model = Model()
    parent = {n: v.clone() for n, v in model.state_dict().items()}
    bridge = list(dict(model.named_parameters()))
    p.write(
        paths["optimizer_audit"], {"trainable_names": {"bridge": bridge, "lora": [], "moe": []}}
    )

    def activate(model, names, initial):
        model.requires_grad_(False)
        for n in bridge:
            dict(model.named_parameters())[n].requires_grad_(True)
        model.eval()
        return list(bridge)

    def collator(samples):
        sample = samples[0]
        stage = SimpleNamespace(
            visual_tokens=sample.stage2.visual_tokens[None],
            visual_mask=torch.ones(1, len(sample.stage2.visual_tokens), dtype=torch.bool),
            task_ids=torch.ones(1, dtype=torch.long),
        )
        return SimpleNamespace(
            stage2=stage,
            questions=(sample.question,),
            to=lambda device: SimpleNamespace(stage2=stage, questions=(sample.question,)),
        )

    from scripts.diagnose_agrimoe_visual_dependence import transform_stage2_sample

    crop = SimpleNamespace(
        base=SimpleNamespace(
            science=SimpleNamespace(sample_id=lambda s: s.stage2.sample_id),
            blind=lambda samples: samples,
            token_contract=lambda *a: {},
            transform_stage2_sample=transform_stage2_sample,
        ),
        shared=SimpleNamespace(build=lambda *a: (model, None, collator)),
        disable_language_checkpointing=lambda *a: None,
        mode_guard=lambda *a: None,
        activate_bridge=activate,
    )

    def sentinel(model, collator, views, answers, contracts, crop, blind, count):
        for _ in range(2):
            stage = SimpleNamespace(
                visual_tokens=torch.ones(1, 2, 256),
                visual_mask=torch.ones(1, 2, dtype=torch.bool),
                task_ids=torch.ones(1, dtype=torch.long),
            )
            model.stage2_model(stage)
            for _ in range(2):
                model.language_model(inputs_embeds=torch.ones(1, 3, 2048), use_cache=False)
        from scripts import agrimoe_prefix_probe_protocol_v1 as shared

        ce = 6.800053358078003 if model._suppress_visual_prefix else shared.PARENT_REPLAY_CE[views]
        return torch.tensor([[ce, 5.0], [5.0, ce]])

    pair = SimpleNamespace(
        PAIRS=((0, 1), (2, 3)),
        pair_views=lambda crop, samples, subset, condition: condition,
        matrix_forward=sentinel,
    )
    modules = {
        paths["pair_code"]: pair,
        paths["crop_code"]: crop,
        paths["blind_code"]: SimpleNamespace(assert_label_blind=lambda *a: None),
    }
    aliases = {v["path"]: paths[k] for k, v in cfg["bindings"].items()}
    monkeypatch.setattr(runner.legacy, "checked", lambda spec: aliases.get(spec["path"], root))
    monkeypatch.setattr(runner.legacy, "load_module", lambda name, path: modules[path])
    monkeypatch.setattr(runner.legacy, "tree_digest", lambda: cfg["source_tree_sha256"])
    original_load = torch.load

    def load(path, **kwargs):
        if path == paths["train_pack"]:
            return pack
        assert path == paths["parent"]
        return {"trainable_model": parent}

    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: nullcontext())
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a: SimpleNamespace(uuid=cfg["resource"]["gpu_uuid"], total_memory=48 * 1024**3),
    )
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr("scripts.run_agrimoe_track_b.seed_everything", lambda *a: None)
    monkeypatch.setattr(
        "scripts.tune_agrimoe_regularizer_lifecycle_v1.check_gpu_resource", lambda *a: None
    )
    out = p.validate(cfg, True)
    # Exercise the real launcher-generated provenance; do not handwrite field names.
    monkeypatch.setattr(runner, "_clean_git", lambda *args: None)
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: "1" * 40)

    class InlineWorker:
        pid = 424242

        def wait(self, **kwargs):
            return 0

        def poll(self):
            return 0

    def launch(command, **kwargs):
        assert kwargs["start_new_session"] and kwargs["pass_fds"]
        with monkeypatch.context() as child:
            for key, value in kwargs["env"].items():
                child.setenv(key, value)
            runner.worker(cfg, config)
        return InlineWorker()

    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    runner.run(cfg, config, cfg["resource"]["gpu_uuid"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch, "load", original_load)
    torch.save(pack, paths["train_pack"])
    torch.save({"trainable_model": parent}, paths["parent"])
    auditor.audit(cfg, sha)
    report = p.read(out / "completion_audit.json")
    assert report["status"] == "CPU_AUDIT_PASS" and report["gpu_replayed"] is False
    actual = p.read(out / "actual_budget.json")
    assert actual["stage2_sample_forwards"] == 388 and actual["teacher_lm_sample_forwards"] == 296
    assert actual["generation_requests"] == 112 and actual["generation_lm_sample_forwards"] == 336
    assert actual["optimizer_updates"] == 32 and actual["backward_calls"] == 128
