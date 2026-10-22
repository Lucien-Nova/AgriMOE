from types import SimpleNamespace
import pytest
import torch
from scripts import audit_agrimoe_grounded_lora_v1 as audit
from scripts import train_agrimoe_grounded_lora_v1 as runner
from scripts.train_agrimoe_mean_residual_v1 import Requests
from test_decoder_lora_v1 import Model


@pytest.mark.parametrize("seed", [20261024, 20261025, 20261026])
def test_full_cpu_audit_with_real_optimizer_reports_and_tamper(
    tmp_path, monkeypatch, seed
):
    from scripts import agrimoe_campaign_20261022_v2 as campaign
    from scripts import agrimoe_grounded_lora_protocol_v1 as p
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
        "training": {"seed": seed},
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
    torch.save({"trainable_model": parent}, paths["parent"])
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
    pack["metadata"]["train"] = [{"sample_id": str(i), "source": "cddm", "entity": str(i % 4), "visual_sha256": "a" * 64} for i in range(64)]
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
    receipts = {k: [] for k in ("control", "candidate", "candidate_wrong")}
    visuals = {k: [] for k in receipts}
    contrast = []
    from scripts.agrimoe_grounded_lora_order_v1 import donor_indices
    donors = donor_indices(pack["metadata"]["train"])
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

            def batches(i, condition):
                donor = i if condition == "correct" else donors[i]
                receipt = {"sample_id": str(i), "condition": condition,
                           "donor_sample_id": str(donor), "visual_sha256": "a" * 64}
                return SimpleNamespace(
                    stage2=SimpleNamespace(
                        value=torch.ones(1, 3, 4),
                        task_ids=torch.ones(1, dtype=torch.long),
                        sample_ids=(str(i),),
                    ),
                    questions=("q",),
                    answers=("a",),
                ), receipt

            with Requests(model) as observed:
                reports[arm], states = runner.train_arm(
                    model,
                    active,
                    batches,
                    observed,
                    arm,
                    device="cpu",
                    expected_answers=["a"] * 64,
                    receipts=receipts,
                    contrast_reports=contrast,
                    visual_receipts=visuals,
                    shuffle_seed=seed,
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
        for name, value in (
            ("runtime.json", runtime),
            ("request_trace.json", trace),
            ("private_raw_generations.json", raw),
            ("private_references.json", references),
            ("private_step_reports.json", reports),
            ("private_training_target_receipts.json", receipts),
            ("private_train_order.json", runner.training_order(seed)),
            ("private_contrast_reports.json", contrast),
            ("private_visual_receipts.json", visuals),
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


def test_shuffle_contract_and_target_tampering():
    from scripts.agrimoe_grounded_lora_order_v1 import training_order, audit_targets

    a, b = training_order(20261024), training_order(20261025)
    assert a == training_order(20261024) and a != b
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
    audit_targets({"control": rows, "candidate": rows, "candidate_wrong": rows}, a, pack, tok, 20261024)
    with pytest.raises(ValueError, match="order"):
        audit_targets({"control": rows, "candidate": rows, "candidate_wrong": rows}, b, pack, tok, 20261024)
    with pytest.raises(ValueError, match="original targets"):
        audit_targets(
            {"control": rows, "candidate": rows[::-1], "candidate_wrong": rows}, a, pack, tok, 20261024
        )
    with pytest.raises(ValueError, match="Seed"):
        training_order(0)


def test_registered_replication_identity_and_seed_binding():
    from scripts import agrimoe_grounded_lora_protocol_v1 as p

    for seed in (20261024, 20261025, 20261026):
        f = (
            p.shared.ROOT
            / f"configs/development/agrimoe_grounded_lora_20261022_seed{seed}_v1.json"
        )
        c = p.shared.read(f)
        p.validate(c, True)
        c["training"] = {**c["training"], "seed": seed + 5}
        with pytest.raises(ValueError, match="Fixed protocol"):
            p.validate(c, True)


def test_contrast_gradient_direction_and_stability():
    a = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)
    loss = runner.contrast_loss(a, b)
    loss.backward()
    assert a.grad > 1 and b.grad < 0
    assert torch.isfinite(runner.contrast_loss(torch.tensor(10000.), torch.tensor(0.)))


def test_eight_slots_failures_charged_no_retry(tmp_path, monkeypatch):
    from scripts import agrimoe_campaign_20261022_v2 as c
    monkeypatch.setattr(c, "ROOT", tmp_path)
    for i in range(8):
        if i == 1:
            with pytest.raises(RuntimeError):
                with c.reserve({"experiment_id": f"agrimoe_trial_{i}"}, "a" * 64):
                    raise RuntimeError("synthetic")
        else:
            with c.reserve({"experiment_id": f"agrimoe_trial_{i}"}, "a" * 64) as lease:
                assert len(lease["fds"]) == 4
    with pytest.raises(ValueError, match="exhausted"):
        with c.reserve({"experiment_id": "agrimoe_ninth"}, "a" * 64):
            pass
    assert not c.read(c.folder() / "agrimoe_trial_1.completion.json")["launcher_succeeded"]


def test_visual_audit_rejects_donor_change():
    from scripts.agrimoe_grounded_lora_order_v1 import donor_indices, audit_visuals
    meta = [{"sample_id": str(i), "source": "cddm", "entity": str(i % 4),
             "visual_sha256": "a" * 64} for i in range(64)]
    donors = donor_indices(meta)
    order = runner.training_order(20261024)
    rows = {}
    for arm in ("control", "candidate", "candidate_wrong"):
        condition = "wrong_visual" if arm == "candidate_wrong" else "correct"
        rows[arm] = [{"sample_id": str(i), "condition": condition,
                      "donor_sample_id": str(donors[i] if arm == "candidate_wrong" else i),
                      "visual_sha256": "a" * 64} for i in order]
    audit_visuals(rows, order, meta)
    rows["candidate_wrong"][0]["donor_sample_id"] = rows["candidate_wrong"][0]["sample_id"]
    with pytest.raises(ValueError, match="identity"):
        audit_visuals(rows, order, meta)


def test_actual_collation_preserves_original_supervision_and_changes_only_visual():
    from dataclasses import replace
    from test_training_targets_v1 import fixture
    from scripts.agrimoe_grounded_lora_order_v1 import collate_condition, donor_indices
    from scripts.diagnose_agrimoe_visual_dependence import transform_stage2_sample

    sample, collator = fixture()
    pack = {
        'train': [replace(sample, stage2=replace(sample.stage2, sample_id=str(i),
                     visual_tokens=torch.full_like(sample.stage2.visual_tokens, i + 1)))
                  for i in range(64)],
        'metadata': {'train': [{'sample_id': str(i), 'source': 'cddm',
                               'entity': str(i % 4), 'visual_sha256': 'a' * 64}
                              for i in range(64)]},
    }
    donors = donor_indices(pack['metadata']['train'])
    correct, _ = collate_condition(pack, 0, 'correct', donors, collator,
                                   transform_stage2_sample)
    wrong, receipt = collate_condition(pack, 0, 'wrong_visual', donors, collator,
                                       transform_stage2_sample)
    assert correct.answers == wrong.answers == (sample.answer,)
    assert correct.questions == wrong.questions
    assert correct.stage2.sample_ids == wrong.stage2.sample_ids == ('0',)
    assert not wrong.stage2.concept_mask.any()
    assert not torch.equal(correct.stage2.visual_tokens, wrong.stage2.visual_tokens)
    assert receipt['donor_sample_id'] == str(donors[0])

    def corrupt(samples):
        b = collator(samples)
        return replace(b, stage2=replace(b.stage2, visual_tokens=b.stage2.visual_tokens * 0))

    with pytest.raises(ValueError, match='Collated visual'):
        collate_condition(pack, 0, 'wrong_visual', donors, corrupt,
                          transform_stage2_sample)
