from types import SimpleNamespace
import pytest
import torch
from scripts import audit_agrimoe_target_contract_v2 as audit
from scripts import train_agrimoe_target_contract_v2 as runner
from scripts.train_agrimoe_mean_residual_v1 import Requests
from test_decoder_lora_v1 import Model


def test_full_cpu_audit_with_real_optimizer_reports_and_tamper(tmp_path, monkeypatch):
    from scripts import agrimoe_campaign_20261024_v6 as campaign
    from scripts import agrimoe_target_contract_protocol_v2 as p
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
    pack["metadata"]["train"] = [{"sample_id": str(i)} for i in range(64)]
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
        "optimizer_updates": 32,
        "backward_calls": 128,
        "arms": {},
    }
    reports = {}
    receipts = {}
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
                        sample_ids=(str(i),),
                    ),
                    questions=("q",),
                    answers=("a",),
                )

            receipts[arm] = []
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


def test_envelope_cap_and_locks(tmp_path, monkeypatch):
    from scripts import agrimoe_campaign_20261024_v6 as c

    monkeypatch.setattr(c, "ROOT", tmp_path)
    for i in range(8):
        with c.reserve(
            {"experiment_id": "agrimoe_synthetic_" + str(i)}, "a" * 64
        ) as lease:
            assert len(lease["fds"]) == 8
            with pytest.raises(RuntimeError, match="lease"):
                with c.reserve({"experiment_id": "agrimoe_collision"}, "a" * 64):
                    pass
    with pytest.raises(ValueError, match="exhausted"):
        with c.reserve({"experiment_id": "agrimoe_ninth"}, "a" * 64):
            pass


def test_first_contract_failure_does_not_refund(tmp_path, monkeypatch):
    from scripts import agrimoe_campaign_20261024_v6 as c

    monkeypatch.setattr(c, "ROOT", tmp_path)
    with pytest.raises(RuntimeError):
        with c.reserve({"experiment_id": "agrimoe_failed"}, "b" * 64):
            raise RuntimeError("synthetic")
    assert len(list(c.folder().glob("*.reservation.json"))) == 1
    receipt = c.read(c.folder() / "agrimoe_failed.completion.json")
    assert (
        receipt["launcher_succeeded"] is False and receipt["reserved_seconds"] == 7200
    )


def test_first_contract_gate(tmp_path, monkeypatch):
    from scripts import agrimoe_campaign_20261024_v6 as c

    monkeypatch.setattr(c, "ROOT", tmp_path)
    campaign = tmp_path / "control/plans/campaign.json"
    campaign.parent.mkdir(parents=True)
    monkeypatch.setattr(c, "CAMPAIGN", campaign)
    configfile = tmp_path / "config.json"
    configfile.write_text("{}")
    plan = campaign.parent / "trial.json"
    c.write(
        plan,
        {
            "execution_enabled": True,
            "runtime_registration_sha256": c.digest(configfile),
            "experiment_id": "agrimoe_second",
        },
    )
    config = {
        "experiment_id": "agrimoe_second",
        "controller_plan": str(plan),
        "resource": {"gpu_uuid": c.GPU0_UUID},
    }
    c.write(
        campaign,
        {
            "execution_enabled": True,
            "resource_envelope": c.ENVELOPE,
            "test_native_access": False,
            "approved_trial_ids": ["agrimoe_second"],
            "approved_gpu_uuids": [c.GPU0_UUID],
            "campaign_id": "research_campaign_20261024_v6",
            "first_trial_id": "agrimoe_first",
            "first_trial_contract_passed": False,
        },
    )
    with pytest.raises(ValueError, match="First contract"):
        c.authorize(config, configfile)


def test_registered_protocol_and_trace():
    from scripts import agrimoe_target_contract_protocol_v2 as p

    config = p.shared.read(
        p.shared.ROOT / "configs/development/agrimoe_target_contract_20261024_v6_1.json"
    )
    p.validate(config, True)
    assert len(audit.expected_trace()) == 240
    assert sum(k == "train" for k, a, c, i in audit.expected_trace()) == 128
    changed = {**config, "training": {**config["training"], "updates_per_arm": 128}}
    with pytest.raises(ValueError, match="Fixed protocol"):
        p.validate(changed)


@pytest.mark.parametrize('case', ['valid', 'device', 'hash', 'sealed', 'closed'])
def test_v6_authorization_bindings(tmp_path, monkeypatch, case):
    from scripts import agrimoe_campaign_20261024_v6 as c

    monkeypatch.setattr(c, 'ROOT', tmp_path)
    campaign = tmp_path / 'controller/plans/campaign.json'
    campaign.parent.mkdir(parents=True)
    monkeypatch.setattr(c, 'CAMPAIGN', campaign)
    registration = tmp_path / 'registration.json'
    registration.write_text('{}')
    plan = campaign.parent / 'trial.json'
    trial = 'agrimoe_first'
    c.write(plan, {
        'execution_enabled': True,
        'runtime_registration_sha256': 'b' * 64 if case == 'hash' else c.digest(registration),
        'experiment_id': trial,
    })
    c.write(campaign, {
        'campaign_id': 'research_campaign_20261024_v6',
        'execution_enabled': case != 'closed',
        'resource_envelope': c.ENVELOPE,
        'test_native_access': case == 'sealed',
        'approved_trial_ids': [trial],
        'first_trial_id': trial,
        'approved_gpu_uuids': [c.GPU0_UUID],
    })
    config = {
        'experiment_id': trial,
        'controller_plan': str(plan),
        'resource': {'gpu_uuid': 'GPU-other' if case == 'device' else c.GPU0_UUID},
    }
    if case == 'valid':
        assert c.authorize(config, registration) == plan
    else:
        with pytest.raises(ValueError):
            c.authorize(config, registration)


def test_duplicate_trial_cannot_refund_or_overwrite(tmp_path, monkeypatch):
    from scripts import agrimoe_campaign_20261024_v6 as c

    monkeypatch.setattr(c, 'ROOT', tmp_path)
    config = {'experiment_id': 'agrimoe_once'}
    with c.reserve(config, 'a' * 64):
        pass
    receipt = c.folder() / 'agrimoe_once.reservation.json'
    original = receipt.read_bytes()
    with pytest.raises(FileExistsError):
        with c.reserve(config, 'b' * 64):
            pass
    assert receipt.read_bytes() == original
