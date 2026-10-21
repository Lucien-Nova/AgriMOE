import pytest
import torch

from scripts import audit_agrimoe_precision_contract_v1 as audit
from scripts import diagnose_agrimoe_precision_contract_v1 as p


def evidence():
    rows = []
    for precision in ("bf16", "fp32"):
        for condition in ("correct", "zero_visual", "wrong_visual"):
            for index in (0, 1, 8, 9):
                raw = [torch.tensor([[0.0, 0.0, 4.0, -2.0]])] * 3
                ids = torch.tensor([[2, 2, 2]])
                scores = []
                for step in range(3):
                    value = raw[step].clone()
                    if step:
                        value[:, 2] /= 1.05
                    if step == 0:
                        value[:, :2] = -torch.inf
                    if step < 2:
                        value[:, 1] = -torch.inf
                    scores.append(value)
                replay = [v + (0.2 if precision == "bf16" else 0) for v in raw]
                rows.append(
                    {
                        "precision": precision,
                        "condition": condition,
                        "position": index,
                        "source": "cddm" if index < 2 else "plantexpertvqa",
                        "generated_ids": ids,
                        "raw": raw,
                        "processed": scores,
                        "replay": replay,
                        "prefix_equal": True,
                        "allowed_first_ids": (2, 3),
                        "eos_id": 1,
                        "counts": {"stage2": 1, "gen_lm": 3, "replay_lm": 3},
                    }
                )
    return rows


def test_precision_criteria_are_not_silently_relaxed():
    result = audit.summarize(evidence())
    assert result["fp32_contract_matches"] is True
    assert result["precisions"]["bf16"]["within_registered_tolerance_steps"] == 0
    assert result["promote"] is False


@pytest.mark.parametrize("fault", ["raw", "mask", "count", "order", "greedy"])
def test_rejections(fault):
    rows = evidence()
    if fault == "raw":
        rows[0]["raw"][0][0, 2] = float("nan")
    elif fault == "mask":
        rows[0]["processed"][0][0, 0] = 0
    elif fault == "count":
        rows[0]["counts"]["stage2"] = 2
    elif fault == "order":
        rows[0]["precision"] = "fp32"
    else:
        rows[0]["generated_ids"][0, 0] = 3
    with pytest.raises(ValueError):
        audit.summarize(rows)


def test_validate_closed_and_changed_protocol():
    from scripts.agrimoe_prefix_probe_protocol_v1 import ROOT, read

    config = read(ROOT / "configs/development/agrimoe_precision_contract_20261021_v1.json")
    p.validate(config)
    config["settings"] = {**config["settings"], "fp32_atol": 1}
    with pytest.raises(ValueError, match="Protocol"):
        p.validate(config)


def test_bounded_launcher_and_full_cpu_audit(tmp_path, monkeypatch):
    from scripts import agrimoe_campaign_20261021_v1 as campaign
    from scripts import diagnose_agrimoe_prefix_ablation_v1 as prefix
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resource

    shared = p.shared
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    monkeypatch.setattr(shared, "ROOT", tmp_path)
    controller = tmp_path / "controller"
    controller.mkdir()
    plan = controller / "plan.json"
    shared.write(plan, {})
    monkeypatch.setattr(campaign, "CAMPAIGN", controller / "campaign.json")
    shared.write(campaign.CAMPAIGN, {})
    monkeypatch.setattr(campaign, "authorize", lambda *a: plan)
    monkeypatch.setattr(prefix, "_clean_git", lambda *a: None)
    monkeypatch.setattr(resource, "check_gpu_resource", lambda *a: None)
    monkeypatch.setattr(shared.legacy, "tree_digest", lambda: "a" * 64)
    monkeypatch.setattr(shared.subprocess, "check_output", lambda *a, **k: "c" * 40)
    out = tmp_path / "outputs/agrimoe_precision_synthetic"
    monkeypatch.setattr(p, "validate", lambda *a: out)
    path = tmp_path / "registration.json"
    config = {
        "experiment_id": "agrimoe_precision_synthetic",
        "source_tree_sha256": "a" * 64,
        "resource": {"gpu_uuid": "synthetic"},
        "bindings": {"source_config": {"path": "source"}},
    }
    shared.write(path, config)
    sha = shared.digest(path)

    class Process:
        returncode = 0

        def __init__(self, command, **kwargs):
            assert command[2] == "scripts.diagnose_agrimoe_precision_contract_v1"
            assert len(kwargs["pass_fds"]) == 2
            assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
            rows = evidence()
            torch.save(rows, out / "private_evidence.pt")
            shared.write(
                out / "runtime.json",
                {
                    "gpu_uuid": "synthetic",
                    "peak_reserved_bytes": 0,
                    "tf32_enabled": False,
                    "optimizer_updates": 0,
                    "backward_calls": 0,
                    "chosen_positions": [0, 1, 8, 9],
                    "precisions": {
                        a: {
                            "state_before": "frozen",
                            "state_after": "frozen",
                            "language_parameter_dtype": "torch.float32",
                        }
                        for a in ("bf16", "fp32")
                    },
                },
            )
            shared.write(
                out / "measurement_seal.json",
                {
                    "sealed_before_analysis": True,
                    "artifacts": {name: shared.digest(out / name) for name in p.SEALED},
                },
            )

        def wait(self, **kwargs):
            return 0

    monkeypatch.setattr(shared.subprocess, "Popen", Process)
    shared.run(
        config, path, "synthetic", "scripts.diagnose_agrimoe_precision_contract_v1", p.validate
    )
    metadata = tmp_path / "generation_config.json"
    shared.write(metadata, {"repetition_penalty": 1.05})
    source = tmp_path / "source.json"
    shared.write(
        source,
        {
            "qwen": {
                "path": str(tmp_path),
                "files": {"generation_config.json": shared.digest(metadata)},
            }
        },
    )
    monkeypatch.setattr(
        shared.legacy, "checked", lambda spec: source if spec["path"] == "source" else metadata
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert audit.audit(config, sha)["status"] == "CPU_AUDIT_PASS"
    with (out / "private_evidence.pt").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="Seal changed"):
        audit.audit(config, sha)
