from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> dict[str, str]:
    path.write_text(json.dumps(payload))
    return {"path": str(path), "sha256": _sha(path)}


def _training_result(
    *, checkpoint: Path, status: str, format_version: int, v3: bool
) -> dict[str, object]:
    checks = {"base_gate": True}
    result: dict[str, object] = {
        "format_version": format_version,
        "status": status,
        "mode": "development",
        "checks": checks,
        "reports": [
            {
                "phase_audit": {"roles": ["router"]},
                "mean_losses": {"moe_loss": 0.02 if v3 else 0.0},
            }
        ],
        "policy_audit": {
            "formal_test_forwards": 0,
            "retained_or_test_forwards": 0,
        },
        "checkpoint": {"path": str(checkpoint.resolve()), "sha256": _sha(checkpoint)},
    }
    if v3:
        checks.update(
            {
                "router_phase_moe_auxiliary_finite": True,
                "router_phase_moe_auxiliary_nonzero": True,
            }
        )
        result["moe_auxiliary_audit"] = {"finite": True, "nonzero": True}
    return result


def _complete_protocol(tmp_path: Path) -> tuple[Path, Path]:
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent")
    training_input = tmp_path / "input.json"
    training_input.write_text("{}")
    resolved = tmp_path / "resolved.json"
    resolved.write_text("{}")
    v2_checkpoint = tmp_path / "v2.pt"
    v2_checkpoint.write_bytes(b"v2")
    v3_checkpoint = tmp_path / "v3.pt"
    v3_checkpoint.write_bytes(b"v3")
    frozen_training = {
        "seed": 1,
        "phases": [
            {
                "name": "phase",
                "train_roles": ["bridge"],
                "top_decoder_layer_count": 0,
            }
        ],
    }
    base_training_protocol = {
        "data_boundary": {
            "allowed_partitions": ["train", "development"],
            "test_forwards": 0,
            "parameter_or_prompt_selection_from_test": False,
        },
        "parents": {"parent": {"path": str(parent), "sha256": _sha(parent)}},
        "training_inputs": {
            "input": {"path": str(training_input), "sha256": _sha(training_input)}
        },
        "training": frozen_training,
    }
    v2_protocol = _write_json(
        tmp_path / "v2_protocol.json",
        {
            **base_training_protocol,
            "status": "W24_V2_IO_BOUNDED_PROGRESSIVE_UNFREEZE_PREREGISTERED",
        },
    )
    v3_protocol = _write_json(
        tmp_path / "v3_protocol.json",
        {
            **base_training_protocol,
            "status": "W24_V3_CONTEXT_SAFE_MOE_AUXILIARY_PREREGISTERED",
        },
    )
    v2_result = _write_json(
        tmp_path / "v2_result.json",
        _training_result(
            checkpoint=v2_checkpoint,
            status="W24_V2_DEVELOPMENT_COMPLETED",
            format_version=2,
            v3=False,
        ),
    )
    v3_result = _write_json(
        tmp_path / "v3_result.json",
        _training_result(
            checkpoint=v3_checkpoint,
            status="W24_V3_DEVELOPMENT_COMPLETED",
            format_version=3,
            v3=True,
        ),
    )
    output = tmp_path / "result.json"
    progress = {
        label: str(output.parent / f"{output.stem}.{label}.progress.pt")
        for label in tri.PROGRESS_LABELS
    }
    protocol = {
        "status": tri.EXPECTED_STATUS,
        "data_boundary": {
            "allowed_partitions": ["development"],
            "test_forwards": 0,
            "parameter_updates": 0,
            "parameter_or_prompt_selection_from_test": False,
        },
        "execution": {
            "output": str(output),
            "progress": progress,
            "checkpoint_interval_batches": 25,
        },
        "shared_artifacts": {
            "resolved_index": {"path": str(resolved), "sha256": _sha(resolved)}
        },
        "implementation_sha256": {},
        "runs": {
            "diagnostic_v2": {
                "role": "auxiliary_zero_diagnostic_ablation",
                "training_protocol": v2_protocol,
                "training_result": v2_result,
                "checkpoint": {"path": str(v2_checkpoint), "sha256": _sha(v2_checkpoint)},
            },
            "context_safe_v3": {
                "role": "paper_candidate",
                "training_protocol": v3_protocol,
                "training_result": v3_result,
                "checkpoint": {"path": str(v3_checkpoint), "sha256": _sha(v3_checkpoint)},
            },
        },
    }
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    return protocol_path, output


def test_protocol_accepts_only_identical_non_test_v2_v3_contracts(tmp_path: Path) -> None:
    protocol_path, output = _complete_protocol(tmp_path)

    protocol, audit, training_protocols, results = tri.load_protocol(
        SimpleNamespace(
            protocol=protocol_path,
            protocol_sha256=_sha(protocol_path),
            output=output,
        )
    )

    assert protocol["status"] == tri.EXPECTED_STATUS
    assert set(audit["runs"]) == {"diagnostic_v2", "context_safe_v3"}
    assert set(audit["progress_paths"]) == set(tri.PROGRESS_LABELS)
    assert training_protocols["diagnostic_v2"]["training"] == training_protocols[
        "context_safe_v3"
    ]["training"]
    assert results["context_safe_v3"]["moe_auxiliary_audit"]["nonzero"] is True


def test_protocol_rejects_test_forward_before_loading_artifacts(tmp_path: Path) -> None:
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(
        json.dumps(
            {
                "status": tri.EXPECTED_STATUS,
                "data_boundary": {
                    "allowed_partitions": ["development"],
                    "test_forwards": 1,
                    "parameter_updates": 0,
                    "parameter_or_prompt_selection_from_test": False,
                },
            }
        )
    )

    with pytest.raises(ValueError, match="zero Test forwards"):
        tri.load_protocol(
            SimpleNamespace(
                protocol=protocol_path,
                protocol_sha256=_sha(protocol_path),
                output=tmp_path / "result.json",
            )
        )


def test_v2_result_must_remain_the_auxiliary_zero_ablation(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    result = _training_result(
        checkpoint=checkpoint,
        status="W24_V2_DEVELOPMENT_COMPLETED",
        format_version=2,
        v3=False,
    )
    result["reports"][0]["mean_losses"]["moe_loss"] = 0.1  # type: ignore[index]

    with pytest.raises(ValueError, match="auxiliary-zero"):
        tri._validate_result("diagnostic_v2", tri.EXPECTED_RUNS["diagnostic_v2"], result)


def test_v3_result_requires_context_safe_auxiliary_evidence(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    result = _training_result(
        checkpoint=checkpoint,
        status="W24_V3_DEVELOPMENT_COMPLETED",
        format_version=3,
        v3=True,
    )
    result["moe_auxiliary_audit"] = {"finite": True, "nonzero": False}

    with pytest.raises(ValueError, match="non-zero auxiliary"):
        tri._validate_result("context_safe_v3", tri.EXPECTED_RUNS["context_safe_v3"], result)


def test_rows_must_share_sample_and_prompt_contract() -> None:
    reference = [
        {
            "sample_id": "one",
            "dataset": "D",
            "task_category": "task",
            "task_id": 1,
            "answer_mode": "choice",
            "reference": "A",
            "options": ["first", "second"],
            "valid_letters": ["A", "B"],
            "prompt_sha256": "frozen",
            "max_new_tokens": 4,
            "prediction": "A",
        }
    ]
    changed = [{**reference[0], "prediction": "B", "prompt_sha256": "changed"}]

    with pytest.raises(ValueError, match="prompt/scorer contract differs"):
        tri.assert_aligned_rows({"parent": reference, "context_safe_v3": changed})


def test_answer_evaluation_resume_requires_aligned_rows_and_routing() -> None:
    identity = {"sample_count": 2}
    state = {
        "format_version": 1,
        "identity": identity,
        "next_sequence_index": 2,
        "rows": {"0": {"prediction": "A"}, "1": {"prediction": "B"}},
        "per_sample_loads": [torch.ones(2, 4)],
        "task_ids": [torch.ones(2, dtype=torch.long)],
        "modality_ids": [torch.ones(2, dtype=torch.long)],
    }

    tri.validate_answer_evaluation_state(state, identity)

    state["rows"].pop("1")
    with pytest.raises(ValueError, match="prediction rows are misaligned"):
        tri.validate_answer_evaluation_state(state, identity)


def test_checkpoint_loader_requires_exact_registered_tensor_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = torch.nn.Linear(2, 2, bias=False)
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "format_version": 2,
            "protocol_sha256": "protocol",
            "model_state": {"weight": torch.ones(2, 2)},
        },
        checkpoint_path,
    )
    monkeypatch.setattr(tri, "expected_checkpoint_keys", lambda *_: {"weight"})

    audit = tri.load_frozen_checkpoint(
        model,
        label="candidate",
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=_sha(checkpoint_path),
        training_protocol_sha256="protocol",
        training_protocol={},
    )

    assert audit["tensor_count"] == 1
    assert audit["parameter_count"] == 4
    assert torch.equal(model.weight, torch.ones(2, 2))


def test_expected_checkpoint_keys_expands_raw_training_phases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _LanguageModel:
        @staticmethod
        def get_base_model() -> SimpleNamespace:
            return SimpleNamespace(model=SimpleNamespace(layers=[object()] * 36))

    class _Model:
        language_model = _LanguageModel()

        @staticmethod
        def state_dict() -> dict[str, torch.Tensor]:
            return {"candidate": torch.ones(1)}

    protocol = {
        "training": {
            "phases": [
                {
                    "name": "phase",
                    "epochs": 1,
                    "epoch_size": 16,
                    "micro_batch_size": 4,
                    "accumulation_steps": 4,
                    "checkpoint_interval": 25,
                    "train_roles": ["bridge"],
                    "top_decoder_layer_count": 0,
                }
            ]
        }
    }
    monkeypatch.setattr(tri.v1, "parameter_role", lambda *_args, **_kwargs: "bridge")

    assert tri.expected_checkpoint_keys(_Model(), protocol) == {"candidate"}
