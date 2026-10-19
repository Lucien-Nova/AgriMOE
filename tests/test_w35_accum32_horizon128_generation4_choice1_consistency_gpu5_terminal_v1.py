import copy
import json

import pytest
import torch

from scripts import (
    audit_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_terminal_v1 as audit,
)


def consistency_fields(mode):
    value = 0.25 if mode in ("generation", "choice") else 0.0
    weight = audit.CONSISTENCY_WEIGHTS.get(mode, 0.0)
    contribution = weight * value
    return {
        "parent_token_kl": value,
        "parent_consistency_weight": weight,
        "parent_consistency_contribution": contribution,
        "parent_consistency_enabled_modes": ["choice", "generation"],
        "parent_consistency_weights": dict(audit.CONSISTENCY_WEIGHTS),
        "optimized_total_before_consistency": 1.0 - contribution,
    }


def test_process_identity_requires_pid_start_pair(tmp_path):
    proc = tmp_path / "proc"
    target = proc / "123"
    target.mkdir(parents=True)
    # state S plus fields through starttime (field22, tail index19).
    target.joinpath("stat").write_text("123 (worker name) S " + " ".join(["0"] * 18 + ["777"]))
    assert audit.process_running(123, "777", proc)
    assert not audit.process_running(123, "778", proc)
    assert not audit.process_running(124, "777", proc)


def test_wait_refuses_terminal_reads_while_runner_is_live():
    launch = {"queue": {"pid": 12, "start_ticks": "34"}}
    with pytest.raises(RuntimeError, match="active"):
        audit.wait_for_exit(launch, False, running=lambda *args: True)


@pytest.mark.parametrize("payload", ['{"x":1,"x":2}', '{"x":NaN}'])
def test_json_rejects_duplicates_and_nonfinite(payload):
    with pytest.raises(ValueError):
        audit.decode_json(payload)


def ce_report(value=0.5, count=3):
    rows = [
        {
            "sample_id": str(index),
            "dataset": "fixture",
            "task_category": "task",
            "answer_mode": "generation",
            **dict.fromkeys(audit.CE_KEYS, value),
        }
        for index in range(count)
    ]
    means = dict.fromkeys(audit.CE_KEYS, value)
    return {
        "count": count,
        "rows": rows,
        "means": means,
        "by_task_mode": {"fixture::task::generation": means.copy()},
    }


def test_ce_report_recomputes_rows_groups_and_identity():
    report = ce_report()
    identity = audit.ce_report(report, expected_count=3)
    assert [item["sample_id"] for item in identity] == ["0", "1", "2"]
    changed = copy.deepcopy(report)
    changed["means"]["gold_ce"] += 0.1
    with pytest.raises(ValueError, match="Numeric mismatch"):
        audit.ce_report(changed, expected_count=3)


def test_checkpoint_state_digest_is_order_independent_and_value_sensitive():
    left = {"b": torch.tensor([2.0]), "a": torch.tensor([1.0])}
    right = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
    assert audit.state_digest(left) == audit.state_digest(right)
    right["a"].add_(1)
    assert audit.state_digest(left) != audit.state_digest(right)


def test_training_row_requires_32_exact_order_and_no_paired_comparison():
    roles = list(audit.ROLES)
    coefficient = 1 / (5**0.5 + 1e-6)
    samples = [
        {"sample_id": str(index), "optimized_total": 1.0, "used_candidate_ranking": False}
        for index in range(32)
    ]
    row = {
        "step": 1,
        "learning_rates": dict.fromkeys(roles, 1e-6),
        "paired_update_cosine_at_registered_steps": None,
        "samples": samples,
        "optimized_mean_loss": 1.0,
        "role_gradient_norms_before_clip": dict.fromkeys(roles, 1.0),
        "total_grad_norm_before_clip": 5**0.5,
        "clip_applied": True,
        "clipping_audit": {
            "arm": audit.ARM,
            "global_budget": 1.0,
            "before": dict.fromkeys(roles, 1.0),
            "after": dict.fromkeys(roles, coefficient),
            "caps": dict.fromkeys(roles, None),
            "coefficients": dict.fromkeys(roles, coefficient),
            "missing_grad_tensors": dict.fromkeys(roles, 0),
            "zero_grad_tensors": dict.fromkeys(roles, 0),
            "total_after": coefficient * 5**0.5,
            "any_clipped": True,
        },
        "actual_parameter_update": {
            role: {"delta_l2": 0.1, "parameter_l2_before": 1.0, "relative_delta": 0.1}
            for role in roles
        },
        "adam_moments": {
            role: {"steps": [1], "state_parameter_count": 1} for role in roles
        },
    }
    rows = []
    ids = []
    modes = ("generation", "choice", "short", "numeric", "numeric_range")
    for step in range(1, 5):
        current = copy.deepcopy(row)
        current["step"] = step
        current["adam_moments"] = {
            role: {"steps": [step], "state_parameter_count": 1} for role in roles
        }
        offset = (step - 1) * 32
        current["samples"] = [
            {
                "sample_id": str(offset + index),
                "answer_mode": modes[index % len(modes)],
                "source_mode_weight": audit.SOURCE_MODE_WEIGHTS[
                    modes[index % len(modes)]
                ],
                "mode_weight": audit.MODE_WEIGHTS[modes[index % len(modes)]],
                "optimized_total": 1.0,
                "used_candidate_ranking": False,
                **consistency_fields(modes[index % len(modes)]),
            }
            for index in range(32)
        ]
        ids.extend(item["sample_id"] for item in current["samples"])
        rows.append(current)
    phase = {"trainable_parameters": dict.fromkeys(roles, 10)}
    result = audit.validate_training_rows(
        rows, {"ordered_sample_ids": ids}, phase, dict.fromkeys(roles, 1e-6)
    )
    assert result == {"clipped_updates": 4, "candidate_score_calls": 0}
    rows[0]["samples"].reverse()
    with pytest.raises(ValueError, match="Micro order"):
        audit.validate_training_rows(
            rows, {"ordered_sample_ids": ids}, phase, dict.fromkeys(roles, 1e-6)
        )



def test_training_row_rejects_source_or_treatment_weight_drift():
    roles = list(audit.ROLES)
    coefficient = 1 / (5**0.5 + 1e-6)
    ids = []
    rows = []
    for step in range(1, 5):
        step_samples = []
        for index in range(32):
            sample_id = str((step - 1) * 32 + index)
            ids.append(sample_id)
            step_samples.append({
                "sample_id": sample_id,
                "answer_mode": "generation",
                "source_mode_weight": 1.0,
                "mode_weight": 1.5,
                "optimized_total": 1.0,
                "used_candidate_ranking": False,
                **consistency_fields("generation"),
            })
        rows.append({
            "step": step,
            "learning_rates": dict.fromkeys(roles, 1e-6),
            "paired_update_cosine_at_registered_steps": None,
            "samples": step_samples,
            "optimized_mean_loss": 1.0,
            "role_gradient_norms_before_clip": dict.fromkeys(roles, 1.0),
            "total_grad_norm_before_clip": 5**0.5,
            "clip_applied": True,
            "clipping_audit": {
                "arm": audit.ARM, "global_budget": 1.0,
                "before": dict.fromkeys(roles, 1.0),
                "after": dict.fromkeys(roles, coefficient),
                "caps": dict.fromkeys(roles, None),
                "coefficients": dict.fromkeys(roles, coefficient),
                "missing_grad_tensors": dict.fromkeys(roles, 0),
                "zero_grad_tensors": dict.fromkeys(roles, 0),
                "total_after": coefficient * 5**0.5, "any_clipped": True,
            },
            "actual_parameter_update": {
                role: {"delta_l2": 0.1, "parameter_l2_before": 1.0, "relative_delta": 0.1}
                for role in roles
            },
            "adam_moments": {
                role: {"steps": [step], "state_parameter_count": 1} for role in roles
            },
        })
    phase = {"trainable_parameters": dict.fromkeys(roles, 10)}
    rows[0]["samples"][0]["mode_weight"] = 1.0
    with pytest.raises(ValueError, match="Treatment mode weight"):
        audit.validate_training_rows(
            rows, {"ordered_sample_ids": ids}, phase, dict.fromkeys(roles, 1e-6)
        )


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("parent_consistency_weight", 1.0, "Parent consistency weight"),
        (
            "parent_consistency_weights",
            {"generation": 1.0, "choice": 1.0},
            "Parent consistency weight map",
        ),
        ("parent_consistency_contribution", 0.25, "Consistency objective"),
    ],
)
def test_training_row_rejects_generation_consistency_drift(field, value, message):
    roles = list(audit.ROLES)
    coefficient = 1 / (5**0.5 + 1e-6)
    ids = [str(index) for index in range(128)]
    rows = []
    for step in range(1, 5):
        samples = [
            {
                "sample_id": ids[(step - 1) * 32 + index],
                "answer_mode": "generation",
                "source_mode_weight": 1.0,
                "mode_weight": 1.5,
                "optimized_total": 1.0,
                "used_candidate_ranking": False,
                **consistency_fields("generation"),
            }
            for index in range(32)
        ]
        rows.append(
            {
                "step": step,
                "learning_rates": dict.fromkeys(roles, 1e-6),
                "paired_update_cosine_at_registered_steps": None,
                "samples": samples,
                "optimized_mean_loss": 1.0,
                "role_gradient_norms_before_clip": dict.fromkeys(roles, 1.0),
                "total_grad_norm_before_clip": 5**0.5,
                "clip_applied": True,
                "clipping_audit": {
                    "arm": audit.ARM,
                    "global_budget": 1.0,
                    "before": dict.fromkeys(roles, 1.0),
                    "after": dict.fromkeys(roles, coefficient),
                    "caps": dict.fromkeys(roles, None),
                    "coefficients": dict.fromkeys(roles, coefficient),
                    "missing_grad_tensors": dict.fromkeys(roles, 0),
                    "zero_grad_tensors": dict.fromkeys(roles, 0),
                    "total_after": coefficient * 5**0.5,
                    "any_clipped": True,
                },
                "actual_parameter_update": {
                    role: {
                        "delta_l2": 0.1,
                        "parameter_l2_before": 1.0,
                        "relative_delta": 0.1,
                    }
                    for role in roles
                },
                "adam_moments": {
                    role: {"steps": [step], "state_parameter_count": 1}
                    for role in roles
                },
            }
        )
    rows[0]["samples"][0][field] = value
    with pytest.raises(ValueError, match=message):
        audit.validate_training_rows(
            rows,
            {"ordered_sample_ids": ids},
            {"trainable_parameters": dict.fromkeys(roles, 10)},
            dict.fromkeys(roles, 1e-6),
        )


def test_publish_is_fresh_and_hashes_outputs(tmp_path):
    output = tmp_path / "audit"
    inputs = audit.Inputs()
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"x": 1}))
    inputs.read(source)
    audit.publish(
        output,
        {"status": "PASS", "best_step": 0, "best_exposures": 0, "terminal_ce_candidate": None},
        {"cases": []},
        inputs,
    )
    completion = json.loads((output / "completion.json").read_text())
    assert completion["audit_sha256"] == audit.file_digest(output / "audit.json")
    with pytest.raises(FileExistsError):
        audit.publish(
        output,
        {"status": "PASS", "best_step": 0, "best_exposures": 0, "terminal_ce_candidate": None},
        {"cases": []},
        inputs,
    )
