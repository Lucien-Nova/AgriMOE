"""Synthetic CPU terminal audits; never consume live Train CE or Test artifacts."""

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_w35_summary_lr_terminal_v2.py"
SPEC = importlib.util.spec_from_file_location("terminal_audit_under_test", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
NAMES = (
    "stage2_model.weight",
    "decoder.mlp.base_ffn.specialists.0.adapter.weight",
    "decoder.lora_A.weight",
    "decoder.mlp.task_gate.weight",
    "decoder_visual_summary_adapter.weight",
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def bind(path):
    return dict(path=str(path), sha256=audit.file_digest(path))


def rng():
    return dict(python="a" * 64, numpy="b" * 64, torch_cpu="c" * 64, torch_cuda=["d" * 64])


def ce(value, count=332):
    rows = [
        dict(
            sample_id=f"monitor{i}",
            dataset="fixture",
            task_category="task",
            answer_mode="generation",
            **dict.fromkeys(audit.CE_KEYS, value),
        )
        for i in range(count)
    ]
    means = {k: sum(r[k] for r in rows) / count for k in audit.CE_KEYS}
    return dict(
        count=count,
        rows=rows,
        means=means,
        by_task_mode={"fixture::task::generation": means.copy()},
    )


def params(step, arm):
    scale = 0.001 if arm == audit.ARMS[0] else 0.002
    return {n: torch.tensor([1 + step * scale], dtype=torch.float32) for n in NAMES}


def rates(arm):
    control = {
        "w25_summary_adapter": 2e-5,
        "bridge": 2e-6,
        "residual": 2e-6,
        "lora": 1e-6,
        "expert_adapter": 2e-6,
    }
    return control if arm == audit.ARMS[0] else {**control, "w25_summary_adapter": 2e-6}


def training_row(step, arm, ids):
    before = dict.fromkeys(audit.ROLES, 2.0)
    total = math.sqrt(20)
    cap = None
    coefficient = min(1, 1 / (total + 1e-6))
    after = dict.fromkeys(audit.ROLES, 2 * coefficient)
    old, new = params(step - 1, arm), params(step, arm)
    updates = {}
    for n in NAMES:
        d = float((new[n].double() - old[n].double()).abs().sum())
        p = float(old[n].abs().sum())
        updates[audit.role_of(n)] = dict(delta_l2=d, parameter_l2_before=p, relative_delta=d / p)
    modes = ("generation", "short", "choice", "numeric", "numeric_range")
    return dict(
        step=step,
        learning_rates=rates(arm),
        samples=[
            dict(
                sample_id=ids[i],
                answer_mode=modes[i % 5],
                dataset="fit",
                task_category="task",
                optimized_total=1.0,
                used_candidate_ranking=0,
            )
            for i in range(4 * (step - 1), 4 * step)
        ],
        optimized_mean_loss=1.0,
        rng_before_update=rng(),
        role_gradient_norms_before_clip=before,
        total_grad_norm_before_clip=total,
        clip_applied=True,
        clipping_audit=dict(
            arm=arm,
            global_budget=1.0,
            before=before,
            after=after,
            caps=dict.fromkeys(audit.ROLES, cap),
            coefficients=dict.fromkeys(audit.ROLES, coefficient),
            total_after=math.sqrt(sum(v * v for v in after.values())),
            any_clipped=True,
            missing_grad_tensors=dict.fromkeys(audit.ROLES, 0),
            zero_grad_tensors=dict.fromkeys(audit.ROLES, 0),
        ),
        actual_parameter_update=updates,
        paired_update_cosine_at_registered_steps=(
            dict.fromkeys(audit.ROLES, 1.0)
            if arm == audit.ARMS[1] and step in (1, *audit.BOUNDARIES)
            else None
        ),
        adam_moments={
            r: dict(
                first_moment_l2=0.1,
                second_moment_l2=0.01,
                steps=[step],
                state_parameter_count=1,
                mean_epsilon_fraction_of_denominator=1e-6,
            )
            for r in audit.ROLES
        },
    )


@pytest.fixture
def terminal(tmp_path, monkeypatch):
    source_root = SCRIPT.parents[1]
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "TENSOR_COUNT", 5)
    monkeypatch.setattr(audit, "PARAMETER_COUNT", 5)
    out = tmp_path / audit.TRAIN_OUT
    out.mkdir(parents=True)
    helper_path = tmp_path / "scripts/w35_controlled_alignment.py"
    helper_path.parent.mkdir()
    helper_path.write_bytes((source_root / "scripts/w35_controlled_alignment.py").read_bytes())
    helper_spec = importlib.util.spec_from_file_location("fixture_policy", helper_path)
    helper = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper)
    initial = params(0, audit.ARMS[0])
    parent_path = tmp_path / "parent.pt"
    torch.save(dict(format_version=1, model_state=initial), parent_path)
    parent = bind(parent_path)
    write(tmp_path / "original.json", dict(artifacts=dict(w35_checkpoint=parent)))
    write(tmp_path / "frozen.json", dict(original_protocol=bind(tmp_path / "original.json")))
    historical = ce(1.0)
    write(tmp_path / "historical.json", historical)
    write(
        tmp_path / "source_audit.json",
        dict(monitor_sample_ids=[r["sample_id"] for r in historical["rows"]]),
    )
    ids = [f"fit{i}" for i in range(320)]
    write(
        tmp_path / "grouping.json",
        dict(
            profiles={
                "4": dict(
                    updates_at_cap=80,
                    batches=[dict(sample_ids=ids[i : i + 4]) for i in range(0, 320, 4)],
                )
            }
        ),
    )
    write(tmp_path / "manifest.json", dict(files=[]))
    pre_dir = tmp_path / "preflight"
    pre_dir.mkdir()
    (pre_dir / "small_train_pack.pt").write_bytes(b"hash only; never unpickle")
    pack_sha = audit.file_digest(pre_dir / "small_train_pack.pt")
    plan = dict(
        accumulation=4,
        optimizer_update_budget=80,
        ordered_sample_ids=ids,
        checkpoints=[dict(step=s, exposures=4 * s) for s in audit.BOUNDARIES],
    )
    write(
        pre_dir / "audit.json",
        dict(
            status="SUMMARY_LR_CPU_PREFLIGHT_PASS",
            config_sha256=audit.CONFIG_SHA,
            counts=dict(fit=1449, monitor=332, fit_probe=52),
            group_overlap=0,
            small_pack_sha256=pack_sha,
            exposure_schedules={r: plan for r in audit.ARMS},
            phases={arm: {"learning_rates": rates(arm)} for arm in audit.ARMS},
        ),
    )
    write(
        pre_dir / "state.json",
        dict(
            phase="CPU_PREFLIGHT_PASS",
            config_sha256=audit.CONFIG_SHA,
            audit_sha256=audit.file_digest(pre_dir / "audit.json"),
        ),
    )
    write(
        out / "identity.json",
        dict(config_sha256=audit.CONFIG_SHA, small_pack_sha256=pack_sha, parent=parent),
    )
    config = dict(
        output=audit.TRAIN_OUT,
        arms=list(audit.ARMS),
        accumulations=dict.fromkeys(audit.ARMS, 4),
        exposure_cap=320,
        maximum_optimizer_updates=160,
        implementation=[bind(helper_path)],
        audit_output=str(pre_dir),
        parent_audit=bind(tmp_path / "source_audit.json"),
        frozen_config=bind(tmp_path / "frozen.json"),
        batch_grouping_plan=bind(tmp_path / "grouping.json"),
        historical_baseline_monitor=bind(tmp_path / "historical.json"),
        runtime_dependency_manifest=bind(tmp_path / "manifest.json"),
        clipping={
            "policy": "global_l2_1_both_arms",
            "global_max_norm": 1.0,
            "threshold_source": "unchanged_parent_training_contract",
        },
        learning_rate_intervention={
            "control": rates(audit.ARMS[0]),
            "treatment": rates(audit.ARMS[1]),
            "only_changed_role": "w25_summary_adapter",
            "ratio": 0.1,
            "selection_source": "Train-only role-update terminal audit; no Development/Test fit",
        },
        answer_mode_weights=dict.fromkeys(
            ("generation", "short", "choice", "numeric", "numeric_range"), 1.0
        ),
        early_stopping=dict(
            max_relative_regression=0.1,
            absolute_regression_floor=0.02,
            minimum_relative_improvement=0.01,
            patience=2,
        ),
    )
    write(
        out / "precision_audit.json",
        dict(
            optimizer="AdamW",
            autocast="bfloat16",
            adamw_betas=[0.9, 0.999],
            adamw_eps=1e-8,
            clipping=config["clipping"],
        ),
    )
    summaries = {}
    for arm in audit.ARMS:
        phase = dict(
            roles=list(audit.ROLES),
            router_locked=True,
            top_decoder_layers=[],
            trainable_tensors=dict.fromkeys(audit.ROLES, 1),
            trainable_parameters=dict.fromkeys(audit.ROLES, 1),
            trainable_names_sha256={
                audit.role_of(n): audit.digest_bytes(n.encode()) for n in NAMES
            },
        )
        guard = dict(
            parameters={
                n: dict(object_id=i + 1, shape=[1], dtype="torch.float32", requires_grad=True)
                for i, n in enumerate(NAMES)
            },
            frozen_value_sha256={},
            persistent_buffer_sha256={"buffer": "a" * 64},
            nonpersistent_buffer_sha256={},
            router_flags={
                "__moe_controller.router_locked": True,
                "__moe_controller.layers.0.active_noise": 0.0,
            },
        )
        write(out / f"{arm}_model_audit.json", dict(phase=phase))
        write(out / f"{arm}_frozen_value_guard_before.json", guard)
        guard_after = dict(guard, changed_nonpersistent_buffers=[])
        write(out / f"{arm}_frozen_value_guard_after.json", guard_after)
        write(
            out / f"{arm}_dependency_check.json",
            dict(
                manifest_sha256=config["runtime_dependency_manifest"]["sha256"],
                verified_file_count=0,
            ),
        )
        write(out / f"{arm}_exposure_plan.json", plan)
        write(out / f"{arm}_monitor_before.json", historical)
        write(out / f"{arm}_fit_probe_before.json", ce(1.0, 52))
        snaps, history = [], []
        baseline = best = helper.monitor_metrics(historical)
        stale = 0
        for step in (0, *audit.BOUNDARIES):
            path = out / f"{arm}_step_{step:04d}_delta.pt"
            payload = dict(
                format_version=1,
                scope=audit.SCOPES["snapshot"],
                config_sha256=audit.CONFIG_SHA,
                parent=parent,
                arm=arm,
                optimizer_updates=step,
                sample_exposures=4 * step,
                model_state=params(step, arm),
            )
            torch.save(payload, path)
            snap = dict(
                step=step,
                exposures=step * 4,
                path=str(path),
                sha256=audit.file_digest(path),
                rng=rng(),
                trainable_dtypes=["torch.float32"],
            )
            snaps.append(snap)
            write(out / f"{arm}_frozen_value_guard_step_{step:04d}.json", guard_after)
            if step:
                report = ce(1.0 - step * 0.001)
                write(out / f"{arm}_monitor_step_{step:04d}.json", report)
                current = helper.monitor_metrics(report)
                decision = helper.early_stop_decision(
                    baseline, best, current, stale, config["early_stopping"]
                )
                assert decision["improved"]
                best, stale = current, decision["stale_evaluations"]
                history.append(
                    dict(
                        step=step,
                        exposures=4 * step,
                        metrics=current,
                        best_step=step,
                        snapshot=snap,
                        **decision,
                    )
                )
        for kind, filename in (("best", "best_monitor_delta"), ("final", "diagnostic_delta")):
            torch.save(dict(payload, scope=audit.SCOPES[kind]), out / f"{arm}_{filename}.pt")
        write(out / f"{arm}_snapshots.json", snaps)
        lines(out / f"{arm}_monitor_history.jsonl", history)
        write(out / f"{arm}_monitor_after.json", report)
        write(out / f"{arm}_fit_probe_after.json", ce(0.92, 52))
        rows = [training_row(s, arm, ids) for s in range(1, 81)]
        lines(out / f"{arm}_training.jsonl", rows)
        for step in (1, *audit.BOUNDARIES):
            old, new = params(step - 1, arm), params(step, arm)
            torch.save(
                {n: new[n] - old[n] for n in NAMES}, out / f"{arm}_update_step_{step:04d}.pt"
            )
        write(
            out / f"{arm}_cleanup.json",
            dict(
                legacy_reference_cleared=True,
                model_collected=True,
                cuda_allocated_bytes=0,
                cuda_reserved_bytes=0,
            ),
        )
        summaries[arm] = dict(
            optimizer_updates=80,
            accumulation=4,
            sample_exposures=320,
            best_step=80,
            best_exposures=320,
            best_monitor_metrics=best,
            best_checkpoint=str(out / f"{arm}_best_monitor_delta.pt"),
            monitor_candidate_available=True,
            stop_reason="budget_or_unique_coverage_exhausted",
            engineering_checks_passed=True,
            snapshots=snaps,
            changed_tensors_by_role=dict.fromkeys(audit.ROLES, 1),
            checks=dict.fromkeys(
                (
                    "all_modes_exercised",
                    "all_roles_received_gradient",
                    "all_roles_updated",
                    "frozen_parameters_unchanged",
                    "persistent_buffers_unchanged",
                ),
                True,
            ),
            before=dict(monitor=historical["means"], fit_probe=ce(1.0, 52)["means"]),
            after=dict(monitor=report["means"], fit_probe=ce(0.92, 52)["means"]),
            monitor_history=[
                dict(step=0, exposures=0, metrics=baseline, parent_reference=True),
                *history,
            ],
        )
    result = dict(
        status="TRAIN_SUMMARY_LR_CONTROLLED_COMPLETED",
        config_sha256=audit.CONFIG_SHA,
        development_forwards=0,
        test_forwards=0,
        automatic_model_replacement=False,
        optimizer_updates=160,
        arms=summaries,
        common_exposures=[64, 128, 192, 256, 320],
        forward_counts=dict(candidate_score_calls=0, labeled_answer=640 + 2 * (768 + 1660)),
    )
    write(out / "result.json", result)
    write(
        out / "completion.json",
        dict(
            status=result["status"],
            config_sha256=audit.CONFIG_SHA,
            development_forwards=0,
            test_forwards=0,
            optimizer_updates=160,
            result_sha256=audit.file_digest(out / "result.json"),
        ),
    )
    write(
        out / "state.json",
        dict(
            phase="COMPLETED",
            config_sha256=audit.CONFIG_SHA,
            development_forwards=0,
            test_forwards=0,
            optimizer_updates=160,
        ),
    )
    return out, config


def test_full_cpu_terminal_and_exclusive_publication(terminal):
    out, config = terminal
    inputs = audit.Inputs()
    result, cases = audit.audit_terminal(inputs, config)
    assert result["status"].endswith("PASS")
    assert cases["new_model_forwards"] == 0
    assert len(cases["cases"]) <= 3
    assert cases["common_exposures"] == [64, 128, 192, 256, 320]
    target = out.parent / "audit"
    audit.publish(target, result, cases, inputs)
    assert {p.name for p in target.iterdir()} == {
        "audit.json",
        "report.md",
        "input_artifacts.json",
        "proposed_output_cases.json",
    }
    saved = (target / "audit.json").read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        audit.publish(target, result, cases, inputs)
    assert (target / "audit.json").read_bytes() == saved
    ledger = json.loads((target / "input_artifacts.json").read_text())["artifacts"]
    assert str(out / f"{audit.ARMS[0]}_training.jsonl") in {e["path"] for e in ledger}


@pytest.mark.parametrize(
    "file,change,error",
    [
        ("state.json", lambda x: x.update(phase="MONITOR_EVALUATION"), "Terminal state"),
        ("completion.json", lambda x: x.update(result_sha256="0" * 64), "SHA mismatch"),
        (
            f"{audit.ARMS[0]}_frozen_value_guard_step_0016.json",
            lambda x: x["router_flags"].update({"__moe_controller.router_locked": False}),
            "Frozen guard",
        ),
        (
            f"{audit.ARMS[0]}_frozen_value_guard_after.json",
            lambda x: x["parameters"][NAMES[0]].update(object_id=777),
            "Frozen guard",
        ),
        (
            f"{audit.ARMS[0]}_frozen_value_guard_after.json",
            lambda x: x["persistent_buffer_sha256"].update(buffer="b" * 64),
            "Frozen guard",
        ),
        (f"{audit.ARMS[0]}_cleanup.json", lambda x: x.update(model_collected=False), "Cleanup"),
        (
            f"{audit.ARMS[0]}_exposure_plan.json",
            lambda x: x["ordered_sample_ids"].reverse(),
            "Exposure plan",
        ),
    ],
)
def test_terminal_rejects_corruption(terminal, file, change, error):
    out, config = terminal
    data = json.loads((out / file).read_text())
    change(data)
    write(out / file, data)
    with pytest.raises(ValueError, match=error):
        audit.audit_terminal(audit.Inputs(), config)
    assert not (out.parent / "audit.json").exists()


@pytest.mark.parametrize(
    "mutation,error",
    [
        (lambda r: r["samples"].pop(), "Four-micro"),
        (lambda r: r["samples"][0].update(sample_id="wrong"), "Four-micro"),
        (lambda r: r["learning_rates"].update(lora=2e-6), "learning_rates"),
        (lambda r: r["clipping_audit"]["coefficients"].update(lora=1.0), "Clip coefficient"),
        (
            lambda r: r["actual_parameter_update"]["lora"].update(relative_delta=0.9),
            "Relative update",
        ),
        (lambda r: r["adam_moments"]["lora"].update(steps=[2]), "Adam steps"),
        (lambda r: r["adam_moments"]["lora"].update(first_moment_l2=float("inf")), "numeric"),
    ],
)
def test_step_rejections(mutation, error):
    ids = [f"fit{i}" for i in range(320)]
    row = training_row(1, audit.ARMS[1], ids)
    mutation(row)
    phase = dict(
        trainable_tensors=dict.fromkeys(audit.ROLES, 1),
        trainable_parameters=dict.fromkeys(audit.ROLES, 1),
    )
    with pytest.raises(ValueError, match=error):
        audit.validate_step(row, 1, ids, audit.ARMS[1], phase, rates(audit.ARMS[1]))


@pytest.mark.parametrize(
    "mutation,error",
    [
        (lambda p: p.update(config_sha256="0" * 64), "header"),
        (lambda p: p.update(arm="not_registered"), "header"),
        (lambda p: p["model_state"].update({NAMES[0]: torch.ones(2)}), "shape/FP32/finite"),
        (
            lambda p: p["model_state"].update({NAMES[0]: torch.ones(1, dtype=torch.float16)}),
            "shape/FP32/finite",
        ),
        (
            lambda p: p["model_state"].update({NAMES[0]: torch.tensor([float("nan")])}),
            "shape/FP32/finite",
        ),
    ],
)
def test_checkpoint_rejections(tmp_path, mutation, error):
    path = tmp_path / "checkpoint.pt"
    parent = dict(path="fixture", sha256="a" * 64)
    payload = dict(
        format_version=1,
        scope=audit.SCOPES["snapshot"],
        config_sha256=audit.CONFIG_SHA,
        parent=parent,
        arm=audit.ARMS[0],
        optimizer_updates=16,
        sample_exposures=64,
        model_state=params(16, audit.ARMS[0]),
    )
    mutation(payload)
    torch.save(payload, path)
    with pytest.raises(ValueError, match=error):
        audit.checkpoint(
            audit.Inputs(),
            path,
            audit.ARMS[0],
            16,
            "snapshot",
            parent,
            dict.fromkeys(NAMES, [1]),
            torch,
        )


def test_early_stop_is_replayed_not_trusted(terminal):
    out, config = terminal
    helper = audit.load_helper(audit.Inputs(), config)
    summary = json.loads((out / "result.json").read_text())["arms"][audit.ARMS[0]]
    history = [
        json.loads(line)
        for line in (out / f"{audit.ARMS[0]}_monitor_history.jsonl").read_text().splitlines()
    ]
    reports = {s: ce(2.0) for s in audit.BOUNDARIES}
    first = helper.early_stop_decision(
        helper.monitor_metrics(ce(1.0)),
        helper.monitor_metrics(ce(1.0)),
        helper.monitor_metrics(ce(2.0)),
        0,
        config["early_stopping"],
    )
    history[0].update(first, metrics=helper.monitor_metrics(ce(2.0)), best_step=0)
    with pytest.raises(ValueError, match="continued after original early stop"):
        audit.replay_history(ce(1.0), reports, history, summary, config["early_stopping"], helper)


def test_only_parent_and_ce_best_are_proposed_for_outputs():
    parent = dict(path="parent", sha256="a" * 64)
    snapshots = {
        a: {
            s: dict(weight_identity=f"{a}-{s}", checkpoint=dict(path=f"{a}-{s}", sha256="b" * 64))
            for s in (0, *audit.BOUNDARIES)
            if s <= end
        }
        for a, end in zip(audit.ARMS, (32, 80))
    }
    summaries = {
        audit.ARMS[0]: dict(best_step=0, optimizer_updates=32),
        audit.ARMS[1]: dict(best_step=64, optimizer_updates=80),
    }
    result = audit.proposed_cases(parent, snapshots, summaries)
    assert result["common_exposures"] == [64, 128]
    aliases = [a for c in result["cases"] for a in c["aliases"]]
    assert f"{audit.ARMS[0]}:ce_best" in result["cases"][0]["aliases"]
    assert f"{audit.ARMS[1]}:ce_best" in aliases
    assert f"{audit.ARMS[1]}:final" not in aliases
    assert len(result["cases"]) <= 3


def test_pid_reuse_and_zombie_are_terminal(tmp_path):
    stat = tmp_path / "123/stat"
    stat.parent.mkdir()

    def put(state, ticks):
        stat.write_text("123 (name with ) parentheses) " + " ".join([state, *(["0"] * 18), ticks]))

    put("S", "77")
    assert audit.process_running(123, "77", tmp_path)
    assert not audit.process_running(123, "78", tmp_path)
    put("Z", "77")
    assert not audit.process_running(123, "77", tmp_path)
    stat.unlink()
    assert not audit.process_running(123, "77", tmp_path)


def test_wait_never_reads_terminal_data_while_active(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(
        audit,
        "registration",
        lambda *a: (dict(output=audit.AUDIT_OUT), {}, dict(pid=1, start_ticks="2")),
    )
    monkeypatch.setattr(
        audit, "wait_for_exit", lambda *a: (_ for _ in ()).throw(RuntimeError("active"))
    )
    monkeypatch.setattr(audit, "audit_terminal", lambda *a: pytest.fail("Read live CE"))
    with pytest.raises(RuntimeError, match="active"):
        audit.run(tmp_path / "registration.json", "a" * 64)
    assert not (tmp_path / audit.AUDIT_OUT).exists()


def test_wait_only_polls_bound_identity():
    states, calls = iter((True, True, False)), []

    def running(pid, ticks):
        calls.append((pid, ticks))
        return next(states)

    slept = []
    audit.wait_for_exit(dict(pid=123, start_ticks="77"), True, running=running, sleep=slept.append)
    assert calls == [(123, "77")] * 3 and slept == [5, 5]


def test_input_mutation_prevents_publication(tmp_path):
    path = tmp_path / "source.json"
    write(path, dict(value=1))
    inputs = audit.Inputs()
    inputs.json(path)
    write(path, dict(value=2))
    with pytest.raises(ValueError, match="changed before publication"):
        inputs.recheck()


def test_json_duplicate_and_nonfinite_rejected():
    for value in ('{"a": 1, "a": 2}', '{"a": NaN}', '{"a": Infinity}', '{"a": 1e999}'):
        with pytest.raises(ValueError):
            audit.decode_json(value)


def test_ce_rows_recompute_groups():
    report = ce(1.0)
    report["rows"][0]["gold_ce"] = 2.0
    with pytest.raises(ValueError, match="Numeric mismatch"):
        audit.ce_report(report)


@pytest.fixture
def registered(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    config_path = tmp_path / audit.CONFIG
    write(config_path, dict(gpu_uuid="fixture-gpu"))
    monkeypatch.setattr(audit, "CONFIG_SHA", audit.file_digest(config_path))
    launch_path = tmp_path / audit.LAUNCH
    write(
        launch_path,
        dict(
            pid=audit.PID,
            start_ticks=audit.START_TICKS,
            gpu_uuid="fixture-gpu",
            command=[
                "python",
                "-u",
                "scripts/run_w35_summary_lr_gpu2_v2.py",
                "--config",
                str(config_path),
                "--sha256",
                audit.CONFIG_SHA,
                "--mode",
                "gpu",
            ],
        ),
    )
    test_copy = tmp_path / "tests/test_w35_summary_lr_terminal_v2.py"
    test_copy.parent.mkdir()
    test_copy.write_bytes(Path(__file__).read_bytes())
    reg = dict(
        schema_version=1,
        status="W35_SUMMARY_LR_TERMINAL_AUDIT_REGISTERED",
        scope="Train-only",
        automatic_promotion=False,
        output=audit.AUDIT_OUT,
        **audit.ZERO,
        training_config=bind(config_path),
        gpu_launch=bind(launch_path),
        implementation=[bind(SCRIPT), bind(test_copy)],
    )
    path = tmp_path / "registration.json"
    write(path, reg)
    return path, reg


def test_registration_bindings_and_scope(registered):
    path, reg = registered
    got, _, launch = audit.registration(audit.Inputs(), path, audit.file_digest(path))
    assert got == reg and launch["start_ticks"] == audit.START_TICKS


@pytest.mark.parametrize(
    "mutation,error",
    [
        (lambda r: r.update(new_model_forwards=1), "new_model_forwards"),
        (lambda r: r.update(scope="Test"), "scope"),
        (lambda r: r.update(output="outputs/another"), "output"),
        (lambda r: r["implementation"].pop(), "implementation coverage"),
        (lambda r: r["training_config"].update(sha256="0" * 64), "training config binding"),
    ],
)
def test_registration_rejections(registered, mutation, error):
    path, reg = registered
    mutation(reg)
    write(path, reg)
    with pytest.raises(ValueError, match=error):
        audit.registration(audit.Inputs(), path, audit.file_digest(path))


def test_guard_count_and_plain_controller_presence(terminal):
    out, _ = terminal
    before = json.loads((out / f"{audit.ARMS[0]}_frozen_value_guard_before.json").read_text())
    phase = json.loads((out / f"{audit.ARMS[0]}_model_audit.json").read_text())["phase"]
    before["router_flags"].pop("__moe_controller.router_locked")
    with pytest.raises(ValueError, match="plain Python controller"):
        audit.guard_schema(before, phase)
    before["router_flags"]["__moe_controller.router_locked"] = True
    before["parameters"][NAMES[0]]["shape"] = [2]
    with pytest.raises(ValueError, match="tensor/parameter count"):
        audit.guard_schema(before, phase)


def test_parent_best_early_stop_replays(terminal):
    _, config = terminal
    helper = audit.load_helper(audit.Inputs(), config)
    before = ce(1.0)
    baseline = helper.monitor_metrics(before)
    history = []
    for step, stale in ((16, 0), (32, 1)):
        decision = helper.early_stop_decision(
            baseline, baseline, baseline, stale, config["early_stopping"]
        )
        history.append(
            dict(step=step, exposures=step * 4, metrics=baseline, best_step=0, **decision)
        )
    summary = dict(
        optimizer_updates=32,
        best_step=0,
        best_exposures=0,
        best_monitor_metrics=baseline,
        stop_reason="patience",
        monitor_history=[
            dict(step=0, exposures=0, metrics=baseline, parent_reference=True),
            *history,
        ],
    )
    assert (
        audit.replay_history(
            before, {16: before, 32: before}, history, summary, config["early_stopping"], helper
        )
        == 0
    )


def test_failed_write_leaves_no_success_report(tmp_path, monkeypatch):
    target = tmp_path / "audit"
    original_open = Path.open

    def fail(path, *args, **kwargs):
        if path.name == "proposed_output_cases.json":
            raise OSError("simulated disk failure")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail)
    with pytest.raises(OSError, match="disk failure"):
        audit.publish(target, dict(arms={}, limitations=[]), dict(cases=[]), audit.Inputs())
    assert not target.exists()
