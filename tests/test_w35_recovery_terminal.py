"""Synthetic recovery audit tests: never read real predictions or allocate a GPU."""

import json
import os
from pathlib import Path

import pytest

from scripts import w35_recovery_terminal as audit


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def bind(path):
    return {"path": str(path), "sha256": audit.runner.sha256(path)}


def reseal(out):
    completion = json.loads((out / "completion.json").read_text())
    completion["artifacts_sha256"] = {
        k: audit.runner.sha256(out / k) for k in completion["artifacts_sha256"]
    }
    write(out / "completion.json", completion)


@pytest.fixture
def terminal(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "require_process_exited", lambda *a: None)
    out = tmp_path / "out"
    cases = [{"name": n} for n in (*audit.REUSED_CASES, *(f"new-{i}" for i in range(5)))]
    rows = [
        dict(
            sample_id=str(i),
            dataset="synthetic",
            task_category="fixture",
            answer_mode="short",
            prediction="value",
        )
        for i in range(332)
    ]
    raw_text = "".join(json.dumps(r) + "\n" for r in rows)
    scored_text = "".join(json.dumps({**r, "reference": "value"}) + "\n" for r in rows)
    sources, audits = {}, {}
    for case in cases:
        n = case["name"]
        (out / "gpu").mkdir(parents=True, exist_ok=True)
        (out / "gpu" / f"{n}_raw.jsonl").write_text(raw_text)
        (out / "gpu" / f"{n}_scored.jsonl").write_text(scored_text)
        reused = n in audit.REUSED_CASES
        audits[n] = dict(
            sample_count=332,
            parameters_unchanged=True,
            buffers_unchanged=True,
            high_level_calls=dict(
                generation_calls=0 if reused else 239, candidate_score_calls=0 if reused else 93
            ),
        )
        if reused:
            audits[n]["reused_complete_raw"] = True
            src = tmp_path / f"{n}_source.jsonl"
            src.write_text(raw_text)
            sources[n] = bind(src)
        else:
            audits[n]["baseline_replayed_exactly"] = False
    digest = "fixture-digest"
    common = dict(config_sha256=digest, sample_count=332, cases=cases, **audit.runner.ZERO_WORK)
    write(out / "cpu_audit.json", {})
    write(out / "gpu/resource_launch.json", {})
    write(out / "gpu/model_identity.json", {})
    write(
        out / "result.json",
        dict(
            common,
            status="EQUAL_EXPOSURE_COMPLETE_MONITOR_OUTPUTS_COMPLETED",
            sample_requests=3652,
            model_collected=True,
            automatic_promotion=False,
            metrics={c["name"]: {} for c in cases},
            case_audits=audits,
        ),
    )
    write(
        out / "public_output_barrier.json",
        dict(
            common,
            status="ALL_COMMON_CASES_SAVED_BEFORE_REFERENCE_SCORING",
            artifacts_sha256={
                f"gpu/{c['name']}_raw.jsonl": audit.runner.sha256(
                    out / "gpu" / f"{c['name']}_raw.jsonl"
                )
                for c in cases
            },
        ),
    )
    write(
        out / "completion.json",
        dict(
            common,
            status="COMPLETED",
            artifacts_sha256={
                str(p.relative_to(out)): audit.runner.sha256(p)
                for p in out.rglob("*")
                if p.is_file()
            },
        ),
    )
    write(out / "state.json", dict(common, phase="COMPLETED_REQUIRES_FULL_GATE_REVIEW"))

    def read():
        return audit.read_terminal_artifacts(
            out, cases, digest, reuse_sources=sources, gpu_pid=1, gpu_start_ticks="1"
        )

    return out, sources, read


def test_complete_recovery_uses_zero_new_calls_without_inventing_forwards(terminal):
    _, _, read = terminal
    result, scored = read()
    assert len(scored) == 11
    assert result["case_audits"]["parent"]["high_level_calls"]["generation_calls"] == 0


def test_missing_completion_fails_before_scored_reads(terminal):
    out, _, read = terminal
    (out / "completion.json").unlink()
    with pytest.raises(FileNotFoundError):
        read()


def test_cannot_claim_fresh_calls_for_reused_case(terminal):
    out, _, read = terminal
    result = json.loads((out / "result.json").read_text())
    result["case_audits"]["parent"]["high_level_calls"]["generation_calls"] = 239
    write(out / "result.json", result)
    reseal(out)
    with pytest.raises(ValueError, match="Recovery case accounting"):
        read()


def test_reuse_requires_equal_source_rows_even_if_new_source_hash_supplied(terminal):
    _, sources, read = terminal
    path = Path(sources["parent"]["path"])
    rows = path.read_text().splitlines()
    path.write_text("\n".join(rows[::-1]) + "\n")
    sources["parent"] = bind(path)
    with pytest.raises(ValueError, match="bound historical source"):
        read()


def test_active_process_rejected_before_any_artifact_read(tmp_path):
    pid = os.getpid()
    stat = Path(f"/proc/{pid}/stat").read_text()
    ticks = stat[stat.rindex(")") + 2 :].split()[19]
    with pytest.raises(RuntimeError, match="terminal reads forbidden"):
        audit.read_terminal_artifacts(
            tmp_path / "absent", [], "unused", reuse_sources={}, gpu_pid=pid, gpu_start_ticks=ticks
        )


def test_failed_state_is_not_success_even_with_complete_artifacts(terminal):
    out, _, read = terminal
    state = json.loads((out / "state.json").read_text())
    state["phase"] = "FAILED_NO_AUTOMATIC_RESTART"
    write(out / "state.json", state)
    with pytest.raises(ValueError, match="successful terminal state"):
        read()
