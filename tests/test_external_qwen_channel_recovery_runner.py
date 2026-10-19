import dataclasses
import json
import subprocess
from pathlib import Path

import pytest

from agrimoe.evaluation.formal_runner import FormalRunnerSample, _prediction_row
from scripts import external_qwen_channel_recovery as core
from scripts import run_external_qwen_channel_recovery as runner
from scripts import run_external_qwen_channel_recovery_lane as lane


def sample(question_id="q1"):
    return FormalRunnerSample(
        sample_id="shared-image",
        question_id=question_id,
        dataset="D",
        split="test",
        task_category="t",
        question="What is in the images?",
        reference="reference-only-secret",
        image_paths=(Path("two.png"), Path("one.png")),
        answer_mode="short",
        image_labels=("Image 1", "Image 2"),
    )


def row(value):
    return {
        **_prediction_row(value, "fixture prediction", model_id=runner.MODEL_ID),
        "grid_sha256": None,
    }


def write_rows(path, values):
    path.write_text("".join(json.dumps(row(value)) + "\n" for value in values))


def test_recovery_hash_drift_rejected_before_any_model_work(tmp_path):
    path = tmp_path / "lock.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="artifact changed"):
        runner.load_recovery(path, "wrong")


@pytest.mark.parametrize(
    "field,value",
    [("test_allowed", False), ("holdout_allowed", True), ("parameter_updates", False)],
)
def test_recovery_boundary_fails_closed(tmp_path, field, value):
    config = {
        "state": "EXTERNAL_QWEN_CHANNEL_RECOVERY_AUTHORIZED",
        "test_allowed": True,
        "holdout_allowed": False,
        "parameter_updates": 0,
        "sample_count": core.TOTAL,
        "prefix_count": core.PREFIX_COUNT,
        "new_prediction_requests_per_seed": core.TOTAL - core.PREFIX_COUNT,
        "batch_size": 1,
        "input_data_format": "channels_last",
        "resource_policy": runner.RESOURCE_POLICY,
    }
    config[field] = value
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=field):
        runner.load_recovery(path, core.digest(path))


@pytest.mark.parametrize(
    "field,value",
    [
        ("prefix_reuse_compatible", False),
        ("prefix_changed_records", [{"position": 1}]),
        ("fixed_geometry_errors", ["too wide"]),
        ("model_forwards", False),
    ],
)
def test_audit_compatibility_is_mandatory(field, value):
    c = {"source_lock": {}, "image_inventory": {"sha256": "inventory"}, "prefixes": {}}
    audit = {
        "status": "EXTERNAL_QWEN_CHANNEL_INPUT_AUDIT_COMPLETED",
        "config_sha256": runner.AUDIT_SHA,
        "sample_count": core.TOTAL,
        "prefix_count": core.PREFIX_COUNT,
        "prefix_reuse_compatible": True,
        "prefix_changed_records": [],
        "fixed_geometry_errors": [],
        "model_forwards": 0,
        "parameter_updates": 0,
        "source_lock": {},
        "image_inventory_sha256": "inventory",
    }
    audit[field] = value
    with pytest.raises(ValueError, match=field):
        runner.validate_audit(c, {"prefixes": {}}, audit)


def test_prefix_copy_is_byte_exact_and_resume_keeps_suffix(tmp_path):
    source, target = tmp_path / "source.jsonl", tmp_path / "target.jsonl"
    source.write_bytes(b'{"fixture": "RGB"}  \n')
    original = source.read_bytes()
    size, sha = len(original), core.digest(source)
    runner.inherit_prefix(source, target, size, sha)
    assert target.read_bytes() == original
    with target.open("ab") as stream:
        stream.write(b'{"fixture":"suffix"}\n')
    resumed = target.read_bytes()
    runner.inherit_prefix(source, target, size, sha)
    assert target.read_bytes() == resumed
    assert source.read_bytes() == original
    target.write_bytes(b"X" + resumed[1:])
    with pytest.raises(ValueError, match="prefix bytes changed"):
        runner.inherit_prefix(source, target, size, sha)
    with pytest.raises(ValueError, match="must not write"):
        runner.inherit_prefix(source, source, size, sha)


def test_interrupted_prefix_copy_not_silently_overwritten(tmp_path):
    source, target = tmp_path / "source.jsonl", tmp_path / "target.jsonl"
    source.write_bytes(b"complete\n")
    temporary = target.with_suffix(".jsonl.inherit.tmp")
    temporary.write_bytes(b"partial")
    with pytest.raises(FileExistsError):
        runner.inherit_prefix(source, target, source.stat().st_size, core.digest(source))
    assert temporary.read_bytes() == b"partial"
    assert not target.exists()


@pytest.mark.parametrize("suffix", ["\n", '{"partial":', "{}\n"])
def test_resume_rejects_blank_partial_or_extra_rows(tmp_path, suffix):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [sample()])
    with path.open("a") as stream:
        stream.write(suffix)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        runner.read_rows(path, [sample()], 1)
    assert path.read_bytes() == before


def test_resume_validates_full_prompt_order_and_reference_without_rejecting_shared_image(tmp_path):
    path = tmp_path / "rows.jsonl"
    values = [sample("q1"), sample("q2")]
    write_rows(path, values)
    assert len(runner.read_rows(path, values, 2)) == 2
    for field, replacement in [
        ("image_paths", ["one.png", "two.png"]),
        ("question_id", "wrong"),
        ("question", "changed"),
        ("answer_mode", "numeric"),
        ("reference", "wrong source reference"),
        ("prediction", None),
    ]:
        changed = row(values[0])
        changed[field] = replacement
        with pytest.raises(ValueError):
            runner.validate_row(changed, values[0], 0)


def test_model_receives_only_reference_free_source_ordered_view():
    class Adapter:
        def generate(self, value, prompt):
            assert not hasattr(value, "reference")
            assert "reference-only-secret" not in prompt.user + prompt.system
            assert value.image_paths == (Path("two.png"), Path("one.png"))
            assert "Image 1, Image 2" in prompt.user
            return "actual prediction"

    prediction = runner.generate_row(Adapter(), sample())
    assert prediction["prediction"] == "actual prediction"
    assert prediction["reference"] == "reference-only-secret"
    assert prediction["grid_sha256"] is None


def test_only_missing_request_is_generated_and_failure_sample_is_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "PREFIX_COUNT", 2)
    values = [sample(f"q{i}") for i in range(3)]
    raw = tmp_path / "predictions.jsonl"
    write_rows(raw, values[:2])
    prefix = raw.read_bytes()
    rows = runner.read_rows(raw, values, 2)
    seen, checks = [], []

    class Adapter:
        def generate(self, value, prompt):
            seen.append(value.question_id)
            return "new prediction"

    runner.run_predictions(
        Adapter(), values, rows, raw, tmp_path, {"job": "fixture"}, lambda: checks.append(True)
    )
    assert seen == ["q2"] and checks == [True]
    assert raw.read_bytes().startswith(prefix)
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["completed_predictions"] == 3 and status["new_predictions_saved"] == 1
    assert status["last_public_identity"]["question_id"] == "q2"


@pytest.mark.parametrize(
    "starting,pids,free",
    [(True, [22], 45000), (True, [], 39999), (False, [22, 23], 45000), (False, [22], 3071)],
)
def test_gpu_safety_rejects_sharing_or_insufficient_headroom(starting, pids, free):
    with pytest.raises(RuntimeError):
        runner.check_gpu(
            {"gpu_uuid": "registered", "pids": pids, "free_mib": free},
            "registered",
            starting=starting,
            own_pid=22,
        )


def test_gpu_start_and_runtime_accept_only_registered_resources():
    runner.check_gpu(
        {"gpu_uuid": "registered", "pids": [], "free_mib": 45000},
        "registered",
        starting=True,
        own_pid=22,
    )
    runner.check_gpu(
        {"gpu_uuid": "registered", "pids": [22], "free_mib": 4000},
        "registered",
        starting=False,
        own_pid=22,
    )
    with pytest.raises(PermissionError):
        runner.check_gpu(
            {"gpu_uuid": "other", "pids": [], "free_mib": 45000},
            "registered",
            starting=True,
            own_pid=22,
        )


def test_output_identity_drift_cannot_overwrite_predictions(tmp_path):
    runner.prepare_output(tmp_path, {"lock": "first"})
    runner.prepare_output(tmp_path, {"lock": "first"})
    with pytest.raises(ValueError, match="identity mismatch"):
        runner.prepare_output(tmp_path, {"lock": "second"})
    with pytest.raises(ValueError, match="within project outputs"):
        core.local_output("../elsewhere")


@pytest.mark.parametrize("fail_at", ["run", "verify"])
def test_failed_qwen_never_starts_llava(fail_at):
    seen = []

    def run(name, command):
        seen.append(name)
        if fail_at == "run":
            raise subprocess.CalledProcessError(1, command)

    def verify(name):
        if fail_at == "verify":
            raise ValueError("Missing/invalid completion artifact")

    with pytest.raises((subprocess.CalledProcessError, ValueError)):
        lane.execute_sequence(
            [("qwen", ["fixture"]), ("llava", ["fixture"])], run, verify, lambda: None
        )
    assert seen == ["qwen"]


def test_lane_keeps_original_llava_command_and_order(tmp_path):
    steps = lane.commands(tmp_path / "recovery.json", "repair-sha", 20260911)
    assert [name for name, _ in steps] == ["qwen_20260911", "llava_20260911"]
    llava = steps[1][1]
    assert llava[1] == "scripts/run_external_track_b_test.py"
    assert llava[llava.index("--sha256") + 1] == core.SOURCE_SHA
    assert llava[llava.index("--lock") + 1] == str(core.SOURCE_LOCK)
    seen = []
    lane.execute_sequence(
        steps,
        lambda name, command: seen.append(("run", name)),
        lambda name: seen.append(("verify", name)),
        lambda: seen.append(("wait", None)),
    )
    assert seen == [
        ("wait", None),
        ("run", "qwen_20260911"),
        ("verify", "qwen_20260911"),
        ("wait", None),
        ("run", "llava_20260911"),
        ("verify", "llava_20260911"),
    ]


def test_complete_report_requires_full_count_and_matching_prediction_hash(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text("fixture\n")
    identity = {"job": "qwen_20260911"}
    report = {
        "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
        "identity": identity,
        "model_id": runner.MODEL_ID,
        "seed": 20260911,
        "sample_count": core.TOTAL,
        "predictions_sha256": core.digest(path),
        "policy_audit": {
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "test_based_selection": False,
            "holdout_used": False,
        },
    }
    summary = tmp_path / "formal_test_summary.json"
    summary.write_text(json.dumps(report))
    runner.verify_completed(tmp_path, identity)
    report["sample_count"] -= 1
    summary.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="sample_count"):
        runner.verify_completed(tmp_path, identity)
    report["sample_count"] = core.TOTAL
    summary.write_text(json.dumps(report))
    path.write_text("changed\n")
    with pytest.raises(ValueError, match="predictions_sha256"):
        runner.verify_completed(tmp_path, identity)


def test_changed_public_sample_cannot_pass_resume(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [sample()])
    with pytest.raises(ValueError, match="question"):
        runner.read_rows(path, [dataclasses.replace(sample(), question="different")], 1)
