"""CPU-only repair tests; all simulated output/lock operations stay in memory."""

import copy
import io
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    Stage2Batch,
    Stage2Collator,
    Stage2Sample,
    VisionLanguageBatch,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.data.semantics import CONCEPT_FIELDS
from scripts import evaluate_w35_equal_exposure_outputs_v2 as runner
from scripts import evaluate_w35_lora_rollback as rollback


@pytest.fixture
def cohort():
    vocabulary = ConceptVocabulary(
        "fixture",
        {
            **{field: () for field in CONCEPT_FIELDS},
            "crop": ("rice",),
            "disease": ("rust",),
        },
    )
    records, plans = [], []
    modes = ("generation", "short", "choice", "numeric", "numeric_range")
    for index in range(332):
        mode = modes[index % len(modes)]
        stage2 = Stage2Sample(
            str(index),
            torch.ones(1 + index % 3, 8),
            torch.zeros(1 + index % 3, dtype=torch.long),
            AgriculturalSemantics(
                task_id=2, task_description="public task", crop=("rice",), disease=("rust",)
            ),
            text_embedding=torch.ones(4),
            pair_id="group",
        )
        sample = VisionLanguageSample(
            stage2,
            "Public question",
            "private reference",
            mode,
            ("Rice", "Corn") if mode == "choice" else (),
            ("A", "B") if mode == "choice" else (),
        )
        records.append({"sample": sample})
        plans.append({"sample_id": str(index)})
    return {
        "records": records,
        "plans": plans,
        "collator": Stage2Collator(vocabulary),
        "cpu": {
            "config_sha256": runner.SOURCE_SHA,
            "sample_count": 332,
            "sample_request_budget": 3652,
            **runner.v1.ZERO_WORK,
        },
    }, vocabulary


@pytest.fixture
def registration(monkeypatch):
    original = json.loads(runner.SOURCE_PATH.read_text())
    proposal = runner.registration_template()
    calls = []

    def legacy(path, digest, mode):
        calls.append((path, digest, mode))
        return original, {"resource": "unchanged"}, {}, {}, original["cases"]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(runner.v1, "load_registration", legacy)
    monkeypatch.setattr(runner.v1.source, "read_bound", lambda entry: copy.deepcopy(proposal))
    monkeypatch.setattr(runner.v1, "checked", lambda entry: Path(entry["path"]))
    return proposal, original, calls


def load_fixture():
    return runner.load_registration(Path("/virtual/v2.json"), "2" * 64, "cpu")


def test_real_dataclass_reproduces_failure_before_prediction_or_write(cohort, monkeypatch):
    prepared, vocabulary = cohort
    prepared["collator"] = VisionLanguageCollator(vocabulary)
    events = Counter()

    def forbidden(*args, **kwargs):
        events["unexpected"] += 1
        raise AssertionError("Prediction or output happened before collation")

    monkeypatch.setattr(rollback, "append_row", forbidden)
    model = torch.nn.Linear(1, 1).requires_grad_(False).eval()
    with pytest.raises(AttributeError, match="Stage2Sample.*stage2"):
        rollback.predict_case(
            model,
            "parent",
            prepared,
            Path("/virtual/output"),
            torch.device("cpu"),
            torch,
            SimpleNamespace(predict_aligned_native=forbidden),
            forbidden,
        )
    with pytest.raises(TypeError, match="Stage2Collator"):
        runner.preflight_batches(prepared, torch)
    assert not events


@pytest.mark.parametrize("index", range(5))
def test_real_boundary_preserves_public_inputs_and_clears_concepts(cohort, index):
    prepared, _ = cohort
    sample = prepared["records"][index]["sample"]
    batch = runner.blind_monitor_batch(sample, prepared["collator"])
    assert type(batch) is VisionLanguageBatch and type(batch.stage2) is Stage2Batch
    assert batch.answers == ("",)
    assert not batch.stage2.concept_mask.any() and not batch.stage2.concept_targets.any()
    assert batch.questions == (sample.question,)
    assert batch.answer_modes == (sample.answer_mode,)
    assert batch.options == (sample.options,) and batch.valid_letters == (sample.valid_letters,)
    assert batch.stage2.task_ids.tolist() == [2]
    assert batch.stage2.task_descriptions == ("public task",)
    assert batch.stage2.pair_ids == ("group",)
    assert torch.equal(batch.stage2.visual_tokens[0], sample.stage2.visual_tokens)
    assert torch.equal(batch.stage2.text_embeddings[0], sample.stage2.text_embedding)
    assert sample.answer == "private reference"
    assert sample.stage2.semantics.crop == ("rice",)
    assert sample.stage2.semantics.disease == ("rust",)


def test_v2_prepare_actually_injects_stage2_and_collates_every_record(
    registration, cohort, monkeypatch
):
    reg = load_fixture()
    prepared, _ = cohort
    calls = []
    real_call = Stage2Collator.__call__
    real_get = VisionLanguageSample.__getattribute__

    def no_reference(self, name):
        if name == "answer":
            raise AssertionError("Preflight read the reference")
        return real_get(self, name)

    def observed(self, samples):
        assert all(type(s) is Stage2Sample for s in samples)
        assert all(getattr(samples[0].semantics, f) is None for f in CONCEPT_FIELDS)
        calls.append(samples[0].sample_id)
        return real_call(self, samples)

    def legacy_prepare(config, train, training, bound, cases, digest, lib, w29, vocab, collator):
        assert config == reg.config and cases == reg.cases
        assert digest == runner.SOURCE_SHA and lib is torch
        assert vocab is ConceptVocabulary and collator is Stage2Collator
        prepared["collator"] = collator(cohort[1])
        return prepared

    monkeypatch.setattr(VisionLanguageSample, "__getattribute__", no_reference)
    monkeypatch.setattr(Stage2Collator, "__call__", observed)
    monkeypatch.setattr(runner.v1, "prepare", legacy_prepare)
    actual, audit = runner.prepare(reg, torch, object())
    assert actual is prepared and type(actual["collator"]) is Stage2Collator
    assert calls == [str(i) for i in range(332)]
    assert audit == {
        **runner.BOUNDARY,
        "sample_ids_sha256": runner.v1.source.json_digest(calls),
        "mode_counts": dict(Counter(r["sample"].answer_mode for r in prepared["records"])),
    }


@pytest.mark.parametrize("fault", ["short", "extra", "plans_short", "duplicate", "last_type"])
def test_preflight_cannot_skip_or_truncate_monitor(cohort, fault):
    prepared, _ = cohort
    if fault == "short":
        prepared["records"].pop()
    elif fault == "extra":
        prepared["records"].append(prepared["records"][0])
    elif fault == "plans_short":
        prepared["plans"].pop()
    elif fault == "duplicate":
        prepared["records"][-1] = prepared["records"][0]
        prepared["plans"][-1] = prepared["plans"][0]
    else:
        prepared["records"][-1]["sample"] = SimpleNamespace()
    with pytest.raises((ValueError, TypeError)):
        runner.preflight_batches(prepared, torch)


@pytest.mark.parametrize("fault", ["answer", "concept_targets", "concept_mask", "batch_type"])
def test_preflight_rejects_boundary_regressions(cohort, monkeypatch, fault):
    prepared, _ = cohort
    real = runner.blind_monitor_batch

    def changed(sample, collator):
        batch = real(sample, collator)
        if fault == "answer":
            return replace(batch, answers=("leaked",))
        if fault == "batch_type":
            return replace(batch, stage2=SimpleNamespace())
        values = getattr(batch.stage2, fault)
        return replace(batch, stage2=replace(batch.stage2, **{fault: torch.ones_like(values)}))

    monkeypatch.setattr(runner, "blind_monitor_batch", changed)
    with pytest.raises((ValueError, TypeError)):
        runner.preflight_batches(prepared, torch)


def test_registration_projects_only_paths_and_replays_original(registration):
    proposal, original, calls = registration
    before = copy.deepcopy(original)
    reg = load_fixture()
    assert calls == [(runner.SOURCE_PATH, runner.SOURCE_SHA, "cpu")]
    assert reg.record == proposal and original == before
    assert {k for k in original if original[k] != reg.config[k]} == set(runner.PATH_MAPPING)
    assert {k: v for k, v in reg.config.items() if k not in runner.PATH_MAPPING} == {
        k: v for k, v in original.items() if k not in runner.PATH_MAPPING
    }
    reg.config["cases"][0]["name"] = "changed copy"
    assert original == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("parameter_updates", 1),
        ("parameter_updates", False),
        ("development_forwards", 1),
        ("test_forwards", 1),
        ("automatic_training", True),
        ("automatic_promotion", True),
        ("sample_count", 331),
        ("sample_request_budget", 3653),
        ("artifact_config_sha256", "0" * 64),
        ("schema_version", True),
        ("repair", "change_decoder"),
        ("report_adapter", "skip_validation"),
        ("cases", []),
        ("training_config", {}),
        ("gpu_uuid", "different"),
        ("cuda_memory_fraction", 0.9),
        ("seed", 1),
    ],
)
def test_scope_overrides_fail_before_legacy_execution(registration, field, value):
    proposal, _, calls = registration
    proposal[field] = value
    with pytest.raises(ValueError):
        load_fixture()
    assert not calls


@pytest.mark.parametrize(
    "fault", ["source_sha", "source_path", "evidence", "mapping", "missing_impl", "missing_field"]
)
def test_registration_identity_fails_closed(registration, fault):
    proposal, _, calls = registration
    if fault.startswith("source_"):
        key = "sha256" if fault == "source_sha" else "path"
        proposal["source_config"][key] = "changed"
    elif fault == "evidence":
        proposal["failure_evidence"]["state"]["sha256"] = "0" * 64
    elif fault == "mapping":
        proposal["path_mapping"]["output"]["to"] = runner.OLD_OUTPUT
    elif fault == "missing_impl":
        proposal["implementation"].pop()
    else:
        del proposal["test_forwards"]
    with pytest.raises(ValueError):
        load_fixture()
    assert not calls


@pytest.mark.parametrize("mode,visibility", [("cpu", "0"), ("gpu", "")])
def test_mode_visibility_fails_before_loading(registration, monkeypatch, mode, visibility):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visibility)
    with pytest.raises(PermissionError):
        runner.load_registration(Path("/virtual/v2.json"), "2" * 64, mode)
    assert not registration[2]


def test_path_mapping_rejects_symlink_resolution(registration, monkeypatch):
    original = registration[1]
    resolve = Path.resolve
    target = runner.ROOT / runner.PATH_MAPPING["output"]["to"]
    monkeypatch.setattr(
        Path, "resolve", lambda self: target.parent if self == target else resolve(self)
    )
    with pytest.raises(ValueError, match="symlinks"):
        runner.project_config(original, runner.PATH_MAPPING)


def test_gpu_composition_keeps_source_sha_guards_and_log_provenance(registration, monkeypatch):
    reg = load_fixture()
    events = []
    monkeypatch.setattr(runner, "verify_cpu", lambda *a: {"cpu_audit_sha256": "c" * 64})
    monkeypatch.setattr(runner, "revalidate", lambda r, mode: events.append(("revalidate", mode)))

    def gpu(config, train, training, cases, prepared, digest, *libraries):
        assert config == {
            **reg.config,
            "cpu_audit_sha256": "c" * 64,
            "registration_path": str(runner.SOURCE_PATH),
        }
        assert digest == runner.SOURCE_SHA and cases == reg.cases
        assert train == reg.train and training == reg.training
        events.append(("legacy_gpu", digest))

    monkeypatch.setattr(runner.v1, "run_gpu", gpu)
    monkeypatch.setattr(runner.v1, "sha256", lambda path: "a" * 64)
    writes = []
    monkeypatch.setattr(runner.v1, "write_json", lambda path, value: writes.append((path, value)))
    runner.run_gpu(reg, {}, {}, *([None] * 6))
    assert events == [
        ("revalidate", "gpu"),
        ("legacy_gpu", runner.SOURCE_SHA),
        ("revalidate", "gpu"),
    ]
    assert writes == [
        (runner.ROOT / reg.config["logdir"] / "v2_completion.json", runner.completion_binding(reg))
    ]
    assert writes[0][1]["v2_config_sha256"] == reg.digest


def test_failed_gpu_preflight_never_delegates(registration, monkeypatch):
    reg = load_fixture()
    monkeypatch.setattr(runner, "verify_cpu", lambda *a: (_ for _ in ()).throw(ValueError("audit")))
    monkeypatch.setattr(runner.v1, "run_gpu", lambda *a: pytest.fail("GPU was reached"))
    with pytest.raises(ValueError, match="audit"):
        runner.run_gpu(reg, {}, {}, *([None] * 6))


def test_stage_lock_keeps_exclusive_nonblocking_guard(registration, monkeypatch):
    reg = load_fixture()

    class Lock(io.StringIO):
        def fileno(self):
            return 123

    locks = []
    monkeypatch.setattr(Path, "open", lambda *a, **kw: Lock())
    monkeypatch.setattr(runner.fcntl, "flock", lambda fd, flags: locks.append(flags))

    with runner.stage_lock(reg):
        assert locks == [runner.fcntl.LOCK_EX | runner.fcntl.LOCK_NB]


def test_report_is_explicitly_unsupported_before_any_artifact_access(monkeypatch):
    monkeypatch.setattr(runner, "load_registration", lambda *a: pytest.fail("Artifacts were read"))
    with pytest.raises(NotImplementedError, match="separately registered"):
        runner.main(["--config", "/virtual/v2.json", "--sha256", "2" * 64, "--mode", "report"])


def test_template_cli_only_prints_proposal(monkeypatch, capsys):
    monkeypatch.setattr(
        runner, "load_registration", lambda *a: pytest.fail("Execution was reached")
    )
    runner.main(["--print-registration-template"])
    value = json.loads(capsys.readouterr().out)
    assert value["source_config"] == runner.SOURCE
    assert value["path_mapping"] == runner.PATH_MAPPING
    assert len(value["implementation"]) == 2
