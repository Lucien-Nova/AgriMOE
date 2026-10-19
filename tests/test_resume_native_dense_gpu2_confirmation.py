import json
from pathlib import Path

import pytest

from scripts import resume_native_dense_gpu2_confirmation as worker


def write(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    rows = [
        {"sample_id": str(i), "image_sha256": str(i), "public_subtype": "health"}
        for i in range(400)
    ]
    records = [{"sample_id": r["sample_id"], "prediction": "immutable"} for r in rows]
    write(
        source / "native_predictions.json", {"status": "SEALED_REFERENCE_FREE", "records": records}
    )
    donors = worker.core.original.blind_donors(rows, 42)
    write(
        source / "donors.json",
        {
            "recipient_ids": [r["sample_id"] for r in rows],
            "donor_ids": [rows[i]["sample_id"] for i in donors],
        },
    )
    write(source / "adapted_checkpoint.json", {"records": records[:169]})
    monkeypatch.setattr(
        worker.core,
        "INITIAL",
        {
            "native_predictions.json": worker.digest(source / "native_predictions.json"),
            "donors.json": worker.digest(source / "donors.json"),
        },
    )
    config = {
        "source_output": "source",
        "output": "destination",
        "source_files": {
            "adapted_checkpoint.json": worker.digest(source / "adapted_checkpoint.json")
        },
        "engineering_replay": {"sha256": "replay"},
        "seed": 42,
    }
    replay = {"results": {"native_lora": {"frozen_weight_fingerprint_sha256": "a" * 64}}}
    worker.initialize(config, "registered", records[:169])
    return config, replay, rows, records, tmp_path / "destination", source


def test_initialization_preserves_native_bytes_and169_prefix(state):
    config, replay, rows, records, out, source = state
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    _, _, predictions = worker.state(config, "registered", rows, replay)
    assert list(predictions) == ["native"]
    assert (out / "native_predictions.json").read_bytes() == (
        source / "native_predictions.json"
    ).read_bytes()
    assert (
        worker.checkpoint(out / "adapted_checkpoint.json", config, "registered", "adapted", rows)
        == records[:169]
    )
    worker.initialize(config, "registered", records[:169])
    assert before == {p.name: p.read_bytes() for p in source.iterdir()}


def test_rehashed_imported_prefix_still_cannot_change(state):
    config, _, rows, _, out, _ = state
    p = out / "adapted_checkpoint.json"
    v = worker.core.read_json(p)
    v["records"][0]["prediction"] = "changed"
    v["records_sha256"] = worker.core.records_hash(v["records"])
    write(p, v)
    with pytest.raises(ValueError, match="prefix changed"):
        worker.checkpoint(p, config, "registered", "adapted", rows)


def test_references_before_seal_rejected(state):
    config, replay, rows, _, out, _ = state
    write(out / "progress.json", {"references_read": True})
    with pytest.raises(PermissionError, match="before seal"):
        worker.state(config, "registered", rows, replay)


def test_checkpoint_order_and_source_hash_required(state):
    config, _, rows, _, out, source = state
    p = out / "adapted_checkpoint.json"
    v = worker.core.read_json(p)
    v["records"].reverse()
    v["records_sha256"] = worker.core.records_hash(v["records"])
    write(p, v)
    with pytest.raises(ValueError, match="ID/order"):
        worker.checkpoint(p, config, "registered", "adapted", rows)


def test_exclusive_gpu_registration_before_artifact_read(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "other")
    monkeypatch.setattr(worker.core, "checked", lambda *a: pytest.fail("Artifact read"))
    with pytest.raises(PermissionError):
        worker.validate_config({})


def test_completed_arm_requires_replay_weight_fingerprint(state):
    config, replay, rows, records, out, _ = state
    v = {
        "status": "SEALED_REFERENCE_FREE",
        "records": records,
        "records_sha256": worker.core.records_hash(records),
        "identity": worker.identity(config, "registered"),
        "frozen_weight_fingerprint_sha256": "wrong",
    }
    write(out / "adapted_predictions.json", v)
    with pytest.raises(ValueError, match="provenance/weights/digest"):
        worker.state(config, "registered", rows, replay)


def test_full_resume_uses169_prefix_and_seals_before_reference_access(state, monkeypatch):
    import torch
    from types import SimpleNamespace
    from scripts import native_bf16_resident as loader
    from scripts.native_streaming_frozen_guard import FrozenStreamingGuard

    config, replay, rows, records, out, source = state
    config.update({"memory_fraction": 0.4, "hardware_amendment": {"mixed_hardware": True}})
    model = torch.nn.Linear(2, 2).requires_grad_(False).eval()
    replay["results"]["native_lora"]["frozen_weight_fingerprint_sha256"] = FrozenStreamingGuard(
        model
    ).sha256
    monkeypatch.setattr(worker, "validate_config", lambda c: ({}, replay))
    monkeypatch.setattr(
        worker.source_entry,
        "frozen_inputs",
        lambda c: (
            {"model_root": "/fake/model", "adapter_dir": "/fake/adapter"},
            {"files": {"references": {"path": "fake_refs"}}},
            rows,
        ),
    )
    monkeypatch.setattr(worker, "source_records", lambda *a: records[:169])
    monkeypatch.setattr(worker.transport, "resource_gate", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        loader, "load_native_bf16_resident", lambda *a: SimpleNamespace(model=model)
    )
    calls = []

    def generate(adapter, public, values, save, *, no_image, donors):
        calls.append((len(values), no_image, donors))
        for row in public[len(values) :]:
            values.append({"sample_id": row["sample_id"], "prediction": "new"})
            save(values)

    monkeypatch.setattr(worker.core, "generate_resume", generate)
    reference = out.parent / "fake_refs.json"
    write(reference, {"records": [{"sample_id": r["sample_id"]} for r in rows]})
    opened = []

    def artifact(spec):
        assert spec["path"] == "fake_refs"
        assert (out / "prediction_seal.json").exists()
        worker.core.validate_seal(
            out,
            {
                a: worker.core.read_json(out / f"{a}_predictions.json")["records"]
                for a in worker.core.ARMS
            },
        )
        opened.append(True)
        return reference

    monkeypatch.setattr(worker, "artifact", artifact)
    monkeypatch.setattr(worker.core, "confirmation_result", lambda *a: {"passed": True})
    original = source.joinpath("native_predictions.json").read_bytes()
    worker.run(config, "registered")
    assert [c[0] for c in calls] == [169, 0, 0]
    assert [c[1] for c in calls] == [False, True, False]
    assert calls[-1][2] == worker.core.original.blind_donors(rows, config["seed"])
    assert opened == [True]
    assert worker.core.read_json(out / "adapted_predictions.json")["records"][:169] == records[:169]
    assert source.joinpath("native_predictions.json").read_bytes() == original
    assert worker.core.read_json(out / "progress.json")["phase"] == "FINISHED"
    assert (
        worker.core.read_json(out / "confirmation_report.json")["candidate_only_not_final_model"]
        is True
    )
    with pytest.raises(FileExistsError, match="already completed"):
        worker.run(config, "registered")
