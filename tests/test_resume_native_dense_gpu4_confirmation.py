import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import resume_native_dense_gpu4_confirmation as worker


def write(path, payload):
    path.write_text(json.dumps(payload))


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    out = tmp_path / "confirmation"
    out.mkdir()
    rows = [
        {"sample_id": str(i), "public_subtype": "health", "image_sha256": str(i)} for i in range(4)
    ]
    records = [{"sample_id": r["sample_id"], "prediction": "Healthy"} for r in rows]
    write(out / "native_predictions.json", {"status": "SEALED_REFERENCE_FREE", "records": records})
    donors = worker.original.blind_donors(rows, 42)
    write(
        out / "donors.json",
        {
            "recipient_ids": [r["sample_id"] for r in rows],
            "donor_ids": [rows[i]["sample_id"] for i in donors],
        },
    )
    write(out / "inference_started.json", {"config_sha256": worker.CONFIG_SHA})
    write(
        out / "progress.json",
        {"phase": "FROZEN_CONFIRM_PREDICT", "arm": "native", "references_read": False,},
    )
    monkeypatch.setattr(
        worker, "INITIAL", {name: worker.digest(out / name) for name in worker.INITIAL}
    )
    monkeypatch.setattr(worker, "INITIAL_PROGRESS_SHA", worker.digest(out / "progress.json"))
    return {"output": "confirmation", "seed": 42}, rows, out, records


def arm(out, name, records):
    worker.atomic_json(
        out / f"{name}_predictions.json",
        {
            "status": "SEALED_REFERENCE_FREE",
            "records": records,
            "recovery_identity": worker.recovery_identity(),
            "records_sha256": worker.records_hash(records),
        },
    )


def receipt(out):
    worker.atomic_json(out / "streaming_resume.json", worker.recovery_identity())


def test_read_only_initial_validation_preserves_native(state):
    config, rows, out, records = state
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    _, _, predictions = worker.validate_state(config, rows)
    assert predictions == {"native": records}
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}


@pytest.mark.parametrize("name", ["surprise.json", "adapted_predictions.json", "references.json"])
def test_unknown_or_unregistered_output_rejected(state, name):
    config, rows, out, _ = state
    write(out / name, {})
    with pytest.raises(ValueError):
        worker.validate_state(config, rows)


def test_native_tamper_rejected(state):
    config, rows, out, _ = state
    with (out / "native_predictions.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="changed"):
        worker.validate_state(config, rows)


def test_atomic_immutable_write_never_overwrites(tmp_path):
    path = tmp_path / "native_predictions.json"
    worker.atomic_json(path, {"original": True})
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        worker.atomic_json(path, {"original": False})
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


@pytest.mark.parametrize("damage", ["order", "duplicate", "count", "type", "status"])
def test_prediction_contract_rejects_invalid_arm(state, damage):
    _, rows, _, records = state
    payload = {"status": "SEALED_REFERENCE_FREE", "records": records}
    if damage == "order":
        payload["records"] = records[::-1]
    elif damage == "duplicate":
        payload["records"] = [records[0]] * len(rows)
    elif damage == "count":
        payload["records"] = records[:-1]
    elif damage == "type":
        payload["records"][0]["prediction"] = None
    else:
        payload["status"] = "SCORED"
    with pytest.raises(ValueError):
        worker.prediction_records(payload, rows)


def test_checkpoint_prefix_and_digest_and_identity(state):
    _, rows, out, records = state
    path = out / "adapted_checkpoint.json"
    payload = worker.checkpoint_payload("adapted", records[:2])
    write(path, payload)
    assert worker.load_checkpoint(path, "adapted", rows) == records[:2]
    payload["records"][0]["prediction"] = "tampered"
    write(path, payload)
    with pytest.raises(ValueError, match="digest"):
        worker.load_checkpoint(path, "adapted", rows)
    payload = worker.checkpoint_payload("adapted", records[:2])
    payload["loader_sha256"] = "other"
    write(path, payload)
    with pytest.raises(ValueError, match="implementation"):
        worker.load_checkpoint(path, "adapted", rows)


def test_checkpoint_wrong_arm_and_reference_flag_rejected(state):
    _, rows, out, records = state
    path = out / "adapted_checkpoint.json"
    payload = worker.checkpoint_payload("adapted_no_image", records[:1])
    write(path, payload)
    with pytest.raises(ValueError, match="arm/reference"):
        worker.load_checkpoint(path, "adapted", rows)
    payload = worker.checkpoint_payload("adapted", records[:1])
    payload["references_read"] = True
    write(path, payload)
    with pytest.raises(ValueError, match="arm/reference"):
        worker.load_checkpoint(path, "adapted", rows)


def test_references_flag_or_scoring_before_seal_rejected(state):
    config, rows, out, _ = state
    receipt(out)
    write(out / "progress.json", {"references_read": True})
    with pytest.raises(PermissionError, match="before seal"):
        worker.validate_state(config, rows)
    write(out / "progress.json", {"references_read": False})
    write(out / "scoring_started.json", {"config_sha256": worker.CONFIG_SHA})
    with pytest.raises(PermissionError, match="before four-arm"):
        worker.validate_state(config, rows)


def test_incomplete_arms_never_open_references(state, monkeypatch):
    config, rows, out, _ = state
    receipt(out)
    monkeypatch.setattr(worker.original, "checked", lambda spec: pytest.fail("References opened"))
    with pytest.raises(PermissionError, match="incomplete"):
        worker.seal_and_score(config, {}, rows, out, [])
    assert not (out / "prediction_seal.json").exists()


def test_seal_precedes_reference_read_and_report_is_one_use(state, monkeypatch):
    config, rows, out, records = state
    receipt(out)
    for name in worker.ARMS[1:]:
        arm(out, name, records)
    reference = out.parent / "fake_references.json"
    write(reference, {"records": [{"sample_id": r["sample_id"]} for r in rows]})
    cohort = {"files": {"references": {"path": str(reference)}}}

    def checked(spec):
        assert (out / "prediction_seal.json").exists()
        assert (out / "scoring_started.json").exists()
        assert worker.read_json(out / "progress.json")["references_read"] is True
        worker.validate_seal(out, {a: records for a in worker.ARMS})
        return reference

    monkeypatch.setattr(worker.original, "checked", checked)
    monkeypatch.setattr(worker, "confirmation_result", lambda *a: {"passed": False})
    worker.seal_and_score(config, cohort, rows, out, [])
    assert worker.read_json(out / "confirmation_report.json")["passed"] is False
    assert worker.read_json(out / "progress.json")["phase"] == "FINISHED"
    with pytest.raises(FileExistsError, match="not be scored again"):
        worker.seal_and_score(config, cohort, rows, out, [])
    worker.validate_state(config, rows)
    (out / "adapted_predictions.json").write_text(
        (out / "adapted_predictions.json").read_text() + " "
    )
    with pytest.raises(ValueError, match="seal digest"):
        worker.validate_state(config, rows)


def test_resource_gate_disallows_shared_gpu_without_killing_processes(monkeypatch):
    from scripts import run_w35_native_dense_fallback_gpu5 as resources

    def require(config):
        assert config["shared_gpu_allowed"] is False
        raise RuntimeError("GPU5 has foreign processes: [123]")

    monkeypatch.setattr(resources, "require_gpu5", require)
    with pytest.raises(worker.original.ResourceUnavailable, match="foreign processes"):
        worker.resource_gate({"shared_gpu_allowed": True})


def test_run_wait_does_not_load_model_or_modify_outputs(state, monkeypatch):
    import agrimoe.models.language.native_bf16_streaming as loader

    config, rows, out, records = state
    monkeypatch.setattr(
        worker, "preflight", lambda: (config, {}, {}, rows, out, [], {"native": records},)
    )

    def unavailable(config):
        raise worker.original.ResourceUnavailable("Occupied")

    monkeypatch.setattr(worker, "resource_gate", unavailable)
    monkeypatch.setattr(loader, "load_native_bf16_streaming", lambda *a: pytest.fail("GPU load"))
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(worker.original.ResourceUnavailable):
        worker.run()
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}


def test_generate_resume_skips_prefix_and_keeps_original_wrong_image_indices(monkeypatch):
    import torch
    from PIL import Image
    from scripts import native_dense_joint_pilot_gpu5 as pilot

    rows = [
        {"sample_id": str(i), "image_path": f"/fake/{i}", "image_sha256": str(i)} for i in range(4)
    ]
    seen_images = []
    seen_generate = []
    monkeypatch.setattr(pilot, "prompt_for", lambda row: SimpleNamespace(system="s", user="u"))
    monkeypatch.setattr(worker, "digest", lambda path: path.name)

    class FakeImage:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def convert(self, mode):
            return self

        def copy(self):
            return self

    def open_image(path):
        seen_images.append(path)
        return FakeImage()

    monkeypatch.setattr(Image, "open", open_image)

    class Processor:
        def apply_chat_template(self, *args, **kwargs):
            return "request"

        def __call__(self, *args, **kwargs):
            return {"input_ids": torch.tensor([[1, 2]])}

        def batch_decode(self, *args, **kwargs):
            return ["new"]

    class Model:
        def generate(self, **kwargs):
            seen_generate.append(kwargs)
            return torch.tensor([[1, 2, 3]])

    adapter = SimpleNamespace(processor=Processor(), model=Model(), device="cpu")
    prefix = [{"sample_id": str(i), "prediction": "archived"} for i in range(2)]
    checkpoints = []
    records = worker.generate_resume(
        adapter, rows, prefix, lambda values: checkpoints.append(list(values)), donors=[1, 2, 3, 0],
    )
    assert seen_images == ["/fake/3", "/fake/0"]
    assert records[:2] == [{"sample_id": str(i), "prediction": "archived"} for i in range(2)]
    assert [len(c) for c in checkpoints] == [3, 4]
    assert all(k["max_new_tokens"] == 96 and k["do_sample"] is False for k in seen_generate)


def test_report_metrics_and_gates_match_frozen_implementation():
    rows = [
        {"sample_id": str(i), "public_subtype": t, "asked_crop": "cherry"}
        for i, t in enumerate(["health", "health", "direct", "direct", "named", "named"])
    ]
    refs = {
        str(i): {"answer": a, "semantic_label": a, "crop_label": "cherry"}
        for i, a in enumerate(["healthy", "diseased", "tomato", "apple", "yes", "no"])
    }
    outputs = {
        "native": ["Healthy", "Healthy", "Corn", "Corn", "No", "No"],
        "adapted": ["Healthy", "Diseased", "Tomato", "Apple", "Yes", "No"],
        "adapted_no_image": ["Healthy", "Healthy", "Corn", "Corn", "No", "No"],
        "adapted_wrong_image": ["Healthy", "Healthy", "Corn", "Corn", "No", "No"],
    }
    predictions = {
        a: [{"sample_id": str(i), "prediction": p} for i, p in enumerate(values)]
        for a, values in outputs.items()
    }
    metrics, gates = worker.original.score(rows, refs, predictions, 42)
    result = worker.confirmation_result(
        rows, refs, predictions, [1, 0, 3, 2, 5, 4], {"seed": 42}, worker.CONFIG_SHA
    )
    assert result["gates"] == gates
    for key, value in metrics.items():
        assert result["metrics"][key] == value
    assert result["passed"] is all(gates.values())


def test_later_arm_before_adapted_rejected(state):
    config, rows, out, records = state
    receipt(out)
    arm(out, "adapted_no_image", records)
    with pytest.raises(ValueError, match="sequential recovery prefix"):
        worker.validate_state(config, rows)


def test_interrupted_run_resumes_saved_sample_and_never_generates_native(state, monkeypatch):
    import torch
    import agrimoe.models.language.native_bf16_streaming as loader

    config, rows, out, native = state
    config["memory_fraction"] = 0.4
    freeze = {"model_root": "/model", "adapter_dir": "/adapter"}

    def preflight():
        directory, donors, predictions = worker.validate_state(config, rows)
        return config, freeze, {}, rows, directory, donors, predictions

    monkeypatch.setattr(worker, "preflight", preflight)
    monkeypatch.setattr(worker, "resource_gate", lambda c: None)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    model = torch.nn.Linear(2, 2).requires_grad_(False).eval()
    monkeypatch.setattr(
        loader, "load_native_bf16_streaming", lambda *a: SimpleNamespace(model=model)
    )
    calls = []
    interrupt = [True]

    def generate(adapter, public, records, save, *, no_image, donors):
        calls.append((len(records), no_image, donors))
        for row in public[len(records) :]:
            records.append({"sample_id": row["sample_id"], "prediction": "new"})
            save(records)
            if interrupt[0]:
                interrupt[0] = False
                raise RuntimeError("Simulated interruption after durable checkpoint")

    monkeypatch.setattr(worker, "generate_resume", generate)
    sealed = []
    monkeypatch.setattr(worker, "seal_and_score", lambda *args: sealed.append(args))
    before = (out / "native_predictions.json").read_bytes()
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        worker.run()
    assert len(worker.load_checkpoint(out / "adapted_checkpoint.json", "adapted", rows)) == 1
    worker.run()
    assert [c[0] for c in calls] == [0, 1, 0, 0]
    assert [c[1] for c in calls] == [False, False, True, False]
    assert calls[-1][2] == worker.original.blind_donors(rows, 42)
    assert (out / "native_predictions.json").read_bytes() == before
    assert set(worker.validate_state(config, rows)[2]) == set(worker.ARMS)
    assert len(sealed) == 1
    worker.run()
    assert len(calls) == 4  # All complete arms are reused, never regenerated.
