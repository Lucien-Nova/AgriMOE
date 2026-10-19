import importlib.util
import json
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "run_w35_native_dense_fallback_gpu5.py"
)
_SPEC = importlib.util.spec_from_file_location("w35_native_dense_fallback", _MODULE_PATH)
runner = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(runner)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n")


def row(sample_id: str, image_sha: str, image_path: Path) -> dict:
    return {
        "sample_id": sample_id,
        "image_sha256": image_sha,
        "image_path": str(image_path),
        "question": "Is this leaf healthy or diseased?",
        "dataset": "PlantExpertVQA",
        "source_category": "General Health Assessment",
        "answer_mode": "short",
        "split": "train",
    }


def make_config(tmp_path: Path, *, primary_action: str = runner.FALLBACK_ACTION) -> dict:
    primary = tmp_path / "primary"
    fallback = tmp_path / "fallback"
    output = tmp_path / "output"
    model_root = tmp_path / "model"
    model_root.mkdir()
    (model_root / "config.json").write_text("official")

    primary_rows = {
        "fit": [row("primary-fit", "1" * 64, tmp_path / "primary-fit.jpg")],
        "validation": [row("primary-val", "2" * 64, tmp_path / "primary-val.jpg")],
    }
    fallback_rows = {
        "fit": [row("fallback-fit", "3" * 64, tmp_path / "fallback-fit.jpg")],
        "validation": [row("fallback-val", "4" * 64, tmp_path / "fallback-val.jpg")],
    }
    for current in [*primary_rows.values(), *fallback_rows.values()]:
        for record in current:
            image_path = Path(record["image_path"])
            image_path.write_bytes(record["image_sha256"].encode())
            record["image_sha256"] = runner.sha256_file(image_path)
    for name, rows in primary_rows.items():
        write_json(
            primary / f"{name}_public.json", {"status": "TRAIN_ONLY_PUBLIC", "records": rows}
        )
    for name, rows in fallback_rows.items():
        write_json(
            fallback / f"{name}_public.json", {"status": "TRAIN_ONLY_PUBLIC", "records": rows}
        )
        write_json(
            fallback / f"{name}_references.json",
            {
                "status": "TRAIN_ONLY_REFERENCES",
                "records": [{"sample_id": r["sample_id"], "answer": "healthy"} for r in rows],
            },
        )
    manifest_files = {
        path.name: runner.sha256_file(path)
        for path in fallback.iterdir()
        if path.name.endswith(".json")
    }
    write_json(
        fallback / "manifest.json",
        {
            "status": "W35_NATIVE_DENSE_FALLBACK_SPLIT_FROZEN",
            "file_sha256": manifest_files,
            "test_forwards": 0,
            "development_forwards": 0,
        },
    )
    write_json(
        primary / "pilot_report.json",
        {
            "status": runner.PILOT_STATUS,
            "promote": False,
            "next_action": primary_action,
        },
    )
    return {
        "status": runner.STATUS,
        "test_allowed": False,
        "seed": 20261004,
        "gpu_uuid": runner.GPU5_UUID,
        "minimum_free_mib": 30000,
        "memory_fraction": 0.65,
        "smoke_steps": 2,
        "epochs": 1,
        "batch_size": 1,
        "gradient_accumulation": 8,
        "fixed_train_rows": 192,
        "learning_rate": 1e-5,
        "model_root": str(model_root),
        "official_model_files": {"config.json": runner.sha256_file(model_root / "config.json")},
        "primary_output": str(primary),
        "fallback_split_dir": str(fallback),
        "output": str(output),
        "lora": {"rank": 16, "alpha": 32, "dropout": 0.0, "target_modules": ["q_proj"]},
    }


def test_primary_gate_is_exact_and_fail_closed(tmp_path):
    config = make_config(tmp_path, primary_action="INDEPENDENT_CONFIRMATION_REQUIRED")
    with pytest.raises(PermissionError, match="Native fallback requires"):
        runner.load_primary_gate(config)


def test_public_rows_cannot_contain_answers_or_non_train_partitions(tmp_path):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    value = row("x", "a" * 64, image)
    value["answer"] = "healthy"
    path = tmp_path / "public.json"
    write_json(path, {"status": "TRAIN_ONLY_PUBLIC", "records": [value]})
    with pytest.raises(PermissionError, match="reference answer"):
        runner.load_public_records(path, label="public")
    value.pop("answer")
    value["split"] = "development"
    write_json(path, {"status": "TRAIN_ONLY_PUBLIC", "records": [value]})
    with pytest.raises(PermissionError, match="non-Train"):
        runner.load_public_records(path, label="public")


def test_partition_identity_checks_fallback_and_primary_sha_disjointness(tmp_path):
    config = make_config(tmp_path)
    audit = runner.verify_partition_identity(config, verify_images=True)
    assert audit["fallback"]["fit"]["record_count"] == 1
    assert audit["primary"]["validation"]["record_count"] == 1

    fallback_validation = Path(config["fallback_split_dir"]) / "validation_public.json"
    payload = json.loads(fallback_validation.read_text())
    primary_validation = json.loads(
        (Path(config["primary_output"]) / "validation_public.json").read_text()
    )
    payload["records"][0]["image_sha256"] = primary_validation["records"][0]["image_sha256"]
    write_json(fallback_validation, payload)
    manifest_path = Path(config["fallback_split_dir"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["file_sha256"]["validation_public.json"] = runner.sha256_file(fallback_validation)
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="overlaps primary"):
        runner.verify_partition_identity(config)


def test_audit_writes_cpu_only_completion_with_immutable_config_sha(tmp_path):
    config = make_config(tmp_path)
    config_sha = "b" * 64
    result = runner.run_audit(config, config_sha)
    output = Path(config["output"])
    assert result["gpu_model_forwards"] == 0
    assert result["test_forwards"] == 0
    assert json.loads((output / "finished.json").read_text())["config_sha256"] == config_sha
    assert not (output / "pilot_report.json").exists()


def test_audit_does_not_create_success_artifacts_when_primary_gate_fails(tmp_path):
    config = make_config(tmp_path, primary_action="STOP")
    with pytest.raises(PermissionError):
        runner.run_audit(config, "c" * 64)
    assert not Path(config["output"]).exists()


def test_contract_requires_fixed_fallback_budget(tmp_path):
    config = make_config(tmp_path)
    config["learning_rate"] = 2e-5
    with pytest.raises(PermissionError, match="learning_rate"):
        runner.validate_config(config)


def test_gpu_query_selects_physical_gpu5_even_with_all_devices_visible(monkeypatch):
    def fake_output(command, text=True):
        if "--query-gpu=uuid,memory.free" in command:
            return "GPU-other, 1000\n" + runner.GPU5_UUID + ", 32000\n"
        return runner.GPU5_UUID + ", 123\n"

    monkeypatch.setattr(runner.subprocess, "check_output", fake_output)
    assert runner._gpu_query() == (runner.GPU5_UUID, 32000, [123])
