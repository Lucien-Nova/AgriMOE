from __future__ import annotations

import copy
from collections import Counter
from types import SimpleNamespace

import pytest

from scripts import prepare_agrimoe_balanced_expansion_pilot as pilot


def record(i: int, task: int = 1, mode: str = "short", group: str | None = None) -> dict:
    return {"dataset": "CDDM", "sample_id": f"id{i}", "question_id": f"q{i}",
            "visual_group_id": group or f"g{i}", "task_id": task, "answer_mode": mode}


def test_stable_round_robin_and_unique_groups() -> None:
    rows = [record(i, task=i % 2, mode="short" if i % 2 else "generation") for i in range(30)]
    rows.append(record(100, group="g0"))
    chosen = pilot.select_records(rows, {"CDDM": 20}, 20261012)
    assert chosen == pilot.select_records(list(reversed(rows)), {"CDDM": 20}, 20261012)
    assert len({r["visual_group_id"] for r in chosen}) == 20
    assert [r["task_id"] for r in chosen] == [0, 1] * 10


def test_reject_insufficient_unique_visual_groups() -> None:
    with pytest.raises(ValueError, match="insufficient"):
        pilot.select_records([record(0), record(1, group="g0")], {"CDDM": 2}, 20261012)


@pytest.mark.parametrize("quotas", [{"CDDM": 8, "PlantExpertVQA": 8},
                                   {"CDDM": 8, "PlantExpertVQA": 8, "SICKLE": 6, "WHU-Hi": 4}])
def test_dataset_round_robin_preserves_quotas_and_internal_order(quotas: dict) -> None:
    rows = []
    for dataset in quotas:
        for i in range(20):
            row = record(i, task=i % 2)
            row.update(dataset=dataset, sample_id=f"{dataset}:{i}",
                       question_id=f"{dataset}:q{i}", visual_group_id=f"{dataset}:g{i}")
            rows.append(row)
    chosen = pilot.select_records(rows, quotas, 20261012)
    assert dict(Counter(r["dataset"] for r in chosen)) == quotas
    expected_order = [dataset for i in range(max(quotas.values())) for dataset, quota in quotas.items() if i < quota]
    assert [r["dataset"] for r in chosen] == expected_order
    assert chosen == pilot.select_records(list(reversed(rows)), quotas, 20261012)
    for dataset, quota in quotas.items():
        within = [r for r in chosen if r["dataset"] == dataset]
        assert within == pilot.select_records(rows, {dataset: quota}, 20261012)
        assert [r["task_id"] for r in within] == [0, 1] * (quota // 2)


def test_atomic_output_files(tmp_path) -> None:
    import torch

    pilot.atomic_write_json(tmp_path / "audit.json", {"passed": True})
    pilot.atomic_torch_save(tmp_path / "train_pack.pt", {arm: [] for arm in pilot.MIXTURES})
    assert pilot.read_json(tmp_path / "audit.json") == {"passed": True}
    assert list(torch.load(tmp_path / "train_pack.pt", weights_only=False)) == list(pilot.MIXTURES)
    assert not list(tmp_path.glob("*.tmp"))


class IdentityOnly:
    stage2 = SimpleNamespace(sample_id="cal-id", pair_id="cal-pair")

    def __getattr__(self, name: str):
        raise AssertionError(f"must not read calibration {name}")


@pytest.mark.parametrize("field,value", [("sample_id", "cal-id"), ("visual_group_id", "cal-pair")])
def test_calibration_overlap_without_answers(field: str, value: str) -> None:
    ids = pilot.calibration_identities([IdentityOnly()])
    row = record(0)
    pilot.check_no_calibration_overlap([row], ids)
    row[field] = value
    with pytest.raises(ValueError, match="calibration identity overlap"):
        pilot.check_no_calibration_overlap([row], ids)


def test_formal_dataset_identity() -> None:
    sample = SimpleNamespace(stage2=SimpleNamespace(sample_id="cddm::s", pair_id="cddm::image::p",
                                                   semantics=SimpleNamespace(task_id=5)), answer_mode="generation")
    assert pilot.formal_record(sample, 3)["dataset"] == "CDDM"
    sample.stage2.pair_id = "plantexpertvqa::p"
    with pytest.raises(ValueError, match="inconsistent"):
        pilot.formal_record(sample, 3)


def test_registered_config_and_boundary() -> None:
    config = pilot.read_json(pilot.DEFAULT_CONFIG)
    pilot.validate_config(config)
    changed = copy.deepcopy(config)
    changed["mixtures"]["control_original_mix"]["CDDM"] -= 1
    with pytest.raises(ValueError, match="budget"):
        pilot.validate_config(changed)
    changed = copy.deepcopy(config)
    changed["data_boundary"]["parameter_updates_from"] = ["calibration"]
    with pytest.raises(ValueError, match="Train-only"):
        pilot.validate_config(changed)


def test_verify_sha_and_refuse_existing_output(tmp_path, monkeypatch) -> None:
    file = tmp_path / "source"
    file.write_text("test")
    assert pilot.verified_file({"path": str(file), "sha256": pilot.sha256_file(file)}, "source") == file
    with pytest.raises(ValueError, match="SHA-256"):
        pilot.verified_file({"path": str(file), "sha256": "bad"}, "source")
    config = pilot.read_json(pilot.DEFAULT_CONFIG)
    config["outputs"]["data_dir"] = str(tmp_path)
    monkeypatch.setattr(pilot, "read_json", lambda _: config)
    with pytest.raises(FileExistsError, match="overwrite"):
        pilot.prepare(file)


def test_visual_payload_alignment() -> None:
    row = record(0)
    row.update(chunk="shard_00-00000", offset=0, manifest_sha256="manifest")
    sample = SimpleNamespace(stage2=SimpleNamespace(sample_id=row["sample_id"], pair_id=row["visual_group_id"],
                                                   semantics=SimpleNamespace(task_id=1)), answer_mode="short")
    payload = {"name": row["chunk"], "manifest_sha256": "manifest", "samples": [sample],
               "metadata": [{key: row[key] for key in pilot.IDENTITY_FIELDS}], "question_ids": ["q0"]}
    pilot.verify_payload(payload, [row], {"record_count": 1})
    payload["question_ids"] = ["wrong"]
    with pytest.raises(ValueError, match="alignment"):
        pilot.verify_payload(payload, [row], {"record_count": 1})
