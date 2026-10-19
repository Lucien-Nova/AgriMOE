from copy import deepcopy

import pytest

from scripts import replay_agrimoe_task_isolation_v1 as replay


def payload(prediction):
    rows = [{"sample_id": f"source::{index}", "task": f"source::task{index}",
             "prediction": prediction} for index in range(6)]
    return {"status": "SEALED", "ordered_id_hash": replay.audit.id_hash([row["sample_id"] for row in rows]),
            "rows": rows}


def test_route_uses_task_only_and_never_mutates():
    parent, adapted = payload("parent"), payload("adapted")
    before = deepcopy((parent, adapted))
    routed, provenance = replay.route_predictions(parent, adapted)
    assert [row["prediction"] for row in routed["rows"]] == ["adapted", "parent"] + ["adapted"] * 4
    assert [row["bank"] for row in provenance] == ["adapted", "parent"] + ["adapted"] * 4
    assert (parent, adapted) == before
    for row in parent["rows"]:
        row["prediction"] = "not an accuracy signal"
    assert replay.route_predictions(parent, adapted)[1] == provenance


@pytest.mark.parametrize("task", ["task1", "source::task6", "source::task-1", "source::taskTrue", None, 1])
def test_invalid_task_fails(task):
    with pytest.raises(ValueError):
        replay.task_id(task)


@pytest.mark.parametrize("mutation", ["duplicate", "order", "task", "reference", "hash", "unsealed", "empty"])
def test_bad_inputs_fail_closed(mutation):
    parent, adapted = payload("p"), payload("a")
    if mutation == "duplicate":
        adapted["rows"][1] = dict(adapted["rows"][0])
    elif mutation == "order":
        adapted["rows"].reverse()
        adapted["ordered_id_hash"] = replay.audit.id_hash([row["sample_id"] for row in adapted["rows"]])
    elif mutation == "task":
        adapted["rows"][0]["task"] = "source::task1"
    elif mutation == "reference":
        adapted["rows"][0]["reference"] = "forbidden"
    elif mutation == "hash":
        adapted["ordered_id_hash"] = "0" * 64
    elif mutation == "unsealed":
        adapted["status"] = "INCOMPLETE"
    elif mutation == "empty":
        adapted["rows"] = []
    with pytest.raises(ValueError):
        replay.route_predictions(parent, adapted)


def test_write_never_overwrites(tmp_path):
    path = tmp_path / "artifact.json"
    replay.write_new(path, {"first": True})
    with pytest.raises(FileExistsError):
        replay.write_new(path, {"first": False})


def test_run_seals_before_reading_any_scores(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    out = tmp_path / "replay"
    config = {"schema": "agrimoe.task_isolation.replay.v1", "rule": replay.RULE,
              "code": {}, "output_dir": str(out)}
    config_path = tmp_path / "config.json"
    replay.write_new(config_path, config)
    monkeypatch.setattr(replay, "verify_source", lambda config: source)
    rows = [{"sample_id": f"{('cddm' if index % 2 else 'plantexpertvqa')}::{index}",
             "task": f"{('cddm' if index % 2 else 'plantexpertvqa')}::task{index % 6}",
             "prediction": "correct"} for index in range(256)]
    rows[1]["task"] = "plantexpertvqa::task1"
    raw = {"status": "SEALED", "ordered_id_hash": replay.audit.id_hash([row["sample_id"] for row in rows]),
           "rows": rows}
    for name in ("parent_reference.json", "joint/predictions.json", "visual_margin/predictions.json"):
        (source / name).parent.mkdir(exist_ok=True)
        replay.write_new(source / name, raw)
    scored = [{**row, "reference": "correct", "token_f1": 1.0} for row in rows]
    for name in ("parent_scored.json", "joint/scored.json", "visual_margin/scored.json"):
        replay.write_new(source / name, scored)
    original_read = replay.audit.read_json

    def guarded_read(path):
        if path.name in ("parent_scored.json", "scored.json"):
            assert (out / "prediction_seal.json").is_file()
        return original_read(path)

    monkeypatch.setattr(replay.audit, "read_json", guarded_read)
    monkeypatch.setattr(replay.audit, "compare", lambda before, after: {})
    monkeypatch.setattr(replay.audit, "gate", lambda comparison: False)
    result = replay.run(config_path)
    assert result["new_model_inference"] is False
    assert result["promote"] is False
    assert result["fresh_generations"] == 0
    with pytest.raises(FileExistsError):
        replay.run(config_path)
