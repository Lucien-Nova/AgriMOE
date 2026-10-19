from types import SimpleNamespace

import pytest

from scripts import audit_agrimoe_plant_supervision_v1 as audit


def sample(i, answer="Grape", task=1, dataset="plant", question="Identify?", group=None):
    return SimpleNamespace(stage2=SimpleNamespace(sample_id=f"{dataset}::{i}", pair_id=group,
                           semantics=SimpleNamespace(task_id=task)), question=question, answer=answer,
                           answer_mode="generation", options=(), valid_letters=())


def test_hash(tmp_path):
    p = tmp_path / "input.json"
    p.write_text('{}')
    assert audit.checked({"path": str(p), "sha256": audit.digest(p)}) == p
    with pytest.raises(ValueError, match="hash mismatch"):
        audit.checked({"path": str(p), "sha256": "0" * 64})


@pytest.mark.parametrize("split", ["test", "native", "unknown"])
def test_unknown_cache_split_rejected_before_access(split):
    with pytest.raises(ValueError, match="split"):
        audit.validate_cache({"format_version": 1, "provenance": {}, "train": [], "calibration": [], split: []})


def test_no_test_provenance():
    cache = {"format_version": 1, "provenance": {"selection": {"sealed_test_used": True}},
             "train": [None] * 23999, "calibration": [None] * 2283}
    with pytest.raises(ValueError, match="no-Test"):
        audit.validate_cache(cache)


def test_identity_order_and_latest_prepare():
    train = [sample(i) for i in range(512)]
    dev = [sample(i + 512) for i in range(256)]
    ti, di = [audit.sid(s) for s in train], [audit.sid(s) for s in dev]
    prepared = {"train_ids": ti, "calibration_ids": di, "train_id_sha256": audit.identity(ti),
                "calibration_id_sha256": audit.identity(di)}
    result = {k: v for k, v in prepared.items() if k.endswith('sha256')}
    seal = {"cohort_id_sha256": audit.identity(di)}
    audit.validate_ids(train, dev, prepared, seal, result)
    with pytest.raises(ValueError, match="ordered IDs"):
        audit.validate_ids(train[::-1], dev, prepared, seal, result)


def test_seen_is_full_normalized_answer_same_dataset_task():
    counts = audit.seen_counts([sample(0, "This is Tomato."), sample(1, "this IS tomato!"),
                                sample(2, "Tomato", task=0), sample(3, "Tomato", dataset="other")])
    assert counts[("plant", "this is tomato")] == 2
    assert counts[("plant", "tomato")] == 0
    assert counts[("other", "tomato")] == 1
    assert audit.stripped("This is Tomato.") == "tomato"
    assert audit.scores("Tomato", "This is Tomato.")["normalized_em"] == 0


def test_raw_classes_and_concentration():
    rows = [sample(0, "Grape"), sample(1, "Grape"), sample(2, "This is Grape"),
            sample(3, "Tomato", dataset="other"), sample(4, "No", task=0)]
    d = audit.distributions(rows)
    assert d["plant"]["raw_answer"]["count"] == 3
    assert d["plant"]["raw_answer"]["top1_concentration"] == 2 / 3
    assert d["plant"]["normalized_answer"]["unique"] == 2
    assert d["plant"]["prefix_stripped_descriptive_only"]["top1_concentration"] == 1
    assert d["other"]["raw_answer"]["top1_answer"] == "Tomato"


def test_multi_answer_visual_not_automatically_conflict():
    rows = [sample(0, "Grape", group="image"), sample(1, "Yes", question="Healthy?", group="image"),
            sample(2, "No", task=0, question="Healthy?", group="image")]
    c = audit.collisions(rows)["plant::task1"]
    assert c["visual_multiple_normalized_answers"] == 1
    assert c["visual_same_contract_answer_disagreement_groups"] == 0
    rows.append(sample(3, "Tomato", group="image"))
    c = audit.collisions(rows)["plant::task1"]
    assert c["visual_same_contract_answer_disagreement_groups"] == 1
    assert c["question_same_contract_answer_disagreement_groups"] == 1


def test_features_are_literal_not_semantic_verdict():
    f = audit.string_features("This image shows tomato leaves. Grape spots!")
    assert f["sentence_count"] == 2 and f["multiple_species_tokens"]
    assert f["species_token_counts"] == {"grape": 1, "tomato": 1}
    assert f["description_cue"]
    assert audit.string_features("Grape")["description_cue"] is False
    assert audit.scores("Grape", "Tomato")["normalized_f1"] == 0


def updates(train):
    result = []
    for i in range(64):
        rows = train[i * 8:(i + 1) * 8]
        result.append({"update": i + 1, "sample_ids": [audit.sid(s) for s in rows],
                       "task_ids": [audit.task(s) for s in rows],
                       "micro_trace": [{"micro": j, "sample_ids": [audit.sid(s) for s in rows[j*2:j*2+2]],
                                        "task_ids": [audit.task(s) for s in rows[j*2:j*2+2]]} for j in range(4)]})
    return result


def test_last_stream_and_true_vs_filtered_runs():
    train = [sample(i, "Tomato", task=0) for i in range(512)]
    for i in range(448, 512, 2):
        train[i] = sample(i, "This is Grape")
    d = audit.chronology(train, updates(train))
    runs = d["grape_runs_by_dataset"]["plant"]
    assert runs["grape_token_exposures"] == 32
    assert runs["max_consecutive_grape_full_stream"] == 1
    assert runs["max_consecutive_grape_global_task1_stream"] == 32
    assert runs["strict_grape_only_answer_count"] == 0
    assert runs["prefix_stripped_grape_only_descriptive_count"] == 32
    assert d["windows"]["last64_exposures"]["exposures"] == 64
    assert d["windows"]["last128_exposures"]["task1_distributions"]["plant"]["raw_answer"]["count"] == 32
    bad = updates(train)
    bad[0]["micro_trace"][0]["sample_ids"].reverse()
    with pytest.raises(ValueError, match="micro chronology"):
        audit.chronology(train, bad)


def test_scored_identity_reference_and_score():
    dev = [sample(0, "Grape")]
    rows = [{"sample_id": "plant::0", "task": "plant::task1", "reference": "Grape", "prediction": "grape!", "token_f1": 1.0}]
    audit.validate_scored(rows, dev)
    rows[0]["reference"] = "Tomato"
    with pytest.raises(ValueError, match="identity/task/reference"):
        audit.validate_scored(rows, dev)


def test_mock_real_schema_source_and_single_cache_read(tmp_path, monkeypatch):
    """Exercise the actual entry function on fake files only, never real cache/Dev."""
    import json
    import sys
    from types import ModuleType

    monkeypatch.setattr(audit, "ROOT", tmp_path)
    (tmp_path / "outputs").mkdir()
    def write(name, value):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        # Noncanonical whitespace is intentional: seals bind file bytes.
        p.write_text(json.dumps(value, indent=3) + "\n")
        return {"path": str(p), "sha256": audit.digest(p)}

    source_scope = {"previously_consumed": True, "formal_test_used": False, "native_references_read": False}
    train = [sample(i, "This is Grape" if i >= 448 else "Tomato", dataset="plantexpertvqa") for i in range(512)]
    dev = [sample(i + 512, "Grape", task=1 if i < 43 else 0,
                  dataset="plantexpertvqa" if i < 21 else "cddm") for i in range(256)]
    inputs = {name: write("inputs/" + name + ".json", {}) for name in ("cache", "vocabulary", "query_config", "moe_config")}
    old = write("old.json", {"inputs": inputs})  # deliberately no run_config or qwen
    contract = write("contract.json", {"artifacts": {"source_registration": old}})
    visual = write("visual.json", {"contract_registration": contract})
    connector = write("connector.json", {"visual_path_registration": visual})
    moe = write("moe.json", {"parent_registration": connector})
    source = write("source.json", {"schema": "agrimoe.task_retention.v1", "scope": source_scope,
                                   "output_dir": str(tmp_path / "source"), "source_registration": moe})
    ti, di = [audit.sid(s) for s in train], [audit.sid(s) for s in dev]
    prepare = write("source/prepare.json", {"train_ids": ti, "calibration_ids": di,
                    "train_id_sha256": audit.identity(ti), "calibration_id_sha256": audit.identity(di)})
    artifacts = {"prepare.json": prepare["sha256"]}
    for arm in ("joint", "plant_weight2"):
        artifacts[arm + "/updates.json"] = write("source/" + arm + "/updates.json", updates(train))["sha256"]
    seal = write("source/prediction_seal.json", {"schema": "agrimoe.task_retention.seal.v1",
                 "sealed_before_scoring": True, "registration_sha256": source["sha256"],
                 "cohort_id_sha256": audit.identity(di), "artifacts": artifacts})
    rows = [{"sample_id": audit.sid(s), "task": f"{audit.dataset(s)}::task{audit.task(s)}",
             "reference": s.answer, "prediction": "Grape", "token_f1": 1.0} for s in dev]
    scored = {arm: write("source/" + ("parent_scored.json" if arm == "parent" else arm + "/scored.json"), rows)
              for arm in audit.ARMS}
    result = write("source/result.json", {"schema": "agrimoe.task_retention.result.v1", "status": "COMPLETE",
                   "scope": source_scope, "prediction_seal_sha256": seal["sha256"], "artifacts": artifacts,
                   "train_id_sha256": audit.identity(ti), "calibration_id_sha256": audit.identity(di)})
    completion = write("source/completion_audit.json", {"schema": "agrimoe.task_retention.completion_audit.v1",
        "status": "AUDIT_PASS", "scope": source_scope, "config_sha256": source["sha256"],
        "registration_sha256": source["sha256"], "result_sha256": result["sha256"],
        "joint_seal_sha256": seal["sha256"], "prepare_sha256": prepare["sha256"],
        "parent_scored_sha256": scored["parent"]["sha256"],
        "scored_sha256": {a: scored[a]["sha256"] for a in audit.ARMS[1:]}})
    names = ("scripts/audit_agrimoe_plant_supervision_v1.py", "tests/test_audit_agrimoe_plant_supervision_v1.py")
    code = {n: write(n, {}) for n in names}
    config = write("config.json", {"schema": audit.SCHEMA, "scope": audit.SCOPE,
                   "source_registration": source, "source_result": result, "source_audit": completion,
                   "code": code, "output_dir": str(tmp_path / "outputs" / "diagnostic")})
    cache = {"train": train, "calibration": dev}
    loads = []
    mmap = ModuleType("agrimoe.data.mmap_cache")
    mmap.load_private_mmap_cache = lambda p: loads.append(p) or cache
    selection = ModuleType("scripts.tune_agrimoe_adaptation_warmup_dev")
    selection.select_data = lambda c: (c["train"], c["calibration"])
    connection = ModuleType("scripts.tune_agrimoe_connector_alignment_v1")
    selected_pools = []
    connection.select_train = lambda pool: selected_pools.append(pool) or pool
    for module in (mmap, selection, connection):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    # `from scripts import ...` may use a parent attribute cached during collection.
    monkeypatch.setattr(sys.modules["scripts"], "tune_agrimoe_connector_alignment_v1",
                        connection, raising=False)
    monkeypatch.setattr(audit, "validate_cache", lambda c: None)
    report = audit.audit(config["path"])
    assert report["status"] == "AUDIT_PASS" and len(loads) == 1
    assert len(selected_pools) == 1 and selected_pools[0] is train
    payload = audit.read(tmp_path / "outputs/diagnostic/rows.json")
    assert len(payload["rows"]) == 43
    assert all(r["stage2_task_id"] == 1 for r in payload["rows"])
    assert report["prediction_summary_by_dataset"]["plantexpertvqa"]["joint"]["normalized_predicted_answer"]["top1_concentration"] == 1
    summary = audit.read(tmp_path / "outputs/diagnostic/train_summary.json")
    assert len(summary["fixed512_task1_raw_records"]) == 512
    assert "all_train_raw_records" not in summary


def test_dev_coverage_exact_qa_and_conditional_visual():
    rows = [sample(0, "Grape", group="image"), sample(1, "Tomato", question="Other?", group="image")]
    c = audit.coverage(sample(99, "Grape", group="image"), audit.coverage_index(rows))
    assert c["exact_raw_qa_train_frequency"] == 1
    assert c["same_question_contract_train_frequency"] == 1
    assert c["same_visual_same_contract_distinct_normalized_answers"] == 1
    assert not c["same_visual_same_contract_has_different_normalized_answer"]
    c = audit.coverage(sample(99, "This is Grape", group="image"), audit.coverage_index(rows))
    assert c["exact_raw_qa_train_frequency"] == 0
    assert c["same_visual_same_contract_has_different_normalized_answer"]
