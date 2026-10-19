from types import SimpleNamespace

import pytest

from scripts import diagnose_agrimoe_crop_signal_v2 as runner


def pack():
    metadata = {"train": [], "selected_entities": {s: ["cherry"] for s in runner.science.SOURCES}}
    samples = []
    for source in runner.science.SOURCES:
        for index in range(4):
            sid = source + "::" + str(index)
            answer = "This is a cherry leaf." if source == "cddm" else ("Cherry" if index % 2 else "cherry")
            metadata["train"].append({"sample_id": sid, "source": source, "entity": "cherry", "answer": answer})
            samples.append(SimpleNamespace(stage2=SimpleNamespace(sample_id=sid, pair_id=sid,
                           semantics=SimpleNamespace(task_id=1)), question="What plant?", answer=answer,
                           answer_mode="generation"))
    return {"metadata": metadata, "train": samples}


def test_representative_is_original_deterministic_not_label_rewrite():
    data = pack()
    result = runner.candidates_from_pack(data)
    for source, choices in result.items():
        chosen = choices[0]
        donor = next(r for r in data["metadata"]["train"] if r["sample_id"] == chosen["donor_id"])
        assert chosen["answer"] == donor["answer"]
    assert result["plantexpertvqa"][0]["raw_answer_variants"] == ["Cherry", "cherry"]
    data["metadata"]["train"].reverse(); data["train"].reverse()
    assert runner.candidates_from_pack(data) == result


def test_wrong_raw_entity_is_not_silently_accepted():
    data = pack(); data["train"][0].answer = "This is a rice leaf."
    with pytest.raises(Exception, match="entity differs"):
        runner.candidates_from_pack(data)
