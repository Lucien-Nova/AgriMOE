import copy
import pytest
import torch

from scripts import agrimoe_crop_signal_metrics_v1 as m


def test_crop_token_offsets_overlap_full_span():
    assert m.crop_token_indices("This is rice.", "rice", [(0, 4), (4, 7), (7, 10), (10, 12), (12, 13)]) == [2, 3]
    assert m.crop_token_indices("Tomato", "tomato", [(0, 3), (3, 6)]) == [0, 1]


@pytest.mark.parametrize("text,entity,offsets", [("rice rice", "rice", [(0, 4), (5, 9)]),
    ("rice", "corn", [(0, 4)]), ("rice", "rice", [(0, 2)]), ("rice", "rice", [(0, 9)]),
    ("rice", "rice", []), ("rice", "rice", [(2, 4), (0, 2)]), ("price", "rice", [(0, 5)])])
def test_bad_or_truncated_entity_stops(text, entity, offsets):
    with pytest.raises(ValueError): m.crop_token_indices(text, entity, offsets)


def row():
    return {"sample_id": "a", "source": "s", "entity": "rice", "candidate_entities": ["rice", "corn"],
            "whole_nll": [1., 1.], "crop_nll": [2., .1]}


def test_ranking_ties_and_whole_vs_crop():
    result = m.rank_summary([row()])
    assert result["whole_accuracy"] == 1. and result["crop_accuracy"] == 0.


@pytest.mark.parametrize("change", ["duplicate", "nan", "missing", "length"])
def test_invalid_rank_rows(change):
    a = row(); rows = [a]
    if change == "duplicate": rows.append(copy.deepcopy(a))
    elif change == "nan": a["crop_nll"][0] = float("nan")
    elif change == "missing": a["entity"] = "apple"
    else: a["whole_nll"].append(3.)
    with pytest.raises(ValueError): m.rank_summary(rows)


def fixture():
    train = [{"sample_id": "t1", "source": "s", "entity": "rice"},
             {"sample_id": "t2", "source": "s", "entity": "corn"}]
    probe = [{"sample_id": "p1", "source": "s", "entity": "rice"},
             {"sample_id": "p2", "source": "s", "entity": "corn"}]
    return torch.eye(2), train, torch.eye(2), probe


def test_centroids_use_train_only_and_detect_label_permutation():
    a, tr, b, pr = fixture()
    assert m.centroid_accuracy(a, tr, b, pr)["accuracy"] == 1.
    pr[0]["entity"], pr[1]["entity"] = pr[1]["entity"], pr[0]["entity"]
    assert m.centroid_accuracy(a, tr, b, pr)["accuracy"] == 0.


@pytest.mark.parametrize("failure", ["overlap", "zero", "missing_class", "shape", "nan"])
def test_invalid_centroid_contract(failure):
    a, tr, b, pr = fixture()
    if failure == "overlap": pr[0]["sample_id"] = tr[0]["sample_id"]
    elif failure == "zero": a[0] = 0
    elif failure == "missing_class": pr[0]["entity"] = "apple"
    elif failure == "shape": b = torch.ones(2, 3)
    else: b[0, 0] = float("nan")
    with pytest.raises(ValueError): m.centroid_accuracy(a, tr, b, pr)
