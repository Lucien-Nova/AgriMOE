"""Pure CPU, explicitly limited crop-token and feature-readout diagnostics."""
from __future__ import annotations

from collections import Counter
import math
import re

import torch
import torch.nn.functional as F


def require(value, message):
    if not value: raise ValueError(message)


def crop_token_indices(answer, entity, offsets):
    require(isinstance(answer, str) and isinstance(entity, str) and bool(re.fullmatch(r"[a-z]+", entity)),
            "literal lowercase entity required")
    matches = list(re.finditer(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", answer, re.IGNORECASE))
    require(len(matches) == 1, "entity must appear exactly once")
    start, end = matches[0].span()
    selected, previous = [], 0
    for index, pair in enumerate(offsets):
        require(isinstance(pair, (tuple, list)) and len(pair) == 2, "invalid token offset")
        a, b = pair
        require(type(a) is int and type(b) is int and 0 <= a < b <= len(answer)
                and a >= previous, "invalid/unsorted token offset")
        previous = a
        if a < end and b > start: selected.append(index)
    require(bool(selected), "no crop token remains after truncation")
    covered = set(i for j in selected for i in range(*offsets[j]))
    require(set(range(start, end)) <= covered, "crop span partially truncated")
    return selected


def rank_summary(rows):
    require(bool(rows), "empty ranking cohort")
    ids, outcomes = set(), []
    for row in rows:
        require(row["sample_id"] not in ids, "duplicate sample")
        ids.add(row["sample_id"])
        entities = row["candidate_entities"]
        require(len(entities) >= 2 and len(set(entities)) == len(entities) and row["entity"] in entities,
                "invalid candidates/target")
        target = entities.index(row["entity"])
        item = {"sample_id": row["sample_id"], "source": row["source"], "target": row["entity"]}
        for name in ("whole", "crop"):
            values = row[name + "_nll"]
            require(len(values) == len(entities) and all(isinstance(v, (int, float)) and
                    math.isfinite(v) and v >= 0 for v in values), "invalid candidate NLL")
            predicted = min(range(len(values)), key=values.__getitem__)
            item[name + "_prediction"] = entities[predicted]
            item[name + "_correct"] = predicted == target
        outcomes.append(item)

    def aggregate(values):
        return {"count": len(values), **{name + "_accuracy": sum(r[name + "_correct"] for r in values) / len(values)
                                       for name in ("whole", "crop")}}
    return {**aggregate(outcomes), "per_source": {s: aggregate([r for r in outcomes if r["source"] == s])
            for s in sorted({r["source"] for r in outcomes})}, "rows": outcomes}


def centroid_accuracy(train_features, train_rows, probe_features, probe_rows):
    require(train_features.device.type == probe_features.device.type == "cpu", "CPU features required")
    require(train_features.ndim == probe_features.ndim == 2 and train_features.shape[1] == probe_features.shape[1]
            and train_features.shape[0] == len(train_rows) and probe_features.shape[0] == len(probe_rows)
            and len(train_rows) > 0 and len(probe_rows) > 0, "feature shape/count differs")
    a, b = train_features.double(), probe_features.double()
    require(bool(torch.isfinite(a).all() and torch.isfinite(b).all()), "nonfinite features")
    require(bool((a.norm(dim=1) > 0).all() and (b.norm(dim=1) > 0).all()), "zero feature")
    train_ids = [r.get("sample_id") for r in train_rows]
    probe_ids = [r.get("sample_id") for r in probe_rows]
    require(None not in train_ids + probe_ids and len(set(train_ids)) == len(train_ids)
            and len(set(probe_ids)) == len(probe_ids) and not set(train_ids) & set(probe_ids),
            "missing/duplicate/overlapping fit/probe identities")
    require({r["source"] for r in train_rows} == {r["source"] for r in probe_rows}, "source set differs")
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    centers = {}
    for source in sorted({r["source"] for r in train_rows}):
        labels = sorted({r["entity"] for r in train_rows if r["source"] == source})
        require(len(labels) >= 2 and set(labels) == {r["entity"] for r in probe_rows if r["source"] == source},
                "entity set differs")
        matrix = torch.stack([a[[i for i, r in enumerate(train_rows) if r["source"] == source and r["entity"] == label]].mean(dim=0)
                              for label in labels])
        require(bool((matrix.norm(dim=1) > 0).all()), "zero centroid")
        centers[source] = labels, F.normalize(matrix, dim=1)
    outcomes = []
    for vector, row in zip(b, probe_rows):
        labels, matrix = centers[row["source"]]
        prediction = labels[int((matrix @ vector).argmax())]
        outcomes.append({"sample_id": row["sample_id"], "source": row["source"], "entity": row["entity"],
                         "prediction": prediction, "correct": prediction == row["entity"]})
    return {"count": len(outcomes), "accuracy": sum(r["correct"] for r in outcomes) / len(outcomes),
            "per_source": {s: {"count": sum(r["source"] == s for r in outcomes),
                               "accuracy": sum(r["correct"] for r in outcomes if r["source"] == s) /
                                           sum(r["source"] == s for r in outcomes)}
                           for s in sorted(centers)}, "rows": outcomes,
            "readout": "Train-only normalized sample mean then normalized class centroid, cosine; fixed stage token means"}
