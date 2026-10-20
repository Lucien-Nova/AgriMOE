import json

import pytest

from scripts.ci_test_layers import load_manifest, partition


def test_partition_is_complete_and_disjoint():
    portable, audits = partition(["a", "b", "c"], {"b": "asset"})
    assert portable == ["a", "c"]
    assert audits == ["b"]
    assert set(portable).isdisjoint(audits)
    assert set(portable + audits) == {"a", "b", "c"}


def test_stale_ids_fail_closed():
    with pytest.raises(ValueError, match="Stale asset test IDs"):
        partition(["a"], {"unknown": "asset"})


def test_real_manifest_has_review_reasons():
    manifest = load_manifest()
    assert manifest
    assert all(manifest.values())


@pytest.mark.parametrize("entries", [
    [],
    [{"nodeid": "tests/test_x.py::*", "reason": ""}],
    [{"nodeid": "tests/test_x.py::test_x", "reason": "asset"}] * 2,
    [{"nodeid": "other.py", "reason": "asset"}],
])
def test_invalid_manifest_rejected(tmp_path, entries):
    path = tmp_path / "assets.json"
    path.write_text(json.dumps({"schema": "agrimoe.ci-assets.v1", "tests": entries}))
    with pytest.raises(ValueError):
        load_manifest(path)
