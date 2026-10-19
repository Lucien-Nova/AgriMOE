import pytest

from scripts.verify_agrimoe_diagnostic_assets import digest, verify_assets


def snapshot(path):
    return {'references_parsed': False, 'assets': [
        {'path': path.name, 'sha256': digest(path), 'size': path.stat().st_size}]}


def test_unchanged_asset(tmp_path):
    path = tmp_path / 'predictions.bin'
    path.write_bytes(b'opaque bytes')
    assert verify_assets(tmp_path, snapshot(path))['status'] == 'PROTECTED_ASSETS_PASS'


def test_changed_asset(tmp_path):
    path = tmp_path / 'predictions.bin'
    path.write_bytes(b'opaque bytes')
    before = snapshot(path)
    path.write_bytes(b'changed data')
    with pytest.raises(ValueError, match='changed'):
        verify_assets(tmp_path, before)


def test_duplicate_missing_and_empty(tmp_path):
    path = tmp_path / 'predictions.bin'
    path.write_bytes(b'data')
    before = snapshot(path)
    with pytest.raises(ValueError, match='Missing'):
        verify_assets(tmp_path, {'references_parsed': False, 'assets': []})
    duplicated = dict(before, assets=before['assets'] * 2)
    with pytest.raises(ValueError, match='Duplicate'):
        verify_assets(tmp_path, duplicated)
    path.unlink()
    with pytest.raises(ValueError, match='Invalid'):
        verify_assets(tmp_path, before)
