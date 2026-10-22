from copy import deepcopy
from pathlib import Path
import pytest
from scripts import agrimoe_expansion_data_audit_v1 as a


def formal(root):
    return {'status': 'PASS', 'sealed_test_used': False, 'train_count': 23999,
            'calibration_count': 2283, 'cache_sha256': 'a' * 64,
            'provenance': {'manifests': {k: {'path': str(root / v), 'sha256': 'b' * 64}
                                      for k, v in a.MANIFEST_ROLES.items()}}}


def test_formal_roles_and_sealed_boundary(tmp_path):
    value = formal(tmp_path)
    assert set(a.validate_formal_audit(value, tmp_path)) == set(a.MANIFEST_ROLES)
    value['sealed_test_used'] = True
    with pytest.raises(ValueError, match='sealed Test'):
        a.validate_formal_audit(value, tmp_path)


@pytest.mark.parametrize('change', ['role', 'path', 'hash', 'count'])
def test_partition_tampering_rejected(tmp_path, change):
    value = formal(tmp_path)
    if change == 'role': value['provenance']['manifests']['test/CDDM'] = {}
    if change == 'path': value['provenance']['manifests']['training/CDDM']['path'] = str(tmp_path / 'sealed_test.json')
    if change == 'hash': value['cache_sha256'] = 'invalid'
    if change == 'count': value['train_count'] = 1
    with pytest.raises(ValueError): a.validate_formal_audit(value, tmp_path)


def test_consumed_development_never_independent():
    manifest = {'record_count': 4867, 'sha256': 'a' * 64, 'ordered_identity_sha256': 'b' * 64}
    result = {'status': 'QWEN25_VL7B_AGRIMOE_DEVELOPMENT_ARM_COMPLETED',
              'sample_count': 4867, 'audit': {'manifest': manifest.copy()}}
    report = a.classify_consumption(manifest, [('old', result)])
    assert report['historically_consumed_records'] == 4867
    assert report['independent_confirmation_eligible'] is False
    assert a.classify_consumption(manifest, [])['independent_confirmation_eligible'] is False
    result['audit']['manifest']['sha256'] = 'c' * 64
    with pytest.raises(ValueError, match='binding'):
        a.classify_consumption(manifest, [('wrong', result)])


def test_allowlisted_path_rejects_symlink(tmp_path):
    path = tmp_path / 'a'; path.write_text('ok')
    assert a.checked_path(tmp_path, 'a') == path
    (tmp_path / 'b').symlink_to(path)
    with pytest.raises(ValueError, match='redirected'):
        a.checked_path(tmp_path, 'b')


def test_inventory_not_runtime_or_hash_verification(tmp_path):
    a.write(tmp_path / 'config.json', {'architectures': ['Synthetic'], 'model_type': 'toy'})
    with pytest.raises(ValueError, match='weight files'):
        a.model_inventory(tmp_path)
    (tmp_path / 'model.safetensors').write_bytes(b'not-real-weights')
    report = a.model_inventory(tmp_path)
    assert report['weight_content_hashes_verified'] is False
    assert report['runtime_compatibility_verified'] is False
