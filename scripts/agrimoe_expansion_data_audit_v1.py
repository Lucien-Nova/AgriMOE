"""CPU-only allowlisted Train/Development lineage audit; never read Test or Native."""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts.agrimoe_prefix_probe_protocol_v1 import digest, read, require, sha, write

ROOT = Path(__file__).resolve().parents[1]
FORMAL_AUDIT = 'outputs/stage3_agrimoe_track_b_formal_v1/cache_audit.json'
DEV_AUDIT = 'outputs/qwen25_vl7b_development_manifest_20260920_v1/audit.json'
HISTORIES = (
    'outputs/qwen25_vl7b_development_b0_20260920_v1/result.json',
    'outputs/qwen25_vl7b_development_b1_20260920_v1/result.json',
)
MANIFEST_ROLES = {
    'training/CDDM': 'outputs/uft_data_audit_v2/uft_cddm_train.json',
    'training/PlantExpertVQA': 'outputs/uft_data_audit_v2/uft_plantexpertvqa_train.json',
    'calibration/CDDM': 'outputs/stage4_data_v1/manifests_retained/cddm_development.json',
    'calibration/PlantExpertVQA': 'outputs/stage4_data_v1/manifests_retained/plantexpertvqa_development.json',
}


def checked_path(root, relative):
    root = root.resolve()
    path = root / relative
    require(path.resolve() == path and path.is_file(), 'Missing or redirected allowlisted asset')
    return path


def validate_formal_audit(audit, root):
    require(audit.get('status') == 'PASS' and audit.get('sealed_test_used') is False,
            'Formal cache must exclude sealed Test')
    require(audit.get('train_count') == 23999 and audit.get('calibration_count') == 2283,
            'Formal partition counts differ')
    require(sha(audit.get('cache_sha256')), 'Formal cache hash absent')
    manifests = audit['provenance']['manifests']
    require(set(manifests) == set(MANIFEST_ROLES), 'Unexpected partition role')
    for role, relative in MANIFEST_ROLES.items():
        require(Path(manifests[role]['path']).resolve() == root.resolve() / relative,
                'Train/Development source path differs')
        require(sha(manifests[role].get('sha256')), 'Manifest hash absent')
    return manifests


def classify_consumption(manifest, histories):
    require(manifest.get('record_count') == 4867 and sha(manifest.get('sha256'))
            and sha(manifest.get('ordered_identity_sha256')), 'Development identity absent')
    completed = []
    for name, result in histories:
        require(result.get('status') == 'QWEN25_VL7B_AGRIMOE_DEVELOPMENT_ARM_COMPLETED',
                'Incomplete historical evaluation')
        require(result.get('sample_count') == manifest['record_count'], 'History count differs')
        binding = result['audit']['manifest']
        require(all(binding.get(k) == manifest[k] for k in
                    ('sha256', 'ordered_identity_sha256', 'record_count')),
                'Historical manifest binding differs')
        completed.append(name)
    return {
        'known_development_records': manifest['record_count'],
        'historically_consumed_records': manifest['record_count'] if completed else None,
        'completed_matching_evaluations': completed,
        'independent_confirmation_eligible': False,
        'reason': 'ALL_KNOWN_DEVELOPMENT_PREVIOUSLY_CONSUMED' if completed
                  else 'ABSENCE_OF_HISTORY_DOES_NOT_PROVE_UNCONSUMED',
    }


def model_inventory(path):
    require(path.is_dir(), 'Model directory absent')
    config = checked_path(path, 'config.json')
    metadata = read(config)
    files = sorted([*path.glob('*.safetensors'), *path.glob('*.bin')])
    require(files and all(p.is_file() and p.stat().st_size > 0 for p in files),
            'Model weight files absent')
    return {'architecture': metadata.get('architectures'), 'model_type': metadata.get('model_type'),
            'config_sha256': digest(config), 'weight_files': len(files),
            'weight_bytes': sum(p.stat().st_size for p in files),
            'weight_content_hashes_verified': False, 'runtime_compatibility_verified': False,
            'scope': 'Inventory only, not model loading or baseline authorization'}


def audit(root=ROOT):
    root = root.resolve()
    formal_path = checked_path(root, FORMAL_AUDIT)
    formal = read(formal_path)
    manifests = validate_formal_audit(formal, root)
    bindings = {}
    for role, relative in MANIFEST_ROLES.items():
        path = checked_path(root, relative)
        require(digest(path) == manifests[role]['sha256'], 'Train/Development manifest hash differs')
        bindings[role] = {'path': relative, 'sha256': digest(path)}
    dev_path = checked_path(root, DEV_AUDIT)
    dev = read(dev_path)
    require(dev.get('status') == 'QWEN25_VL7B_AGRIMOE_DEVELOPMENT_MANIFEST_FROZEN'
            and dev.get('policy_audit', {}).get('partition') == 'development'
            and dev['policy_audit'].get('test_forwards') == 0
            and dev.get('checks') and all(dev['checks'].values()), 'Development audit differs')
    manifest = dev['manifest']
    manifest_path = checked_path(root, 'outputs/qwen25_vl7b_development_manifest_20260920_v1/manifest.jsonl')
    require(Path(manifest['path']).resolve() == manifest_path
            and digest(manifest_path) == manifest['sha256'], 'Development manifest hash differs')
    histories, history_hashes = [], {}
    for relative in HISTORIES:
        path = checked_path(root, relative)
        histories.append((relative, read(path)))
        history_hashes[relative] = digest(path)
    consumption = classify_consumption(manifest, histories)
    models = {name: model_inventory(root.parent / 'models' / relative)
              for name, relative in (
                  ('qwen25_vl_7b', 'Qwen2.5-VL-7B-Instruct'),
                  ('qwen25_vl_3b', 'baselines/stage2_vlm/qwen2_5_vl_3b_instruct'),
                  ('llava_15_7b', 'baselines/stage2_vlm/llava_v1_5_7b'))}
    return {'schema': 'agrimoe.expansion_data_audit.v1', 'status': 'CPU_LINEAGE_AUDIT_PASS',
            'formal_train_count': formal['train_count'],
            'formal_development_count': formal['calibration_count'],
            'formal_cache_expected_sha256': formal['cache_sha256'],
            'formal_cache_content_hash_verified': False,
            'manifest_bindings': bindings, 'formal_audit_sha256': digest(formal_path),
            'development_audit_sha256': digest(dev_path),
            'development_manifest_sha256': manifest['sha256'],
            'development_dataset_counts': dev['dataset_counts'],
            'history_report_sha256': history_hashes, 'consumption': consumption,
            'local_model_inventory': models, 'sealed_test_or_native_files_opened': 0,
            'model_loads': 0, 'model_forwards': 0, 'opportunities_consumed': 0,
            'promote': False, 'claim_sota': False,
            'limitations': ['No global unused-data provenance claim',
                            'Model weight hashes/runtime still require verification',
                            'Fullscale manifests not reused because historical internal_test mixing requires isolation']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    expected = ROOT / 'outputs/agrimoe_expansion_data_audit_20261022_v1/summary.json'
    require(args.output.resolve() == expected, 'Fixed new output required')
    require(not expected.parent.exists(), 'Refuse overwrite')
    result = audit()
    expected.parent.mkdir(parents=True, exist_ok=False)
    write(expected, result)
    print('CPU_LINEAGE_AUDIT_PASS; existing Development is consumed; no models run')


if __name__ == '__main__':
    main()
