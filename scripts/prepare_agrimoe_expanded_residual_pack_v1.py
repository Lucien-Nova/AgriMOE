"""Prepare an immutable private expanded Train/consumed-Development pack on CPU."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

from scripts.agrimoe_prefix_probe_protocol_v1 import digest, read, require, write
from scripts.agrimoe_plant_answer_pack_v1 import entity_record, visual_sha
from scripts.agrimoe_expansion_data_audit_v1 import FORMAL_AUDIT, validate_formal_audit

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261040


def stable_key(identity):
    return hashlib.sha256(f'{SEED}\0{identity}'.encode()).hexdigest()


def select_unique(buckets, quotas, identity, visual, excluded_ids=(), excluded_visuals=()):
    """Deterministic class round-robin, no replacement or answer-dependent scoring."""
    excluded_ids, excluded_visuals = set(excluded_ids), set(excluded_visuals)
    chosen, used_ids, used_visuals = [], set(), set()
    for source in sorted(quotas):
        groups = {key: iter(sorted(values, key=lambda row: stable_key(identity(row))))
                  for key, values in sorted(buckets[source].items())}
        count = 0
        while count < quotas[source]:
            progress = False
            for key in sorted(groups):
                for row in groups[key]:
                    sid, content = identity(row), visual(row)
                    if sid in excluded_ids or sid in used_ids or content in excluded_visuals or content in used_visuals:
                        continue
                    chosen.append(row); used_ids.add(sid); used_visuals.add(content)
                    count += 1; progress = True
                    break
                if count == quotas[source]: break
            require(progress, 'Insufficient unique authorized rows for fixed quota')
    return chosen


def prepare(root=ROOT):
    import torch
    from agrimoe.data.mmap_cache import load_private_mmap_cache

    root = root.resolve()
    audit = read(root / FORMAL_AUDIT)
    validate_formal_audit(audit, root)
    cache_path = root / 'outputs/stage3_agrimoe_track_b_formal_v1/train_calibration_cache.pt'
    require(digest(cache_path) == audit['cache_sha256'], 'Formal cache changed')
    cache = load_private_mmap_cache(cache_path)
    require({'train', 'calibration'} <= set(cache) and not ({'test', 'native', 'internal_test'} & set(cache)), 'Unexpected cache partitions')
    require(len(cache['train']) == 23999 and len(cache['calibration']) == 2283, 'Partition counts')
    old_path = root / 'outputs/agrimoe_plant_answer_margin_20261015_v1/pack.pt'
    require(digest(old_path) == '4edf0553616f5e676122c08bb41457843e6cbd9f58f5c491e8d04020ad0cacd8', 'Old probe identity changed')
    old = load_private_mmap_cache(old_path)
    classes = {source: sorted({r['entity'] for r in old['metadata']['train'] if r['source'] == source})
               for source in ('cddm', 'plantexpertvqa')}
    old_probes = {r['sample_id'] for r in old['metadata']['probe']}
    old_probe_visuals = {visual_sha(s) for s in old['probe']}
    contents = {part: [visual_sha(s) for s in cache[part]] for part in ('train', 'calibration')}
    train_visuals = set(contents['train'])
    train_pairs = {str(s.stage2.pair_id) for s in cache['train']}
    train_ids = {str(s.stage2.sample_id) for s in cache['train']}
    dev_buckets = defaultdict(lambda: defaultdict(list))
    for index, sample in enumerate(cache['calibration']):
        source = str(sample.stage2.sample_id).split('::', 1)[0]
        task = int(sample.stage2.semantics.task_id)
        require(source in classes and task in range(6), 'Unexpected Development category')
        if str(sample.stage2.pair_id) in train_pairs: continue
        dev_buckets[source][task].append((index, sample))
    # Fixed16unique rows per source/task, no observed answers/predictions used in selection.
    selected_dev, dev_used = [], set()
    for source in sorted(classes):
        for task in range(6):
            values = select_unique({source: {task: dev_buckets[source][task]}}, {source: 16},
                                    lambda r: str(r[1].stage2.sample_id),
                                    lambda r: contents['calibration'][r[0]],
                                    excluded_ids=train_ids,
                                    excluded_visuals=train_visuals | dev_used)
            selected_dev.extend(values)
            dev_used.update(contents['calibration'][i] for i, _ in values)
    train_buckets = defaultdict(lambda: defaultdict(list))
    for index, sample in enumerate(cache['train']):
        record = entity_record(sample)
        if record and record['entity'] in classes[record['source']]:
            train_buckets[record['source']][record['entity']].append((index, sample, record))
    selected_train = select_unique(train_buckets, {'cddm': 256, 'plantexpertvqa': 256},
                                   lambda row: str(row[1].stage2.sample_id),
                                   lambda row: contents['train'][row[0]],
                                   excluded_ids=old_probes,
                                   excluded_visuals=old_probe_visuals | dev_used)
    train_meta = [{'sample_id': r['sample_id'], 'source': r['source'], 'entity': r['entity'],
                   'pair_id': r['pair_id'], 'task_id': 1, 'source_index': i,
                   'visual_sha256': contents['train'][i]} for i, _, r in selected_train]
    dev_meta = [{'sample_id': str(s.stage2.sample_id), 'source': str(s.stage2.sample_id).split('::', 1)[0],
                 'pair_id': str(s.stage2.pair_id), 'task_id': int(s.stage2.semantics.task_id),
                 'source_index': i, 'visual_sha256': contents['calibration'][i]}
                for i, s in selected_dev]
    require(len({r['sample_id'] for r in train_meta + dev_meta}) == 704, 'Duplicate selected identity')
    require(len({r['visual_sha256'] for r in train_meta + dev_meta}) == 704, 'Duplicate selected visual')
    per_class = {source: list(Counter(r['entity'] for r in train_meta if r['source'] == source).values())
                 for source in classes}
    require(all(len(v) == 8 and min(v) >= 1 for v in per_class.values()), 'Selected Train lost class')
    require(len({r['pair_id'] for r in train_meta + dev_meta}) == 704, 'Duplicate selected visual group')
    out = root / 'outputs/agrimoe_expanded_residual_pack_20261022_v1'
    require(not out.exists(), 'Pack immutable; no overwrite')
    out.mkdir(exist_ok=False)
    pack = {'train': [s for _, s, _ in selected_train], 'development': [s for _, s in selected_dev],
            'metadata': {'train': train_meta, 'development': dev_meta, 'classes': classes,
                         'development_previously_consumed': True, 'independent_confirmation': False}}
    torch.save(pack, out / 'pack.pt')
    write(out / 'private_selection_manifest.json', pack['metadata'])
    report = {'schema': 'agrimoe.expanded_residual_pack.v1', 'status': 'CPU_PACK_PREPARED',
              'train_count': 512, 'development_count': 192, 'development_strata': 12,
              'development_per_source_task': 16, 'train_sources': 2, 'train_classes_per_source': 8,
              'class_counts_per_source': {s: sorted(v) for s, v in per_class.items()},
              'train_sampling': 'source256quota, class_round_robin_without_replacement_no_duplicate_padding',
              'development_scope': 'Historical consumed Development; NOT independent confirmation',
              'cache_sha256': audit['cache_sha256'], 'old_pack_sha256': digest(old_path),
              'pack_sha256': digest(out / 'pack.pt'),
              'private_manifest_sha256': digest(out / 'private_selection_manifest.json'),
              'train_development_selected_identity_overlap': 0,
              'train_development_selected_visual_overlap': 0,
              'selected_development_overlap_all_formal_train_visuals': 0,
              'old_probe_overlap_new_train': 0, 'model_loads': 0, 'model_forwards': 0,
              'opportunities_consumed': 0, 'promote': False, 'claim_sota': False}
    write(out / 'summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    report = prepare()
    print('CPU_PACK_PREPARED Train=', report['train_count'], 'consumedDevelopment=', report['development_count'])


if __name__ == '__main__': main()
