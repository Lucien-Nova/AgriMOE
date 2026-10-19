"""CPU-only replay-protected packing; sealed predecessor artifacts are read-only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from scripts import prepare_agrimoe_balanced_expansion_pilot as old

ARMS = ('control_original_mix', 'expanded_balanced_mix')
NEW_QUOTAS = {'Agriculture-Vision': 1536, 'BigEarthNet-S2': 1536,
              'SICKLE': 624, 'WHU-Hi': 400}
DEFAULT_CONFIG = ROOT / 'configs/development/agrimoe_replay_protected_pilot_20261012_v1.json'


def interleave_slots(original, second):
    if len(original) != 4096 or len(second) != 4096:
        raise ValueError('Each slot stream must contain exactly 4096 exposures')
    return [sample for pair in zip(original, second) for sample in pair]


def validate_config(config):
    if config['status'] != 'AGRIMOE_REPLAY_PROTECTED_PILOT_PREREGISTERED':
        raise ValueError('Unregistered replay recipe')
    expected = {ARMS[0]: {'CDDM': 4096, 'PlantExpertVQA': 4096},
                ARMS[1]: {'CDDM': 2048, 'PlantExpertVQA': 2048, **NEW_QUOTAS}}
    if config['arms'] != list(ARMS) or config['mixtures'] != expected:
        raise ValueError('Mixture drift')
    t = config['training']
    if t['global_train_exposures_per_arm'] != 8192 or t['updates_per_arm'] != 64:
        raise ValueError('Budget drift')
    if config['seed'] != 20261012 or t['task_id_policy'] != 'unsupported_as_missing_no_alias':
        raise ValueError('Selection or compatibility drift')
    boundary = config['data_boundary']
    if (boundary['parameter_updates_from'] != ['train']
            or boundary['plantdoc_references_read'] is not False
            or boundary['automatic_test_after_training'] is not False
            or any(boundary[k] != 0 for k in ('retained_or_test_forwards',
                       'formal_test_forwards', 'plantdoc_confirmation_forwards'))):
        raise ValueError('Train-only boundary violated')


def prepare(config_path):
    config = old.read_json(config_path)
    validate_config(config)
    output = old.resolve_path(config['outputs']['data_dir'])
    if output.exists():
        raise FileExistsError('Refusing to overwrite a replay pack')
    paths = {key: old.verified_file(spec, key) for key, spec in config['sources'].items()}
    prior_audit = old.read_json(paths['prior_audit'])
    selection = old.read_json(paths['prior_selection'])
    if (prior_audit['passed'] is not True or selection['partition'] != 'train'
            or prior_audit['pack_sha256'] != config['sources']['prior_pack']['sha256']):
        raise ValueError('Prior pack audit binding mismatch')
    original_records = selection['arms'][ARMS[0]]
    if (len(original_records) != 4096
            or Counter(r['dataset'] for r in original_records) != {'CDDM': 2048, 'PlantExpertVQA': 2048}
            or len({r['visual_group_id'] for r in original_records}) != 4096):
        raise ValueError('Original stream identity/count drift')
    prior = torch.load(paths['prior_pack'], map_location='cpu', weights_only=False)
    original = prior[ARMS[0]]
    if len(original) != 4096:
        raise ValueError('Original pack length drift')
    for sample, record in zip(original, original_records):
        if (sample.stage2.sample_id != record['sample_id']
                or sample.stage2.pair_id != record['visual_group_id']):
            raise ValueError('Original sample identity mismatch')
    del prior
    records, state, overlap = old.load_fullscale(paths)
    new_records = old.select_records(records, NEW_QUOTAS, config['seed'])
    original_groups = {r['visual_group_id'] for r in original_records}
    if original_groups & {r['visual_group_id'] for r in new_records}:
        raise ValueError('New stream overlaps original visual groups')
    needed = defaultdict(list)
    for record in new_records:
        needed[record['chunk']].append(record)
    loaded, chunk_hashes = {}, {}
    for i, (name, selected) in enumerate(sorted(needed.items()), 1):
        spec = state['visual_chunks'][name]
        payload = torch.load(old.verified_file(spec, name), map_location='cpu', weights_only=False)
        old.verify_payload(payload, selected, spec)
        for record in selected:
            loaded[(name, record['offset'])] = payload['samples'][record['offset']]
        chunk_hashes[name] = spec['sha256']
        del payload
        if i % 64 == 0 or i == len(needed):
            print(f'Verified visual chunks {i}/{len(needed)}', flush=True)
    new = [loaded[(r['chunk'], r['offset'])] for r in new_records]
    packs = {ARMS[0]: interleave_slots(original, original),
             ARMS[1]: interleave_slots(original, new)}
    selections = {ARMS[0]: interleave_slots(original_records, original_records),
                  ARMS[1]: interleave_slots(original_records, new_records)}
    counts = {}
    for arm, rows in selections.items():
        counts[arm] = {'total': len(rows), 'datasets': dict(Counter(r['dataset'] for r in rows)),
                       'unique_visual_groups': len({r['visual_group_id'] for r in rows}),
                       'unsupported_task_ids': sum(r['task_id'] is not None and not 0 <= r['task_id'] < 6 for r in rows)}
        if (counts[arm]['datasets'] != config['mixtures'][arm]
                or counts[arm]['unique_visual_groups'] != (4096 if arm == ARMS[0] else 8192)):
            raise ValueError('Final pack count drift')
    output.mkdir(parents=True, exist_ok=False)
    old.atomic_torch_save(output / 'train_pack.pt', packs)
    old.atomic_write_json(output / 'selection.json', {'partition': 'train', 'seed': config['seed'],
                                                    'arms': selections})
    audit = {'passed': True, 'packed_at': datetime.now().astimezone().isoformat(),
             'config_sha256': old.sha256_file(config_path),
             'pack_sha256': old.sha256_file(output / 'train_pack.pt'), 'counts': counts,
             'verified_visual_chunks': chunk_hashes, 'sources': config['sources'],
             'fullscale_overlap_audit': overlap,
             'original_stream_unchanged_in_both_arms': True,
             'training_order': 'alternate original and second-slot samples',
             'boundary': {'partition': 'train', 'model_forwards': 0, 'reference_files_opened': 0},
             'caveat': 'Reads a sealed Train-only predecessor pack. Frozen identity/content audit inherited, not newly recomputed.'}
    old.atomic_write_json(output / 'audit.json', audit)
    print(counts, flush=True)
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.config.resolve())
