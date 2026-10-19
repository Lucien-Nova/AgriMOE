#!/usr/bin/env python3
"""CPU-only, Train-only source trace; no torch/model imports or cache reads."""
import hashlib
import html
import json
import platform
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import pyarrow
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
METADATA = ROOT / 'outputs/agrimoe_plant_answer_margin_20261015_v1/pack_metadata.json'
MANIFESTS = {
    'cddm': ROOT / 'outputs/uft_data_audit_v2/uft_cddm_train.json',
    'plantexpertvqa': ROOT / 'outputs/uft_data_audit_v2/uft_plantexpertvqa_train.json',
}
EXPECTED_MANIFEST_HASHES = {
    'cddm': '9a3e1a73eb5e1727ea346d20a76c75333b7f1cb61a6983c12bbac4e88e63d0ed',
    'plantexpertvqa': '4188e042108ce58eec203d90a028203c4d8365282390c03c5623758f39e7a769',
}
EXPECTED_ANNOTATIONS = {
    'cddm': ROOT.parent / 'datasets/CDDM/Crop_Disease_train_llava/Crop_Disease_train_llava.json',
    'plantexpertvqa': ROOT.parent / 'datasets/PlantExpertVQA/data/train.parquet',
}
CODE_FILES = [
    'scripts/build_agrimoe_track_b_cache.py',
    'scripts/agrimoe_plant_answer_pack_v1.py',
    'scripts/train_stage1.py',
    'agrimoe/data/track_b.py',
    'agrimoe/data/formal.py',
    'agrimoe/data/cddm.py',
    'agrimoe/data/plant_expert.py',
    'agrimoe/data/bigearthnet.py',
    'agrimoe/data/envi.py',
    'agrimoe/data/multimodal.py',
    'agrimoe/models/pretraining/dofa_stage1.py',
    'agrimoe/models/fusion/stage1_tokenizer.py',
    'agrimoe/models/backbones/dofa_adapter.py',
]


def identity(path):
    path = path.resolve()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def read_json(path):
    return json.loads(path.read_text())


def formal_hash(value):
    # Mirrors agrimoe/data/formal.py without importing the data/model package.
    text = unicodedata.normalize('NFKC', html.unescape(str(value or ''))).lower()
    text = re.sub(r'<img>.*?</img>|<image>', ' ', text, flags=re.DOTALL)
    text = ' '.join(text.split())
    return hashlib.sha256(text.encode()).hexdigest() if text else ''


def cddm_relative(raw):
    normalized = str(raw).replace('\\', '/')
    marker = '/dataset/images/'
    relative = (normalized.split(marker, 1)[1] if marker in normalized
                else '/'.join(PurePosixPath(normalized).parts[-2:]))
    parts = PurePosixPath(relative).parts
    if len(parts) != 2 or any(p in {'', '.', '..'} for p in parts):
        raise ValueError('malformed CDDM source image path')
    return '/'.join(parts)


def main():
    metadata = read_json(METADATA)
    if len(metadata['train']) != 64 or len(metadata['probe']) != 16:
        raise ValueError('expected Train64/probe16')
    indexes, manifests, annotations = {}, {}, {}
    for source, path in MANIFESTS.items():
        info = identity(path)
        if info['sha256'] != EXPECTED_MANIFEST_HASHES[source]:
            raise ValueError('frozen Train manifest hash mismatch: ' + source)
        payload = read_json(path)
        if payload['partition'] != 'UFT-Train':
            raise ValueError('refusing non-Train manifest')
        records = payload['records']
        indexes[source] = {str(r['question_id']): r for r in records}
        if len(indexes[source]) != len(records):
            raise ValueError('duplicate manifest question ID')
        declared = {Path(r['source_annotation']).resolve() for r in records}
        if declared != {EXPECTED_ANNOTATIONS[source].resolve()}:
            raise ValueError('refusing unexpected annotation source')
        manifests[source] = {**info, 'partition': payload['partition'], 'records': len(records)}
        annotations[source] = identity(EXPECTED_ANNOTATIONS[source])

    cddm = {str(r['id']): r for r in read_json(EXPECTED_ANNOTATIONS['cddm'])}
    wanted = {r['sample_id'].split('::', 1)[1]
              for split in ('train', 'probe') for r in metadata[split]
              if r['source'] == 'plantexpertvqa'}
    plant = {}
    columns = ['qa_id', 'image_id', 'image_path', 'question_text', 'answer']
    for batch in pq.ParquetFile(EXPECTED_ANNOTATIONS['plantexpertvqa']).iter_batches(
            batch_size=25000, columns=columns):
        for row in batch.to_pylist():
            qid = str(row['qa_id'])
            if qid in wanted:
                if qid in plant:
                    raise ValueError('duplicate selected PlantExpertVQA qa_id')
                plant[qid] = row
        if len(plant) == len(wanted):
            break

    rows, seen, counts, checks_count = [], set(), Counter(), Counter()
    for split in ('train', 'probe'):
        for ordinal, selected in enumerate(metadata[split]):
            source, sid = selected['source'], selected['sample_id']
            qid = sid.split('::', 1)[1]
            result = {'split': split, 'ordinal': ordinal, **selected,
                      'manifest': str(MANIFESTS[source]),
                      'source_annotation': annotations[source]['path']}
            checks = {}
            try:
                record = indexes[source][qid]
                image = Path(record['image_reference'])
                checks.update(
                    sample_id=sid == source + '::' + str(record['question_id']),
                    unique_sample_id=sid not in seen,
                    pair_id=selected['pair_id'] == source + '::image::' + str(image),
                    image_exists=image.is_file(),
                    question_hash=formal_hash(selected['question']) == record['question_sha256'],
                    answer_hash=formal_hash(selected['answer']) == record['answer_sha256'],
                )
                seen.add(sid)
                if source == 'cddm':
                    cid, pair = qid.rsplit(':', 1)
                    original = cddm[cid]
                    turns = original['conversations']
                    question = str(turns[2 * int(pair)]['value']).replace('<image>', '').strip()
                    answer = str(turns[2 * int(pair) + 1]['value']).strip()
                    raw_image = original['image']
                    checks['source_image_identity'] = (
                        str(image) == str(image.parents[1] / cddm_relative(raw_image))
                        and record['image_key'] == str(image))
                else:
                    original = plant[qid]
                    question = str(original['question_text'] or '').strip()
                    answer = str(original['answer'] or '').strip()
                    raw_image = original['image_path']
                    checks['source_image_identity'] = (
                        str(image) == str(EXPECTED_ANNOTATIONS[source].parents[1] / raw_image)
                        and record['image_key'] == image.name
                        and str(original['image_id']) == image.name)
                    result['source_image_id'] = str(original['image_id'])
                checks.update(raw_question_exact=selected['question'] == question,
                              raw_answer_exact=selected['answer'] == answer)
                result.update(manifest_record=record, source_image_reference=raw_image,
                              source_question=question, source_answer=answer,
                              image_bytes=image.stat().st_size if image.is_file() else None)
            except (KeyError, IndexError, ValueError, OSError) as exc:
                result['error'] = type(exc).__name__ + ': ' + str(exc)
                checks['resolution_without_error'] = False
            passed = bool(checks) and all(checks.values())
            result.update(checks=checks, status='PASS' if passed else 'FAIL')
            counts[split + '/' + source + '/' + result['status']] += 1
            for name, passed_check in checks.items():
                checks_count[name + ('/PASS' if passed_check else '/FAIL')] += 1
            rows.append(result)

    failures = sum(row['status'] != 'PASS' for row in rows)
    report = {
        'schema': 'agrimoe.transfer_trace.cpu_train_only.v1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'PASS' if not failures else 'FAIL',
        'runtime': {'executable': sys.executable, 'python': platform.python_version(),
                    'pyarrow': pyarrow.__version__, 'model_imports': False,
                    'model_forward_count': 0},
        'scope': {'train': 64, 'probe_from_train': 16, 'dev_test_samples_read': False,
                  'native_references_read': False, 'large_cache_read': False,
                  'stage1_checkpoint_read': False, 'stage1_reextract_performed': False},
        'summary': {'total': len(rows), 'pass': len(rows) - failures, 'fail': failures,
                    'groups': dict(counts), 'checks': dict(checks_count)},
        'inputs': {'metadata': identity(METADATA), 'manifests': manifests,
                   'train_annotations': annotations,
                   'related_code': [identity(ROOT / name) for name in CODE_FILES],
                   'stage1_run_configs': [identity(ROOT / ('outputs/stage1_formal_v1/'
                       'seed_20260727/' + phase + '/run_config.json'))
                       for phase in ('phase_a', 'phase_b')],
                   'cache_provenance_metadata': identity(ROOT /
                       'outputs/stage3_agrimoe_track_b_formal_v1/cache_audit.json')},
        'audit_script': identity(Path(__file__)),
        'preprocessing_notes': identity(OUT / 'preprocessing_notes.md'),
        'limitations': [
            'Historical source pixel bytes at cache production time are not established.',
            'Image checks establish current file existence and annotation/manifest identity; no image pixel decoding or historical byte comparison.',
            'No stage1 re-extraction or numerical/bit-exact token comparison was performed.',
            'Normalization/resize differences are domain differences, not a demonstrated bug.',
            'Code hashes identify current local code, not a proven historical producer revision.',
            'Metadata is audited; pack.pt tensors and the large cache were not read.',
        ],
        'rows': rows,
    }
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report['summary'], ensure_ascii=False))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
