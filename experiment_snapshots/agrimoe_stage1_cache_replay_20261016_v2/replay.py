"""One frozen CPU FP32 replay of four Train images; never call builder.main()."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME_TMP = HERE / 'runtime_tmp'
for variable in ('TMPDIR', 'TEMP', 'TMP'):
    if Path(os.environ.get(variable, '')).resolve() != RUNTIME_TMP:
        raise RuntimeError(f'{variable} must point to owned runtime_tmp before process launch')
if not Path(os.environ.get('TORCHINDUCTOR_CACHE_DIR', '')).resolve().is_relative_to(RUNTIME_TMP):
    raise RuntimeError('TORCHINDUCTOR_CACHE_DIR must be owned before process launch')
if not RUNTIME_TMP.is_dir():
    raise RuntimeError('runtime_tmp must be created before process launch')
tempfile.tempdir = str(RUNTIME_TMP)
sys.path.insert(0, str(ROOT))
import torch

STAGE1 = ROOT / 'outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt'
DOFA_ROOT = ROOT.parent / 'DOFA'
DOFA = DOFA_ROOT / 'checkpoints/hf_repo/DOFA_ViT_base_e100.pth'
PACK = ROOT / 'outputs/agrimoe_plant_answer_margin_20261015_v1/pack.pt'
TINY = ROOT / 'outputs/agrimoe_tiny_prefix_learnability_20261016_v1/prepare.json'
BUILDER = ROOT / 'scripts/build_agrimoe_track_b_cache.py'
V1 = ROOT / 'outputs/agrimoe_stage1_cache_replay_20261016_v1'
EXPECTED = {
    str(STAGE1): 'f2ffa5f75ece3be8ada5924fd028c4c952aea1f6c71a36e0edb232fd2194625f',
    str(DOFA): '4720985e42b918ac0307009eb06121a3435d9bbce6fd95446f84824a538165b1',
    str(PACK): '4edf0553616f5e676122c08bb41457843e6cbd9f58f5c491e8d04020ad0cacd8',
}
BUDGET = {'stage1_sample_forwards': 4, 'stage1_batch_calls': 2, 'batch_size': 2,
          'llm_constructed': 0, 'llm_forwards': 0, 'optimizer_updates': 0,
          'gpu_forwards': 0, 'probe_samples': 0, 'test_samples': 0,
          'native_references': 0, 'automatic_training_retry': False}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(name, payload):
    with (HERE / name).open('x') as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def errors(online, cached):
    """FP64 metric accumulation, relative L2 uses the cached tensor norm."""
    require(online.device.type == cached.device.type == 'cpu', 'CPU tensors required')
    require(online.shape == cached.shape and online.numel() > 0, 'shape mismatch/empty')
    require(bool(torch.isfinite(online).all() and torch.isfinite(cached).all()), 'nonfinite')
    a, b = online.detach().double().reshape(-1), cached.detach().double().reshape(-1)
    diff = a - b
    an, bn = float(a.norm()), float(b.norm())
    return {'max_abs_error': float(diff.abs().max()),
            'mean_abs_error': float(diff.abs().mean()),
            'relative_l2': float(diff.norm()) / bn if bn > 0 else None,
            'cosine': float(torch.dot(a, b)) / (an * bn) if an > 0 and bn > 0 else None,
            'online_l2': an, 'cached_l2': bn,
            'byte_equal': torch.equal(online, cached)}


def install_guard():
    def guard(event, args):
        if event.startswith('socket.') and event in (
                'socket.connect', 'socket.connect_ex', 'socket.getaddrinfo', 'socket.bind'):
            raise RuntimeError('network forbidden in CPU replay')
        if event in ('subprocess.Popen', 'os.system', 'os.exec', 'os.posix_spawn'):
            raise RuntimeError('subprocess forbidden in CPU replay')
        if event == 'open':
            path, mode, flags = args
            writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
                isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)))
            if writing and not isinstance(path, int):
                require(Path(path).resolve().is_relative_to(HERE), f'write outside owned directory: {path}')
    sys.addaudithook(guard)
    def forbidden(*args, **kwargs):
        raise RuntimeError('CUDA forbidden in CPU replay')
    torch.cuda._lazy_init = forbidden
    socket.create_connection = forbidden


def freeze():
    require(not (HERE / 'registration.json').exists(), 'already frozen')
    previous = read(V1 / 'completion_audit.json')
    require(previous['exit_code'] == 1 and previous['actual']['stage1_sample_forwards'] == 0
            and previous['actual']['stage1_model_constructed'] is False,
            'v1 was not a zero-forward pre-model-load failure')
    tiny = read(TINY)['selection']
    require(tiny['indices'] == [58, 36, 3, 1], 'Train indices differ')
    records = []
    for row in tiny['records']:
        image = Path(row['pair_id'].rsplit('::', 1)[-1])
        records.append({key: row[key] for key in ('sample_id', 'pair_id', 'visual_sha256')})
        records[-1].update(image_path=str(image), image_sha256=sha(image))
    require(len(records) == 4, 'expected exactly four Train records')
    inputs = {path: sha(path) for path in EXPECTED}
    require(inputs == EXPECTED, 'Stage1/DOFA/sourcepack expected SHA mismatch')
    paths = [TINY, BUILDER, HERE / 'replay.py', HERE / 'test_errors.py', HERE / 'tests.log',
             HERE / 'launch.sh', V1 / 'replay.py', V1 / 'failure.json',
             V1 / 'completion_audit.json', V1 / 'failure_evidence_manifest.json',
             ROOT / 'agrimoe/data/multimodal.py', ROOT / 'agrimoe/data/stage2.py',
             ROOT / 'agrimoe/data/vision_language.py',
             ROOT / 'agrimoe/models/fusion/stage1_tokenizer.py',
             ROOT / 'agrimoe/models/backbones/dofa_adapter.py',
             DOFA_ROOT / 'dofa_v1.py', DOFA_ROOT / 'wave_dynamic_layer.py']
    inputs.update({str(path): sha(path) for path in paths})
    inputs.update({row['image_path']: row['image_sha256'] for row in records})
    config = {'schema': 'agrimoe.stage1_cache_replay.v2', 'device': 'cpu',
              'dtype': 'float32', 'autocast': False, 'torch_threads': 4,
              'python_version': sys.version, 'torch_version': str(torch.__version__),
              'indices': tiny['indices'], 'records': records, 'budget': BUDGET,
              'selection_split': 'train', 'expected_weights_and_pack': EXPECTED,
              'continuation_of': str(V1), 'v1_stage1_sample_forwards': 0,
              'runtime_tmp': str(RUNTIME_TMP),
              'torchinductor_cache_dir': os.environ['TORCHINDUCTOR_CACHE_DIR'],
              'metric_decision': 'diagnostic_only_no_promotion_no_byte_equality_requirement'}
    write('config.json', config)
    write('inputsha.json', inputs)
    write('registration.json', {'frozen_before_model_load': True,
          'artifacts': {name: sha(HERE / name) for name in
                        ('config.json', 'inputsha.json', 'replay.py', 'test_errors.py')}})
    print('FROZEN: 4 Train Stage1 forwards, batch2, CPU float32', flush=True)


def run():
    registration = read(HERE / 'registration.json')
    for name, expected in registration['artifacts'].items():
        require(sha(HERE / name) == expected, f'frozen artifact differs: {name}')
    config, inputs = read(HERE / 'config.json'), read(HERE / 'inputsha.json')
    for path, expected in inputs.items():
        require(sha(path) == expected, f'input SHA differs: {path}')
    require(config['expected_weights_and_pack'] == EXPECTED and config['budget'] == BUDGET,
            'fixed contract differs')
    require(all(inputs[path] == expected for path, expected in EXPECTED.items()),
            'required weights/source pack SHA not bound')
    with (HERE / 'run_started.lock').open('x') as stream:
        stream.write('one CPU-only attempt; never retry training\n')
    torch.set_num_threads(config['torch_threads'])
    torch.set_default_dtype(torch.float32)
    # Import definitions only: never call builder.main(), text embedding helpers,
    # from_pretrained(), or the source pack builder.
    spec = importlib.util.spec_from_file_location('frozen_track_b_cache_builder', BUILDER)
    require(spec is not None and spec.loader is not None, 'builder unavailable')
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    # mmap avoids materializing unselected tensor storage. The shared archive's
    # object metadata is deserialized; only these four Train samples are accessed.
    pack = torch.load(PACK, map_location='cpu', weights_only=False, mmap=True)
    chosen = [pack['train'][index] for index in config['indices']]
    cached = []
    for sample, record in zip(chosen, config['records']):
        stage = sample.stage2
        require(stage.sample_id == record['sample_id'] and stage.pair_id == record['pair_id'],
                'selected Train identity mismatch')
        tensor = stage.visual_tokens.detach().cpu().clone()
        actual = hashlib.sha256(str((tuple(tensor.shape), str(tensor.dtype))).encode()
                                + tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        require(actual == record['visual_sha256'], 'selected cached visual SHA mismatch')
        cached.append({'tokens': tensor, 'modality_ids': stage.modality_ids.clone(),
                       'token_type_ids': stage.token_type_ids.clone(),
                       'token_wavelengths': stage.token_wavelengths.clone()})
    del chosen, pack
    model = builder._build_visual_tokenizer(SimpleNamespace(
        stage1_checkpoint=STAGE1, dofa_checkpoint=DOFA, dofa_source_root=DOFA_ROOT),
        torch.device('cpu'))
    require(all(p.device.type == 'cpu' and not p.requires_grad for p in model.parameters()),
            'model not entirely CPU/frozen')
    require(all(not p.is_floating_point() or p.dtype == torch.float32 for p in model.parameters()),
            'non-FP32 model')
    calls = []
    def count_hook(module, args):
        batch = args[0]
        require(all(value is None or value.device.type == 'cpu' for value in batch.modalities.values()),
                'non-CPU batch')
        calls.append(len(batch.sample_ids))
        require(len(calls) <= 2 and sum(calls) <= 4, 'forward budget exceeded')
    handle = model.register_forward_pre_hook(count_hook)
    rows = []
    collator = builder.MultimodalCollator(variable_bands='pad')
    with torch.inference_mode():
        for start in (0, 2):
            batch_rows = config['records'][start:start + 2]
            images = [builder.UnifiedAgriSample(
                sample_id=row['sample_id'], rgb=builder._load_rgb(Path(row['image_path'])),
                sensor_id='TrackB-RGB', scale_id='plant-closeup', pair_id=row['pair_id'])
                for row in batch_rows]
            batch = collator(images).to(torch.device('cpu'))
            visual = model(batch)
            for offset, row in enumerate(batch_rows):
                valid = visual.mask[offset]
                rows.append({'sample_id': row['sample_id'], 'pair_id': row['pair_id'],
                    'image_sha256': row['image_sha256'],
                    'online': visual.tokens[offset][valid].float().cpu().clone(),
                    'cached': cached[start + offset], 'valid_mask': valid.cpu().clone(),
                    'online_modality_ids': visual.modality_ids[offset][valid].cpu().clone(),
                    'online_token_type_ids': visual.token_type_ids[offset][valid].cpu().clone(),
                    'online_token_wavelengths': visual.wavelengths[offset][valid].float().cpu().clone(),
                    'input_shape': list(batch.modalities['rgb'][offset].shape),
                    'padded_visual_shape': list(visual.tokens[offset].shape),
                    'valid_count': int(valid.sum())})
            print(f'CPU Stage1 samples={sum(calls)}/4 batch={len(calls)}/2', flush=True)
    handle.remove()
    require(calls == [2, 2], 'exact forward budget not met')
    with (HERE / 'raw.pt').open('xb') as stream:
        torch.save({'records': rows, 'batch_calls': calls, 'dtype': 'float32', 'device': 'cpu'}, stream)
    write('raw_metadata.json', [{key: value for key, value in row.items()
          if key in ('sample_id', 'pair_id', 'image_sha256', 'input_shape',
                     'padded_visual_shape', 'valid_count')} | {
              'online_shape': list(row['online'].shape),
              'cached_shape': list(row['cached']['tokens'].shape),
              'cached_dtype': str(row['cached']['tokens'].dtype)} for row in rows])
    write('actual_budget.json', BUDGET)
    # Seal raw tensors before invoking the pure error function or any summary.
    write('measurement_seal.json', {'sealed_before_summary': True, 'artifacts': {
        name: sha(HERE / name) for name in ('raw.pt', 'raw_metadata.json',
                                           'actual_budget.json', 'registration.json')}})
    per_sample = []
    for row in rows:
        per_sample.append({'sample_id': row['sample_id'],
                           **errors(row['online'], row['cached']['tokens'])})
    aggregate = errors(torch.cat([row['online'].reshape(-1) for row in rows]),
                       torch.cat([row['cached']['tokens'].reshape(-1) for row in rows]))
    # Recheck immutable inputs, including all four image contents, after replay.
    for path, expected in inputs.items():
        require(sha(path) == expected, f'input changed during replay: {path}')
    report = {'status': 'COMPLETE', 'scope': 'four Train cached Stage1 features only',
        'device': 'cpu', 'dtype': 'float32', 'per_sample': per_sample,
        'aggregate': aggregate, 'actual_budget': BUDGET,
        'raw_seal_sha256': sha(HERE / 'measurement_seal.json'),
        'byte_equality_required': False,
        'limits': [
            'CPU FP32 versus original GPU cache arithmetic can differ, including BF16 if used; byte equality is not required.',
            'Inspected builder._encode_group has no explicit BF16 autocast; cached storage is float32. Historical GPU compute dtype is not inferred from storage dtype.',
            'Shared pack archive metadata is deserialized by torch.load(mmap=True); no probe/calibration/Test samples or their tensors are inspected.',
            'No LLM constructed, no GPU, network, training, or retry. No generalization claim.']}
    write('result.json', report)
    lines = ['# Four-Train Stage1 cache replay', '',
             'CPU FP32, batch2, exactly 4 Stage1 sample forwards; no LLM/GPU/training.', '',
             '| sample | max abs | mean abs | relative L2 | cosine |',
             '|---|---:|---:|---:|---:|']
    for item in per_sample + [{'sample_id': 'aggregate', **aggregate}]:
        lines.append('| {sample_id} | {max_abs_error:.9g} | {mean_abs_error:.9g} | '
                     '{relative_l2:.9g} | {cosine:.12g} |'.format(**item))
    lines += ['', *['- ' + value for value in report['limits']], '']
    with (HERE / 'METRICS.md').open('x') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('freeze', 'run'), required=True)
    args = parser.parse_args()
    install_guard()
    if args.mode == 'freeze':
        freeze()
    else:
        try:
            run()
        except BaseException as exc:
            if not (HERE / 'failure.json').exists():
                write('failure.json', {'error_type': type(exc).__name__, 'message': str(exc),
                                       'automatic_retry': False, 'cpu_only': True})
            raise


if __name__ == '__main__':
    main()
