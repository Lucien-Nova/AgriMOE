"""LoRA continuation with deterministic data order and optimizer/RNG restoration."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.models.language.qwen_bridge import per_sample_causal_language_loss
from .config import read_config
from .model import build_model, load_complete_checkpoint


def sample_schedule(samples, exposures: int, cddm_ratio: float, seed: int) -> list[int]:
    """Fix exact source counts, then cycle shuffled per-task training pools."""
    if exposures <= 0 or not 0 < cddm_ratio < 1:
        raise ValueError('Positive exposures and a source ratio strictly between zero and one required')
    pools = {'cddm': {}, 'plant': {}}
    for index, sample in enumerate(samples):
        identity = sample.stage2.sample_id.lower()
        if identity.startswith('cddm'):
            source = 'cddm'
        elif identity.startswith(('plant-expert', 'plantexpertvqa')):
            source = 'plant'
        else:
            raise ValueError(f'Unrecognized training source {identity}')
        task = sample.stage2.semantics.task_id
        pools[source].setdefault(task, []).append(index)
    if not all(pools.values()):
        raise ValueError('Both CDDM and PlantExpertVQA must be present')
    rng = random.Random(seed)
    streams = {}
    cddm_count = int(math.floor(exposures * cddm_ratio + 0.5))
    for source, count in [('cddm', cddm_count), ('plant', exposures - cddm_count)]:
        tasks = sorted(pools[source], key=str)
        for pool in pools[source].values():
            rng.shuffle(pool)
        streams[source] = [
            pools[source][tasks[i % len(tasks)]][
                (i // len(tasks)) % len(pools[source][tasks[i % len(tasks)]])
            ]
            for i in range(count)
        ]
    # Interleave exact source quotas without allocating long same-source runs.
    order, cddm_cursor, plant_cursor = [], 0, 0
    for position in range(exposures):
        wanted = (position + 1) * cddm_count // exposures
        if cddm_cursor < wanted:
            order.append(streams['cddm'][cddm_cursor])
            cddm_cursor += 1
        else:
            order.append(streams['plant'][plant_cursor])
            plant_cursor += 1
    return order


def atomic_save(path: Path, payload: dict):
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        with temporary.open('wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)



def semantic_target(sample, semantic):
    """Return the frozen Train-only entity target used by visual alignment."""
    task_id = getattr(sample.stage2.semantics, 'task_id', None)
    sample_id = sample.stage2.sample_id
    if task_id != 1 or not sample.stage2.pair_id:
        return None
    source = sample_id.split('::', 1)[0].lower()
    if source not in semantic['spec']['classes']:
        return None
    question = sample.question.strip().casefold()
    if not question.startswith(('what ', 'which ')):
        return None
    answer = sample.answer.strip().casefold()
    if source == 'cddm':
        match = __import__('re').fullmatch(r'this is (?:a|an) ([a-z]+) leaf\.', answer)
        entity = match.group(1) if match else None
    else:
        entity = answer if __import__('re').fullmatch(r'[a-z]+', answer) else None
    classes = semantic['spec']['classes'][source]
    if entity not in classes:
        return None
    return semantic['tables'][source], classes.index(entity)


def response_loss(model, batch, semantic=None, semantic_weight=0.1):
    predictions = model.stage2_model(batch.stage2)['predictions']
    visual, mask = model._prepare_visual_prefix(predictions)
    inputs, attention, labels = model._language_inputs(
        visual, mask, batch.questions, batch.answers,
    )
    route = model.moe_controller.route(
        batch.stage2, predictions['pooled_query'],
        decoder_visual_summary=model._decoder_visual_summary(batch, predictions),
        decoder_expert_features=model._decoder_expert_features(batch, predictions),
    )
    with route:
        logits = model.language_model(
            inputs_embeds=inputs, attention_mask=attention, use_cache=False,
        ).logits
    ce = per_sample_causal_language_loss(logits, labels).mean()
    auxiliary = ce * 0.0
    if semantic is not None:
        table, target = semantic
        pooled = (visual.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        similarities = torch.nn.functional.normalize(pooled, dim=-1) @ table.T / 0.1
        auxiliary = torch.nn.functional.cross_entropy(
            similarities, torch.tensor([target], device=pooled.device),
        )
    return ce + semantic_weight * auxiliary


def train(model, samples, collator, config, device, out: Path, resume=None, semantic=None):
    model.requires_grad_(False).eval()
    names = []
    for name, parameter in model.named_parameters():
        if '.lora_' in name:
            parameter.requires_grad_(True)
            names.append(name)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError('No LoRA parameters found')
    optimizer = torch.optim.AdamW(
        parameters, lr=config['learning_rate'], weight_decay=config['weight_decay'],
        betas=(0.9, 0.999), eps=1e-8,
    )
    order = sample_schedule(samples, config['exposures'], config['cddm_ratio'], config['seed'])
    accumulation = config['accumulation']
    start = 0
    if resume is not None:
        if resume['training'] != config or resume['parameter_names'] != names:
            raise ValueError('Resume training configuration or LoRA parameter set differs')
        optimizer.load_state_dict(resume['optimizer'])
        start = resume['position']
        random.setstate(resume['python_rng'])
        np.random.set_state(resume['numpy_rng'])
        torch.set_rng_state(resume['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(resume['cuda_rng'])
    for begin in range(start, len(order), accumulation):
        indices = order[begin:begin + accumulation]
        optimizer.zero_grad(set_to_none=True)
        mean_loss = 0.0
        for index in indices:
            sample = samples[index]
            # Annotation-derived concepts are supervision only, never routing inputs.
            semantics = replace(sample.stage2.semantics,
                                crop=None, organ=None, symptom=None, disease=None,
                                growth=None, spatial=None, spectral=None)
            clean = replace(sample, stage2=replace(sample.stage2, semantics=semantics))
            batch = collator([clean]).to(device)
            target = None
            if semantic and sample.stage2.sample_id in semantic['targets']:
                table_name, target_index = semantic['targets'][sample.stage2.sample_id]
                target = (semantic['tables'][table_name].to(device), target_index)
            context = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
            with context:
                loss = response_loss(model, batch, target, config['semantic_weight'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            (loss / len(indices)).backward()
            mean_loss += loss.detach().item() / len(indices)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        position = begin + len(indices)
        step = math.ceil(position / accumulation)
        with (out / 'loss.jsonl').open('a') as stream:
            stream.write(json.dumps({'step': step, 'samples': position, 'loss': mean_loss}) + '\n')
        print(json.dumps({'step': step, 'samples': position, 'loss': mean_loss}), flush=True)
        if step % config['checkpoint_interval'] == 0 or position == len(order):
            atomic_save(out / 'checkpoint_last.pt', {
                'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'position': position, 'training': config, 'parameter_names': names,
                'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state() if device.type == 'cuda' else None,
            })


def main(default_config):
    parser = argparse.ArgumentParser(description='LoRA-only continuation from a consolidated parent model')
    parser.add_argument('--config', type=Path, default=Path(default_config))
    parser.add_argument('--model-config', type=Path, default=Path('configs/model.json'))
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--vocabulary', type=Path, default=Path('configs/concepts/agriculture.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--semantic-targets', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = read_config(args.config)
    if config['accumulation'] <= 0 or config['checkpoint_interval'] <= 0:
        raise ValueError('Accumulation and checkpoint interval must be positive')
    if config['semantic_weight'] and not args.semantic_targets:
        parser.error('--semantic-targets is required when semantic_weight is nonzero')
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if args.output.exists() and not args.resume:
        raise FileExistsError(f'Choose a new output directory: {args.output}')
    args.output.mkdir(parents=True, exist_ok=args.resume)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vocabulary = ConceptVocabulary.load(args.vocabulary)
    model = build_model(read_config(args.model_config), vocabulary.size)
    load_complete_checkpoint(model, args.parent)
    resume_state = None
    if args.resume:
        checkpoint_path = args.output / 'checkpoint_last.pt'
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f'No resumable checkpoint at {checkpoint_path}')
        resume_state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model.load_state_dict(resume_state['model'], strict=True)
    model.to(device)
    payload = load_private_mmap_cache(args.cache)
    samples = payload['train']
    if not samples:
        raise ValueError('Training cache is empty')
    semantic = torch.load(args.semantic_targets, map_location='cpu', weights_only=False) if args.semantic_targets else None
    train(model, samples, VisionLanguageCollator(vocabulary), config, device,
          args.output, resume=resume_state, semantic=semantic)
