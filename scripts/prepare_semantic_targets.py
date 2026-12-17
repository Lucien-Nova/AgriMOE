"""Build frozen Train-only crop prototypes for LoRA visual-alignment supervision."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as functional
from safetensors import safe_open
from transformers import AutoTokenizer

from agrimoe.data.mmap_cache import load_private_mmap_cache

ENTITIES = (
    'apple', 'cherry', 'corn', 'grape', 'litchi', 'mango', 'orange', 'peach',
    'pepper', 'potato', 'pumpkin', 'rice', 'soybean', 'strawberry', 'sunflower',
    'tea', 'tomato',
)


def entity_for(sample):
    if getattr(sample.stage2.semantics, 'task_id', None) != 1 or not sample.stage2.pair_id:
        return None
    sample_id = sample.stage2.sample_id.lower()
    source = sample_id.split('::', 1)[0]
    if source not in {'cddm', 'plantexpertvqa'}:
        return None
    question = unicodedata.normalize('NFKC', sample.question).strip().casefold()
    if not question.startswith(('what ', 'which ')):
        return None
    answer = unicodedata.normalize('NFKC', sample.answer).strip().casefold()
    if source == 'cddm':
        match = re.fullmatch(r'this is (?:a|an) ([a-z]+) leaf\.', answer)
        form = 'leaf_sentence'
        entity = match.group(1) if match else None
    else:
        form = 'short'
        entity = answer if re.fullmatch(r'[a-z]+', answer) else None
    if entity not in ENTITIES or form != ('leaf_sentence' if source == 'cddm' else 'short'):
        return None
    return source, entity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--qwen-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261013)
    args = parser.parse_args()
    samples = load_private_mmap_cache(args.cache)['train']
    buckets = defaultdict(list)
    for sample in samples:
        selected = entity_for(sample)
        if selected:
            source, entity = selected
            buckets[source, entity].append(sample)
    classes = {}
    for source in ('cddm', 'plantexpertvqa'):
        eligible = {}
        for (candidate_source, entity), rows in buckets.items():
            if candidate_source != source:
                continue
            unique = {}
            for sample in rows:
                unique.setdefault(str(sample.stage2.pair_id), sample)
            if len(unique) >= 5:
                eligible[entity] = list(unique.values())
        selected = sorted(
            eligible,
            key=lambda entity: hashlib.sha256(
                f'{args.seed}\0{source}\0{entity}'.encode()
            ).hexdigest(),
        )[:8]
        if len(selected) != 8:
            raise ValueError(f'{source} has fewer than eight eligible Train crop classes')
        classes[source] = selected
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_model, local_files_only=True)
    with open(args.qwen_model / 'model.safetensors.index.json') as stream:
        index = json.load(stream)
    shard_name = index['weight_map']['model.embed_tokens.weight']
    tables = {}
    with safe_open(str(args.qwen_model / shard_name), framework='pt', device='cpu') as shard:
        embeddings = shard.get_slice('model.embed_tokens.weight')
        for source, names in classes.items():
            vectors = []
            for name in names:
                token_ids = tokenizer.encode(name, add_special_tokens=False)
                vectors.append(torch.stack([embeddings[token] for token in token_ids]).float().mean(0))
            tables[source] = functional.normalize(torch.stack(vectors), dim=-1, eps=1e-6)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'spec': {'classes': classes}, 'tables': tables}, args.output)


if __name__ == '__main__':
    main()
