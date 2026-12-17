"""Fit token Top-2 residual experts and the bridge on a prepared training cache."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.models.language.bridge_regularizer import install_regularizer_lifecycle_fix
from agrimoe.training.config import read_config
from agrimoe.training.lora import atomic_save
from agrimoe.training.model import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/model.json'))
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--vocabulary', type=Path, default=Path('configs/concepts/agriculture.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--accumulation', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.accumulation, args.learning_rate) <= 0:
        raise ValueError('Epochs, accumulation, and learning rate must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vocabulary = ConceptVocabulary.load(args.vocabulary)
    model = build_model(read_config(args.config), vocabulary.size).to(device)
    install_regularizer_lifecycle_fix(model)
    samples = load_private_mmap_cache(args.cache)['train']
    if not samples:
        raise ValueError('Training cache is empty')
    loader = DataLoader(samples, batch_size=1, shuffle=True,
                        collate_fn=VisionLanguageCollator(vocabulary))
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.01)
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(loader):
            # Normalize the final, possibly incomplete accumulation window by its real size.
            window_start = index // args.accumulation * args.accumulation
            window_size = min(args.accumulation, len(loader) - window_start)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                output = model(batch.to(device))
                loss = output['per_sample_language_loss'].mean() + output['moe_loss']
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            (loss / window_size).backward()
            if (index + 1) % args.accumulation == 0 or index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        atomic_save(args.output / 'checkpoint_last.pt', {
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'next_epoch': epoch + 1,
        })


if __name__ == '__main__':
    main()
