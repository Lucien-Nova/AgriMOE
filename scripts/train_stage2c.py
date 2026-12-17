"""Expand the LoRA training-data pool from a consolidated MoE checkpoint."""
from agrimoe.training.lora import main

if __name__ == '__main__':
    main('configs/stage2/expansion.json')
