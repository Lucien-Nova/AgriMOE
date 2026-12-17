"""Train the 25:75 CDDM/PlantExpertVQA LoRA arm from a consolidated MoE checkpoint."""
from agrimoe.training.lora import main

if __name__ == '__main__':
    main('configs/stage2/balance.json')
