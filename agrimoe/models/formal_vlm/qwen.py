"""Qwen2.5-VL wrapper for the shared formal prompt and decoding contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from agrimoe.evaluation.formal_runner import FormalInferenceSample
from agrimoe.evaluation.formal_vlm import FormalPrompt


class Qwen25VLFormalAdapter:
    """Load one local Qwen2.5-VL checkpoint and run deterministic native generation."""

    native_multi_image = True

    def __init__(
        self,
        model_path: Path,
        *,
        model_id: str = "qwen2_5_vl_3b_instruct",
        adapter_path: Path | None = None,
        device: str = "cuda",
        min_pixels: int = 224 * 224,
        max_pixels: int = 448 * 448,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            use_fast=False,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        if adapter_path is not None:
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        self.model = model.to(self.device).eval()
        self.model.config.use_cache = True

    @staticmethod
    def _messages(
        sample: FormalInferenceSample, prompt: FormalPrompt
    ) -> list[dict[str, Any]]:
        content = [
            {"type": "image", "image": str(image_path)}
            for image_path in sample.image_paths
        ]
        content.append({"type": "text", "text": prompt.user})
        return [
            {"role": "system", "content": prompt.system},
            {"role": "user", "content": content},
        ]

    @torch.inference_mode()
    def generate(self, sample: FormalInferenceSample, prompt: FormalPrompt) -> str:
        images = []
        for path in sample.image_paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB").copy())
        text = self.processor.apply_chat_template(
            self._messages(sample, prompt), tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[text], images=images, return_tensors="pt")
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        generated = self.model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            num_beams=1,
            repetition_penalty=1.0,
            max_new_tokens=prompt.max_new_tokens,
            use_cache=True,
        )
        continuation = generated[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(
            continuation, skip_special_tokens=True
        )[0].strip()


__all__ = ["Qwen25VLFormalAdapter"]
