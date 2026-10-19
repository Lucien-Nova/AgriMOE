"""LLaVA-1.5 wrapper for the shared formal prompt and decoding contract."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from agrimoe.evaluation.formal_runner import FormalInferenceSample
from agrimoe.evaluation.formal_vlm import FormalPrompt


def llava_user_text(prompt: FormalPrompt, *, use_image_start_end: bool) -> str:
    """Insert exactly one native LLaVA image placeholder before the shared prompt."""

    image_token = "<im_start><image><im_end>" if use_image_start_end else "<image>"
    return f"{image_token}\n{prompt.user}"


def build_llava_v1_prompt(
    prompt: FormalPrompt,
    *,
    conversation_template: Any,
    use_image_start_end: bool,
    answer: str | None = None,
) -> str:
    """Render shared prompt semantics through the official LLaVA-v1 chat template."""

    conversation = conversation_template.copy()
    conversation.system = prompt.system
    conversation.append_message(
        conversation.roles[0],
        llava_user_text(prompt, use_image_start_end=use_image_start_end),
    )
    conversation.append_message(conversation.roles[1], answer)
    return conversation.get_prompt()


def install_llava_transformers_compatibility(model: Any) -> None:
    """Ignore the cache-position argument added after the pinned LLaVA revision."""

    original_forward = model.forward

    @wraps(original_forward)
    def compatible_forward(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("cache_position", None)
        return original_forward(*args, **kwargs)

    model.forward = compatible_forward


@dataclass(frozen=True)
class Llava15NativeComponents:
    """Objects loaded from the registered LLaVA source and local checkpoints."""

    tokenizer: Any
    model: Any
    image_processor: Any
    conversation_template: Any
    process_images: Any
    tokenizer_image_token: Any
    image_token_index: int
    context_length: int


def load_llava15_native_components(
    model_path: Path,
    *,
    source_root: Path,
    vision_tower_path: Path,
    device: str = "cuda",
) -> Llava15NativeComponents:
    """Load LLaVA-1.5 entirely offline with its registered local CLIP tower."""

    if not model_path.is_dir():
        raise FileNotFoundError(model_path)
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if not vision_tower_path.is_dir():
        raise FileNotFoundError(vision_tower_path)

    source = str(source_root.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)

    # Imports stay local so non-LLaVA runners do not mutate their import environment.
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token
    from llava.model.builder import load_pretrained_model
    from llava.model.language_model.llava_llama import LlavaConfig

    local_vision_tower = str(vision_tower_path.resolve())
    model_config = LlavaConfig.from_pretrained(model_path, local_files_only=True)
    model_config.mm_vision_tower = local_vision_tower
    tokenizer, model, image_processor, context_length = load_pretrained_model(
        str(model_path.resolve()),
        None,
        "llava-v1.5-7b",
        device_map=device,
        device=device,
        config=model_config,
        local_files_only=True,
    )
    if image_processor is None:
        raise ValueError("LLaVA checkpoint did not construct an image processor")
    if context_length < 1024:
        raise ValueError("LLaVA context length is below the frozen Track B limit")

    vision_tower = model.get_vision_tower()
    if not vision_tower.is_loaded:
        raise RuntimeError("LLaVA vision tower did not load")
    if Path(vision_tower.vision_tower_name).resolve() != vision_tower_path.resolve():
        raise RuntimeError("LLaVA loader did not use the registered local vision tower")
    install_llava_transformers_compatibility(model)
    return Llava15NativeComponents(
        tokenizer=tokenizer,
        model=model,
        image_processor=vision_tower.image_processor,
        conversation_template=conv_templates["llava_v1"],
        process_images=process_images,
        tokenizer_image_token=tokenizer_image_token,
        image_token_index=IMAGE_TOKEN_INDEX,
        context_length=context_length,
    )


class Llava15FormalAdapter:
    """Load a local LLaVA-1.5 checkpoint and run deterministic native generation."""

    native_multi_image = False

    def __init__(
        self,
        model_path: Path,
        *,
        source_root: Path,
        vision_tower_path: Path,
        model_id: str = "llava_v1_5_7b",
        adapter_path: Path | None = None,
        device: str = "cuda",
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        components = load_llava15_native_components(
            model_path,
            source_root=source_root,
            vision_tower_path=vision_tower_path,
            device=str(self.device),
        )
        model = components.model
        if adapter_path is not None:
            if not adapter_path.is_dir():
                raise FileNotFoundError(adapter_path)
            from peft import PeftModel

            model = PeftModel.from_pretrained(
                model, adapter_path, is_trainable=False, local_files_only=True
            )
        self.image_token_index = components.image_token_index
        self.conversation_template = components.conversation_template
        self.process_images = components.process_images
        self.tokenizer_image_token = components.tokenizer_image_token
        self.tokenizer = components.tokenizer
        self.model = model.eval()
        self.model.config.use_cache = True
        self.image_processor = components.image_processor

    def _native_prompt(self, prompt: FormalPrompt) -> str:
        return build_llava_v1_prompt(
            prompt,
            conversation_template=self.conversation_template,
            use_image_start_end=bool(
                getattr(self.model.config, "mm_use_im_start_end", False)
            ),
        )

    @torch.inference_mode()
    def generate(self, sample: FormalInferenceSample, prompt: FormalPrompt) -> str:
        if len(sample.image_paths) != 1:
            raise ValueError("LLaVA-1.5 formal wrapper accepts exactly one registered image")
        with Image.open(sample.image_paths[0]) as source_image:
            image = source_image.convert("RGB").copy()
        image_tensor = self.process_images(
            [image], self.image_processor, self.model.config
        ).to(device=self.device, dtype=torch.float16)
        input_ids = self.tokenizer_image_token(
            self._native_prompt(prompt),
            self.tokenizer,
            self.image_token_index,
            return_tensors="pt",
        ).unsqueeze(0).to(self.device)
        generated = self.model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids, dtype=torch.long),
            images=image_tensor,
            image_sizes=[image.size],
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            num_beams=1,
            repetition_penalty=1.0,
            max_new_tokens=prompt.max_new_tokens,
            use_cache=True,
        )
        return self.tokenizer.batch_decode(
            generated, skip_special_tokens=True
        )[0].strip()


__all__ = [
    "Llava15FormalAdapter",
    "Llava15NativeComponents",
    "build_llava_v1_prompt",
    "install_llava_transformers_compatibility",
    "load_llava15_native_components",
    "llava_user_text",
]
