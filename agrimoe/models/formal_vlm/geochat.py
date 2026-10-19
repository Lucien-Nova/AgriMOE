"""GeoChat-family wrappers for the shared formal prompt and scoring contract."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from functools import wraps
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image

from agrimoe.evaluation.formal_runner import FormalInferenceSample
from agrimoe.evaluation.formal_vlm import FormalPrompt
from agrimoe.models.formal_vlm.llava import (
    Llava15NativeComponents,
    build_llava_v1_prompt,
)


def install_geochat_transformers_compatibility(model: Any) -> None:
    """Remove modern Transformers arguments unsupported by the frozen GeoChat code."""

    original_forward = model.forward

    @wraps(original_forward)
    def compatible_forward(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("cache_position", None)
        kwargs.pop("image_sizes", None)
        return original_forward(*args, **kwargs)

    model.forward = compatible_forward


def load_geochat_native_components(
    model_path: Path,
    *,
    source_root: Path,
    vision_tower_path: Path,
    device: str = "cuda",
) -> Llava15NativeComponents:
    """Load GeoChat or SkySenseGPT offline through the audited GeoChat runtime."""

    for path in (model_path, source_root, vision_tower_path):
        if not path.is_dir():
            raise FileNotFoundError(path)
    source = str(source_root.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)

    # Checkpoint configs contain remote CLIP identifiers. The audited loader reads
    # this override before model construction, preventing any network lookup.
    os.environ["AGRIMOE_CLIP_VISION_TOWER"] = str(vision_tower_path.resolve())
    from geochat.constants import IMAGE_TOKEN_INDEX
    from geochat.conversation import conv_templates
    from geochat.mm_utils import process_images, tokenizer_image_token
    from geochat.model.builder import load_pretrained_model

    tokenizer, model, image_processor, context_length = load_pretrained_model(
        str(model_path.resolve()),
        None,
        "geochat-7b",
        device_map=device,
        device=device,
    )
    if image_processor is None:
        raise ValueError("GeoChat-family checkpoint did not construct an image processor")
    if int(context_length) < 2048:
        raise ValueError("GeoChat-family context length is below its 504px token budget")
    vision_tower = model.get_vision_tower()
    if not vision_tower.is_loaded:
        raise RuntimeError("GeoChat-family vision tower did not load")
    if Path(vision_tower.vision_tower_name).resolve() != vision_tower_path.resolve():
        raise RuntimeError("GeoChat-family loader did not use the registered CLIP tower")
    install_geochat_transformers_compatibility(model)
    return Llava15NativeComponents(
        tokenizer=tokenizer,
        model=model,
        image_processor=image_processor,
        conversation_template=conv_templates["llava_v1"],
        process_images=process_images,
        tokenizer_image_token=tokenizer_image_token,
        image_token_index=IMAGE_TOKEN_INDEX,
        context_length=int(context_length),
    )


def load_geochat_adaptation_components(
    model_path: Path,
    *,
    source_root: Path,
    vision_tower_path: Path,
    lora_rank: int,
    lora_alpha: int,
    adapter_path: Path | None = None,
) -> Llava15NativeComponents:
    """Attach language-only q/v LoRA and preserve the native multimodal projector."""

    components = load_geochat_native_components(
        model_path,
        source_root=source_root,
        vision_tower_path=vision_tower_path,
    )
    model = components.model
    model.requires_grad_(False)
    if adapter_path is None:
        model = get_peft_model(
            model,
            LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"],
                exclude_modules=r".*vision_tower.*",
                modules_to_save=["mm_projector"],
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    else:
        if not adapter_path.is_dir():
            raise FileNotFoundError(adapter_path)
        model = PeftModel.from_pretrained(
            model,
            adapter_path,
            is_trainable=True,
            local_files_only=True,
        )
    model.config.tokenizer_model_max_length = 2048
    return replace(components, model=model)


class GeoChatFormalAdapter:
    """Run deterministic GeoChat-family generation with the shared semantic prompt."""

    native_multi_image = False

    def __init__(
        self,
        model_path: Path,
        *,
        source_root: Path,
        vision_tower_path: Path,
        model_id: str,
        adapter_path: Path | None = None,
        device: str = "cuda",
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        components = load_geochat_native_components(
            model_path,
            source_root=source_root,
            vision_tower_path=vision_tower_path,
            device=str(self.device),
        )
        model = components.model
        if adapter_path is not None:
            if not adapter_path.is_dir():
                raise FileNotFoundError(adapter_path)
            model = PeftModel.from_pretrained(
                model,
                adapter_path,
                is_trainable=False,
                local_files_only=True,
            )
        self.model = model.eval()
        self.model.config.use_cache = True
        self.tokenizer = components.tokenizer
        self.image_processor = components.image_processor
        self.conversation_template = components.conversation_template
        self.process_images = components.process_images
        self.tokenizer_image_token = components.tokenizer_image_token
        self.image_token_index = components.image_token_index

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
            raise ValueError("GeoChat-family wrappers accept one registered image")
        with Image.open(sample.image_paths[0]) as source_image:
            image = source_image.convert("RGB").copy()
        images = self.process_images(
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
            images=images,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            num_beams=1,
            repetition_penalty=1.0,
            max_new_tokens=prompt.max_new_tokens,
            use_cache=True,
        )
        # Legacy GeoChat returns the prompt prefix, while newer generation APIs may
        # return only generated tokens. Support both without inspecting references.
        if generated.shape[1] > input_ids.shape[1] and torch.equal(
            generated[:, : input_ids.shape[1]], input_ids
        ):
            generated = generated[:, input_ids.shape[1] :]
        return self.tokenizer.batch_decode(
            generated, skip_special_tokens=True
        )[0].strip()


__all__ = [
    "GeoChatFormalAdapter",
    "install_geochat_transformers_compatibility",
    "load_geochat_adaptation_components",
    "load_geochat_native_components",
]
