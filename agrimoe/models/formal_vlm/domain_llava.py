"""Domain LLaVA wrappers for RS-LLaVA and the local Agri-LLaVA reproduction."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image

from agrimoe.evaluation.formal_runner import FormalInferenceSample
from agrimoe.evaluation.formal_vlm import FormalPrompt
from agrimoe.models.formal_vlm.llava import (
    Llava15NativeComponents,
    build_llava_v1_prompt,
    install_llava_transformers_compatibility,
)


def _prepend_source(source_root: Path) -> None:
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    source = str(source_root.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)


def _validate_components(
    components: Llava15NativeComponents,
    *,
    vision_tower_path: Path,
) -> Llava15NativeComponents:
    if components.image_processor is None:
        raise ValueError("domain LLaVA checkpoint did not construct an image processor")
    if int(components.context_length) < 1024:
        raise ValueError("domain LLaVA context length is below the shared limit")
    if components.tokenizer.pad_token_id is None:
        # NeuralChat's released tokenizer has no padding token, while the shared
        # supervised collator requires one for deterministic batched masking.
        fallback = components.tokenizer.unk_token or components.tokenizer.eos_token
        if fallback is None:
            raise ValueError("domain LLaVA tokenizer has no safe padding fallback")
        components.tokenizer.pad_token = fallback
        components.model.config.pad_token_id = components.tokenizer.pad_token_id
    vision_tower = components.model.get_vision_tower()
    if not vision_tower.is_loaded:
        raise RuntimeError("domain LLaVA vision tower did not load")
    if Path(vision_tower.vision_tower_name).resolve() != vision_tower_path.resolve():
        raise RuntimeError("domain LLaVA did not use the audited local vision tower")
    install_llava_transformers_compatibility(components.model)
    return components


def load_rs_llava_native_components(
    model_path: Path,
    *,
    base_model_path: Path,
    source_root: Path,
    vision_tower_path: Path,
    device: str = "cuda",
) -> Llava15NativeComponents:
    """Load and merge the released RS-LLaVA adapter entirely offline."""

    for path in (model_path, base_model_path, vision_tower_path):
        if not path.is_dir():
            raise FileNotFoundError(path)
    _prepend_source(source_root)
    os.environ["AGRIMOE_CLIP_VISION_TOWER"] = str(vision_tower_path.resolve())

    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token
    from llava.model.builder import load_pretrained_model

    tokenizer, model, image_processor, context_length = load_pretrained_model(
        str(model_path.resolve()),
        str(base_model_path.resolve()),
        model_path.name,
        device_map=device,
        device=device,
    )
    return _validate_components(
        Llava15NativeComponents(
            tokenizer=tokenizer,
            model=model,
            image_processor=image_processor,
            conversation_template=conv_templates["llava_v1"],
            process_images=process_images,
            tokenizer_image_token=tokenizer_image_token,
            image_token_index=IMAGE_TOKEN_INDEX,
            context_length=int(context_length),
        ),
        vision_tower_path=vision_tower_path,
    )


def load_agrillava_native_components(
    model_path: Path,
    *,
    source_root: Path,
    vision_tower_path: Path,
    device: str = "cuda",
) -> Llava15NativeComponents:
    """Load the decontaminated two-stage Agri-LLaVA reproduction."""

    for path in (model_path, vision_tower_path):
        if not path.is_dir():
            raise FileNotFoundError(path)
    _prepend_source(source_root)

    from agri_llava.constants import IMAGE_TOKEN_INDEX
    from agri_llava.conversation import conv_templates
    from agri_llava.mm_utils import process_images, tokenizer_image_token
    from agri_llava.model.builder import load_pretrained_model

    tokenizer, model, image_processor, context_length = load_pretrained_model(
        str(model_path.resolve()),
        None,
        "agrillava-reproduction",
        device_map=device,
        device=device,
        use_flash_attn=False,
    )
    return _validate_components(
        Llava15NativeComponents(
            tokenizer=tokenizer,
            model=model,
            image_processor=image_processor,
            conversation_template=conv_templates["llava_v1"],
            process_images=process_images,
            tokenizer_image_token=tokenizer_image_token,
            image_token_index=IMAGE_TOKEN_INDEX,
            context_length=int(context_length),
        ),
        vision_tower_path=vision_tower_path,
    )


def load_domain_llava_components(
    loader_kind: str,
    model_path: Path,
    *,
    source_root: Path,
    vision_tower_path: Path,
    base_model_path: Path | None = None,
    device: str = "cuda",
) -> Llava15NativeComponents:
    """Dispatch one explicitly registered domain-LLaVA identity."""

    if loader_kind == "rs_llava":
        if base_model_path is None:
            raise ValueError("RS-LLaVA requires its registered language base")
        return load_rs_llava_native_components(
            model_path,
            base_model_path=base_model_path,
            source_root=source_root,
            vision_tower_path=vision_tower_path,
            device=device,
        )
    if loader_kind == "agrillava_reproduction":
        return load_agrillava_native_components(
            model_path,
            source_root=source_root,
            vision_tower_path=vision_tower_path,
            device=device,
        )
    raise ValueError(f"unsupported domain LLaVA loader: {loader_kind}")


def load_domain_llava_adaptation_components(
    loader_kind: str,
    model_path: Path,
    *,
    source_root: Path,
    vision_tower_path: Path,
    base_model_path: Path | None,
    lora_rank: int,
    lora_alpha: int,
    adapter_path: Path | None = None,
) -> Llava15NativeComponents:
    """Attach a fresh, auditable q/v LoRA while keeping the domain model frozen."""

    components = load_domain_llava_components(
        loader_kind,
        model_path,
        source_root=source_root,
        vision_tower_path=vision_tower_path,
        base_model_path=base_model_path,
    )
    model = components.model
    model.requires_grad_(False)
    if adapter_path is None:
        # RS-LLaVA is merged before this fresh adaptation. Older PEFT versions
        # leave metadata on the returned base model, which must not name a second
        # hidden adapter in the newly saved checkpoint.
        if hasattr(model, "peft_config"):
            delattr(model, "peft_config")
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
    return replace(components, model=model)


class DomainLlavaFormalAdapter:
    """Generate through RS-LLaVA or Agri-LLaVA with the common prompt contract."""

    native_multi_image = False

    def __init__(
        self,
        loader_kind: str,
        model_path: Path,
        *,
        source_root: Path,
        vision_tower_path: Path,
        base_model_path: Path | None,
        model_id: str,
        adapter_path: Path | None = None,
        device: str = "cuda",
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        components = load_domain_llava_components(
            loader_kind,
            model_path,
            source_root=source_root,
            vision_tower_path=vision_tower_path,
            base_model_path=base_model_path,
            device=str(self.device),
        )
        model = components.model
        if adapter_path is not None:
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
        self.process_images: Callable[..., Any] = components.process_images
        self.tokenizer_image_token: Callable[..., Any] = components.tokenizer_image_token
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
            raise ValueError("domain LLaVA wrappers accept one registered image")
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
        if generated.shape[1] > input_ids.shape[1] and torch.equal(
            generated[:, : input_ids.shape[1]], input_ids
        ):
            generated = generated[:, input_ids.shape[1] :]
        return self.tokenizer.batch_decode(
            generated, skip_special_tokens=True
        )[0].strip()


__all__ = [
    "DomainLlavaFormalAdapter",
    "load_agrillava_native_components",
    "load_domain_llava_adaptation_components",
    "load_domain_llava_components",
    "load_rs_llava_native_components",
]
