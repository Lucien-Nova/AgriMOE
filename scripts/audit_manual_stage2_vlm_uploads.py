#!/usr/bin/env python3
"""Audit manually uploaded Stage 2 VLM checkpoints without allocating a GPU."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoTokenizer

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "geochat_7b": {
        "display_name": "GeoChat-7B",
        "priority": "P0",
        "role": "remote-sensing VLM baseline",
        "artifact_roots": ["geochat_7b/GeoChat/GeoChat-7B-weight"],
        "required": [
            "geochat_7b/GeoChat/GeoChat-7B-weight/config.json",
            "geochat_7b/GeoChat/GeoChat-7B-weight/pytorch_model.bin.index.json",
            "geochat_7b/GeoChat/GeoChat-7B-weight/pytorch_model-00001-of-00002.bin",
            "geochat_7b/GeoChat/GeoChat-7B-weight/pytorch_model-00002-of-00002.bin",
            "geochat_7b/GeoChat/GeoChat-7B-weight/tokenizer.model",
            "geochat_7b/GeoChat/GeoChat-7B-weight/tokenizer_config.json",
        ],
        "index_files": [
            "geochat_7b/GeoChat/GeoChat-7B-weight/pytorch_model.bin.index.json"
        ],
        "tokenizer_root": "geochat_7b/GeoChat/GeoChat-7B-weight",
        "model_sources": [
            {
                "repo_id": "MBZUAI/geochat-7B",
                "revision": "cca91eb4c40d833c60579a5af95a7514181fe291",
            }
        ],
        "code_sources": [
            {
                "path": "third_party/baselines/stage2_vlm/geochat",
                "repo": "https://github.com/mbzuai-oryx/GeoChat.git",
                "revision": "4850920e005a849bd224d0ce35aa9db031fa5155",
                "require_clean": True,
            }
        ],
        "runtime_dependencies": [
            {
                "name": "openai/clip-vit-large-patch14-336",
                "reason": "config.mm_vision_tower",
                "local_candidates": [
                    "models/baselines/runtime_dependencies/openai--clip-vit-large-patch14-336"
                ],
                "required_files": [
                    "config.json",
                    "preprocessor_config.json",
                    "pytorch_model.bin",
                    "tokenizer.json",
                ],
                "expected_sha256": {
                    "pytorch_model.bin": (
                        "c6032c2e0caae3dc2d4fba35535fa6307dbb49df59c7e182b1bc4b3329b81801"
                    )
                },
                "revision": "ce19dc912ca5cd21c8a653c79e251e808ccabcd1",
            }
        ],
    },
    "skysensegpt_7b": {
        "display_name": "SkySenseGPT-7B-CLIP-ViT",
        "priority": "P0",
        "role": "remote-sensing fine-grained VLM baseline",
        "artifact_roots": ["skysensegpt_7b/SkySensneGPT-7B-weight"],
        "required": [
            "skysensegpt_7b/SkySensneGPT-7B-weight/config.json",
            "skysensegpt_7b/SkySensneGPT-7B-weight/pytorch_model.bin.index.json",
            "skysensegpt_7b/SkySensneGPT-7B-weight/pytorch_model-00001-of-00002.bin",
            "skysensegpt_7b/SkySensneGPT-7B-weight/pytorch_model-00002-of-00002.bin",
            "skysensegpt_7b/SkySensneGPT-7B-weight/tokenizer.model",
            "skysensegpt_7b/SkySensneGPT-7B-weight/tokenizer_config.json",
        ],
        "index_files": [
            "skysensegpt_7b/SkySensneGPT-7B-weight/pytorch_model.bin.index.json"
        ],
        "tokenizer_root": "skysensegpt_7b/SkySensneGPT-7B-weight",
        "model_sources": [
            {
                "repo_id": "ll-13/SkySenseGPT-7B-CLIP-ViT",
                "revision": "81aa3fb658af855b3b1e8724ab6fe23c83db4702",
            }
        ],
        "code_sources": [
            {
                "path": "third_party/baselines/stage2_vlm/skysensegpt",
                "repo": "https://github.com/Luo-Z13/SkySenseGPT.git",
                "revision": "521f97e4adb12eea86da878ba7b608ce4a0eea13",
                "require_clean": True,
            },
            {
                "path": "third_party/baselines/stage2_vlm/geochat",
                "repo": "https://github.com/mbzuai-oryx/GeoChat.git",
                "revision": "4850920e005a849bd224d0ce35aa9db031fa5155",
                "require_clean": True,
                "reason": "official SkySenseGPT evaluation scripts import the GeoChat runtime",
            },
        ],
        "runtime_dependencies": [
            {
                "name": "CLIP ViT-L/14-336",
                "reason": "config.mm_vision_tower uses a non-local path",
                "local_candidates": [
                    "models/baselines/runtime_dependencies/openai--clip-vit-large-patch14-336"
                ],
                "required_files": [
                    "config.json",
                    "preprocessor_config.json",
                    "pytorch_model.bin",
                    "tokenizer.json",
                ],
                "expected_sha256": {
                    "pytorch_model.bin": (
                        "c6032c2e0caae3dc2d4fba35535fa6307dbb49df59c7e182b1bc4b3329b81801"
                    )
                },
                "revision": "ce19dc912ca5cd21c8a653c79e251e808ccabcd1",
            }
        ],
    },
    "rs_llava": {
        "display_name": "RS-LLaVA-v1.5-7B-LoRA",
        "priority": "P1",
        "role": "extended remote-sensing VLM baseline",
        "artifact_roots": [
            "rs_llava/RS-LLaVA/RS-llava-v1.5-7b-LoRA",
            "rs_llava/RS-LLaVA/neural-chat-7b-v3-3",
        ],
        "required": [
            "rs_llava/RS-LLaVA/RS-llava-v1.5-7b-LoRA/adapter_config.json",
            "rs_llava/RS-LLaVA/RS-llava-v1.5-7b-LoRA/adapter_model.bin",
            "rs_llava/RS-LLaVA/RS-llava-v1.5-7b-LoRA/non_lora_trainables.bin",
            "rs_llava/RS-LLaVA/neural-chat-7b-v3-3/config.json",
            "rs_llava/RS-LLaVA/neural-chat-7b-v3-3/model.safetensors.index.json",
            "rs_llava/RS-LLaVA/neural-chat-7b-v3-3/model-00001-of-00002.safetensors",
            "rs_llava/RS-LLaVA/neural-chat-7b-v3-3/model-00002-of-00002.safetensors",
            "rs_llava/RS-LLaVA/neural-chat-7b-v3-3/tokenizer.model",
        ],
        "index_files": [
            "rs_llava/RS-LLaVA/neural-chat-7b-v3-3/model.safetensors.index.json",
            "rs_llava/RS-LLaVA/neural-chat-7b-v3-3/pytorch_model.bin.index.json",
        ],
        "tokenizer_root": "rs_llava/RS-LLaVA/neural-chat-7b-v3-3",
        "model_sources": [
            {
                "repo_id": "BigData-KSU/RS-llava-v1.5-7b-LoRA",
                "revision": "d6a879d79a1abf8dff204e92d33665bcc886b6f7",
            },
            {
                "repo_id": "Intel/neural-chat-7b-v3-3",
                "revision": "7506dfc5fb325a8a8e0c4f9a6a001671833e5b8e",
            },
        ],
        "archive_code_sources": [
            {
                "path": "third_party/baselines/stage2_vlm/rs_llava",
                "lock_file": "third_party/baselines/stage2_vlm/rs_llava/SOURCE_LOCK.json",
                "repo": "https://github.com/BigData-KSU/RS-LLaVA.git",
                "revision": "106c40b00bf4699147679d3e899aaa2b3ec80c92",
                "archive_url": (
                    "https://codeload.github.com/BigData-KSU/RS-LLaVA/tar.gz/"
                    "106c40b00bf4699147679d3e899aaa2b3ec80c92"
                ),
                "archive_sha256": (
                    "32120d17611141021b0a9c7b00fbee5495599c503a604630521f87450976ae34"
                ),
                "code_tree_sha256": (
                    "0257781f4f479f4c7c9df45222801dc25f1b94b9d3882c523ecdd2a5d52d035f"
                ),
            }
        ],
        "runtime_dependencies": [
            {
                "name": "openai/clip-vit-large-patch14",
                "reason": "adapter config.mm_vision_tower",
                "local_candidates": [
                    "models/baselines/runtime_dependencies/openai--clip-vit-large-patch14"
                ],
                "required_files": [
                    "config.json",
                    "preprocessor_config.json",
                    "pytorch_model.bin",
                    "tokenizer.json",
                ],
                "expected_sha256": {
                    "pytorch_model.bin": (
                        "f1a17cdbe0f36fec524f5cafb1c261ea3bbbc13e346e0f74fc9eb0460dedd0d3"
                    )
                },
                "revision": "32bd64288804d66eefd0ccbe215aa642df71cc41",
            }
        ],
    },
    "rsgpt": {
        "display_name": "RSGPT-13B",
        "priority": "P1",
        "role": "extended InstructBLIP remote-sensing baseline",
        "artifact_roots": ["rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b"],
        "required": [
            "rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b/config.json",
            "rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b/pytorch_model.bin.index.json",
            "rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b/pytorch_model-00001-of-00003.bin",
            "rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b/pytorch_model-00002-of-00003.bin",
            "rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b/pytorch_model-00003-of-00003.bin",
            "rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b/tokenizer.model",
        ],
        "index_files": [
            "rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b/pytorch_model.bin.index.json"
        ],
        "tokenizer_root": "rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b",
        "model_sources": [
            {
                "repo_id": "lmsys/vicuna-13b-v1.5",
                "revision": "c8327bf999adbd2efe2e75f6509fa01436100dc2",
                "component_only": True,
            }
        ],
        "unversioned_code_roots": ["rsgpt/RSGPT-main/RSGPT-main"],
        "runtime_dependencies": [
            {
                "name": "RSGPT domain checkpoint",
                "reason": "eval config points to checkpoint_4.pth, but no RSGPT .pth is uploaded",
                "core_component": True,
                "local_candidates": [
                    "models/baselines/manual_uploads/stage2_vlm/rsgpt/RSGPT-main/"
                    "RSGPT-weight/checkpoint_4.pth"
                ],
            },
            {
                "name": "InstructBLIP Vicuna-13B trimmed checkpoint",
                "reason": "base model config.pretrained",
                "local_candidates": [
                    "models/baselines/runtime_dependencies/instruct_blip_vicuna13b_trimmed.pth"
                ],
            },
        ],
    },
    "skyeyegpt": {
        "display_name": "SkyEyeGPT",
        "priority": "P1",
        "role": "extended remote-sensing MiniGPT-v2 baseline",
        "artifact_roots": [
            "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf",
            "skyeyegpt/SkyEyeGPT/SkyEyeGPT-7B-weight",
        ],
        "standalone_artifacts": ["skyeyegpt/SkyEyeGPT/SkyEyeGPT.pth"],
        "required": [
            "skyeyegpt/SkyEyeGPT/SkyEyeGPT.pth",
            "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf/config.json",
            "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf/model.safetensors.index.json",
            "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf/model-00001-of-00002.safetensors",
            "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf/model-00002-of-00002.safetensors",
            "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf/tokenizer.model",
            "skyeyegpt/SkyEyeGPT/MiniGPT-4/eval_configs/skyeyegpt_eval.yaml",
        ],
        "index_files": [
            "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf/model.safetensors.index.json",
            "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf/pytorch_model.bin.index.json",
            "skyeyegpt/SkyEyeGPT/SkyEyeGPT-7B-weight/pytorch_model.bin.index.json",
        ],
        "tokenizer_root": "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf",
        "model_sources": [
            {
                "repo_id": "ZhanYang-nwpu/SkyEyeGPT",
                "revision": "922039c984ee5c59e159bb5231e97c7e96135c99",
            },
            {
                "repo_id": "meta-llama/Llama-2-7b-chat-hf",
                "revision": "f5db02db724555f92da89c216ac04704f23d4590",
            },
        ],
        "code_sources": [
            {
                "path": "models/baselines/manual_uploads/stage2_vlm/skyeyegpt/"
                "SkyEyeGPT/MiniGPT-4",
                "repo": "https://github.com/Vision-CAIR/MiniGPT-4.git",
                "revision": "d94738a7626ec43eba6c2cddf3cd2043f1a9689a",
                "require_clean": True,
                "known_dirty": True,
            }
        ],
        "runtime_dependencies": [
            {
                "name": "EVA ViT-G",
                "reason": "create_eva_vit_g downloads eva_vit_g.pth before loading SkyEyeGPT.pth",
                "local_candidates": [
                    "models/baselines/runtime_dependencies/eva_vit_g.pth",
                    "/home/remote/lichen/.cache/torch/hub/checkpoints/eva_vit_g.pth",
                ],
            }
        ],
    },
    "agrichat_7b": {
        "display_name": "AgriChat-7B LoRA",
        "priority": "P1",
        "role": "extended agriculture VLM baseline",
        "artifact_roots": ["agrichat_7b/AgriChat_weight"],
        "required": [
            "agrichat_7b/AgriChat_weight/adapter_config.json",
            "agrichat_7b/AgriChat_weight/adapter_model.safetensors",
        ],
        "model_sources": [
            {
                "repo_id": "boudiafA/AgriChat",
                "revision": "e313815109845f699eb89ed51015375ccca2e9c2",
            }
        ],
        "runtime_dependencies": [
            {
                "name": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
                "reason": "adapter_config.base_model_name_or_path",
                "local_candidates": [
                    "models/baselines/runtime_dependencies/llava-onevision-qwen2-7b-ov-hf"
                ],
                "required_files": [
                    "config.json",
                    "model.safetensors.index.json",
                    "preprocessor_config.json",
                ],
            }
        ],
    },
}


# LFS SHA-256 values are frozen from the official repositories and revisions above.
EXPECTED_SHA256 = {
    "agrichat_7b/AgriChat_weight/adapter_model.safetensors":
        "c82cc6bfbff612dcd72e28c6365e2bf680cfdad59de50b27673f1e2de4c91896",
    "geochat_7b/GeoChat/GeoChat-7B-weight/pytorch_model-00001-of-00002.bin":
        "c07dfeb86c2f9e0b3081568fc5b9cb9482e55fe5d7bb246f5bcb28d9d74416ee",
    "geochat_7b/GeoChat/GeoChat-7B-weight/pytorch_model-00002-of-00002.bin":
        "2a479eb04a95c0e802057268261064772eff2351cf560236f1d93ca35b62be35",
    "geochat_7b/GeoChat/GeoChat-7B-weight/tokenizer.model":
        "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
    "skysensegpt_7b/SkySensneGPT-7B-weight/pytorch_model-00001-of-00002.bin":
        "d4904f3303bc7d791f8cbda4c2fbe8152360575e9447f741a50c542881f9ea80",
    "skysensegpt_7b/SkySensneGPT-7B-weight/pytorch_model-00002-of-00002.bin":
        "f284f47338a5aa2ab4410a6253d0395d651525cf68e694d74b850d35e433a72a",
    "skysensegpt_7b/SkySensneGPT-7B-weight/tokenizer.model":
        "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
    "rs_llava/RS-LLaVA/RS-llava-v1.5-7b-LoRA/adapter_model.bin":
        "f9c48d043f0ff965da13a2e11e7dd6a6b03ef3952c955505f0d88db338f4aaee",
    "rs_llava/RS-LLaVA/RS-llava-v1.5-7b-LoRA/non_lora_trainables.bin":
        "f2c20b9d3872798ab14c285c0f6adf4d274064a6392a0de55a6fc3c384061d47",
    "rs_llava/RS-LLaVA/neural-chat-7b-v3-3/model-00001-of-00002.safetensors":
        "0e926aef2ff0078c67ec4ea351ca3c8085dc7c7505d5175abcc34761726fac8b",
    "rs_llava/RS-LLaVA/neural-chat-7b-v3-3/model-00002-of-00002.safetensors":
        "f2dc220d341178092cc0e2c73aea38edab113c3e4309f4bc401d97d7eda0a3cc",
    "rs_llava/RS-LLaVA/neural-chat-7b-v3-3/pytorch_model-00001-of-00002.bin":
        "dfd77d00d89146c1ffd60c956d1d4912e9aea36dad1ae614237f6768469f3972",
    "rs_llava/RS-LLaVA/neural-chat-7b-v3-3/pytorch_model-00002-of-00002.bin":
        "b4cb82ebe74306c39f8a49daf328bf11a767e66b23f99f893ad569faba2d917f",
    "rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b/pytorch_model-00001-of-00003.bin":
        "e9b54ba4bf8f87c6129f1e35c63d1ed248971d827ee5559f1a3bb48b39e43187",
    "rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b/pytorch_model-00002-of-00003.bin":
        "ade40ae3180cbe5553278edb8e61ff4f2059f62be12b06f253b373838c199221",
    "rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b/pytorch_model-00003-of-00003.bin":
        "b4bd8cf2ab7e7bf22aaaf9b35ec5d41602d83f5a97bb82e17662ffe0a20ab215",
    "rsgpt/RSGPT-main/RSGPT-weight/vicuna-13b/tokenizer.model":
        "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
    "skyeyegpt/SkyEyeGPT/SkyEyeGPT.pth":
        "946fc97784d2ff554deb076088e890b3e60c2d6d9af7327a38262f3a0e610f1f",
    "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf/model-00001-of-00002.safetensors":
        "66dec18c9f1705b9387d62f8485f4e7d871ca388718786737ed3c72dbfaac9fb",
    "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf/model-00002-of-00002.safetensors":
        "0fd6895090da1b2ccffdb93964847709a3b31e6b69fe7dc5a480dce37c811b1d",
    "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf/pytorch_model-00001-of-00002.bin":
        "aa5ed69a0bc6fb6c520651607f0d857f2aac245e721087d706926cf032887342",
    "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf/pytorch_model-00002-of-00002.bin":
        "1de3167f93dcd7c26ac5ad7077dfa987f2bc18e10078ccca6c975b2825c74827",
    "skyeyegpt/SkyEyeGPT/Llama-2-7b-chat-hf/tokenizer.model":
        "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
    "skyeyegpt/SkyEyeGPT/SkyEyeGPT-7B-weight/pytorch_model-00001-of-00002.bin":
        "d4904f3303bc7d791f8cbda4c2fbe8152360575e9447f741a50c542881f9ea80",
    "skyeyegpt/SkyEyeGPT/SkyEyeGPT-7B-weight/pytorch_model-00002-of-00002.bin":
        "f284f47338a5aa2ab4410a6253d0395d651525cf68e694d74b850d35e433a72a",
}


WEIGHT_SUFFIXES = {".bin", ".pth", ".pt", ".ckpt", ".safetensors"}
ARTIFACT_NAMES = {
    "config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "adapter_config.json",
    "trainer_state.json",
    "README.md",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--upload-root",
        type=Path,
        default=Path("models/baselines/manual_uploads/stage2_vlm"),
    )
    parser.add_argument(
        "--registry-output",
        type=Path,
        default=Path("AgriMoE/outputs/formal_comparisons_v1/registry/"
                     "manual_vlm_upload_audit_v1.json"),
    )
    parser.add_argument(
        "--checksum-output",
        type=Path,
        default=Path("AgriMoE/outputs/formal_comparisons_v1/registry/"
                     "manual_vlm_upload_sha256_v1.json"),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--reuse-existing-checksums",
        action="store_true",
        help="Reuse a prior SHA-256 only when the registered path and byte size are unchanged.",
    )
    return parser.parse_args()


def resolve_path(path: Path, workspace: Path) -> Path:
    return path.expanduser().resolve() if path.is_absolute() else (workspace / path).resolve()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_lfs_pointer(path: Path) -> bool:
    if path.stat().st_size > 1024:
        return False
    return path.read_bytes().startswith(b"version https://git-lfs.github.com/spec/v1")


def artifact_paths(spec: dict[str, Any], upload_root: Path) -> list[Path]:
    paths: set[Path] = set()
    for relative_root in spec.get("artifact_roots", []):
        root = upload_root / relative_root
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or {".git", ".cache", "dataset"} & set(path.parts):
                continue
            if path.suffix in WEIGHT_SUFFIXES or path.name in ARTIFACT_NAMES:
                paths.add(path)
            elif path.name.endswith(".index.json"):
                paths.add(path)
    for relative_path in spec.get("standalone_artifacts", []):
        path = upload_root / relative_path
        if path.is_file():
            paths.add(path)
    return sorted(paths)


def tensor_summary(value: Any) -> dict[str, Any]:
    tensors: dict[str, torch.Tensor] = {}
    if isinstance(value, dict):
        tensors = {str(key): item for key, item in value.items() if isinstance(item, torch.Tensor)}
        if not tensors and isinstance(value.get("model"), dict):
            tensors = {
                str(key): item
                for key, item in value["model"].items()
                if isinstance(item, torch.Tensor)
            }
    key_digest = hashlib.sha256()
    dtypes: dict[str, int] = defaultdict(int)
    parameter_count = 0
    for key in sorted(tensors):
        tensor = tensors[key]
        shape = tuple(int(size) for size in tensor.shape)
        dtype = str(tensor.dtype)
        key_digest.update(f"{key}|{shape}|{dtype}\n".encode())
        dtypes[dtype] += 1
        parameter_count += tensor.numel()
    return {
        "tensor_count": len(tensors),
        "parameter_count": parameter_count,
        "dtype_tensor_counts": dict(sorted(dtypes.items())),
        "tensor_metadata_sha256": key_digest.hexdigest(),
        "tensor_keys": sorted(tensors),
    }


def inspect_safetensors(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        header_size = int.from_bytes(handle.read(8), "little")
        if header_size <= 0 or header_size > path.stat().st_size - 8:
            raise ValueError("invalid safetensors header length")
        header = json.loads(handle.read(header_size))
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    payload_size = path.stat().st_size - 8 - header_size
    max_offset = 0
    dtypes: dict[str, int] = defaultdict(int)
    parameter_count = 0
    metadata_digest = hashlib.sha256()
    for key in sorted(tensors):
        metadata = tensors[key]
        start, end = metadata["data_offsets"]
        if not 0 <= start <= end <= payload_size:
            raise ValueError(f"safetensors data offset is out of bounds: {key}")
        max_offset = max(max_offset, end)
        shape = tuple(int(size) for size in metadata["shape"])
        parameter_count += product(shape)
        dtypes[str(metadata["dtype"])] += 1
        metadata_digest.update(f"{key}|{shape}|{metadata['dtype']}\n".encode())
    return {
        "format": "safetensors",
        "header_size": header_size,
        "payload_size": payload_size,
        "maximum_data_offset": max_offset,
        "tensor_count": len(tensors),
        "parameter_count": parameter_count,
        "dtype_tensor_counts": dict(sorted(dtypes.items())),
        "tensor_metadata_sha256": metadata_digest.hexdigest(),
        "tensor_keys": sorted(tensors),
    }


def product(shape: tuple[int, ...]) -> int:
    result = 1
    for size in shape:
        result *= size
    return result


def inspect_torch_checkpoint(path: Path) -> dict[str, Any]:
    if not zipfile.is_zipfile(path):
        raise ValueError("checkpoint is not a modern PyTorch ZIP archive")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if not members or not any(member.filename.endswith("data.pkl") for member in members):
            raise ValueError("PyTorch archive has no data.pkl")
        archive_summary = {
            "archive_member_count": len(members),
            "archive_uncompressed_bytes": sum(member.file_size for member in members),
        }

    # mmap=True reconstructs tensor metadata while keeping tensor storage off resident RAM.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    summary = tensor_summary(checkpoint)
    del checkpoint
    gc.collect()
    return {"format": "pytorch_zip", **archive_summary, **summary}


def inspect_weight(path: Path) -> dict[str, Any]:
    if path.suffix == ".safetensors":
        return inspect_safetensors(path)
    return inspect_torch_checkpoint(path)


def audit_index(index_path: Path) -> dict[str, Any]:
    payload = json.loads(index_path.read_text())
    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("index has no non-empty weight_map")
    references = sorted(set(str(value) for value in weight_map.values()))
    missing = [name for name in references if not (index_path.parent / name).is_file()]
    pointer_files = [
        name for name in references if (index_path.parent / name).is_file()
        and is_lfs_pointer(index_path.parent / name)
    ]
    return {
        "tensor_count": len(weight_map),
        "referenced_shards": references,
        "missing_shards": missing,
        "lfs_pointer_shards": pointer_files,
        "metadata_total_size": payload.get("metadata", {}).get("total_size"),
    }


def crosscheck_index_tensor_keys(
    index_path: Path,
    upload_root: Path,
    weights: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    weight_map = json.loads(index_path.read_text())["weight_map"]
    expected_by_shard: dict[str, set[str]] = defaultdict(set)
    for tensor_key, shard_name in weight_map.items():
        expected_by_shard[str(shard_name)].add(str(tensor_key))
    mismatches = []
    shard_records = {}
    for shard_name, expected_keys in sorted(expected_by_shard.items()):
        shard_path = index_path.parent / shard_name
        relative = str(shard_path.relative_to(upload_root))
        actual_keys = set(weights.get(relative, {}).get("tensor_keys", []))
        missing_keys = sorted(expected_keys - actual_keys)
        unexpected_keys = sorted(actual_keys - expected_keys)
        if missing_keys or unexpected_keys:
            mismatches.append(relative)
        shard_records[relative] = {
            "expected_tensor_count": len(expected_keys),
            "actual_tensor_count": len(actual_keys),
            "missing_tensor_key_count": len(missing_keys),
            "unexpected_tensor_key_count": len(unexpected_keys),
            "tensor_keys_match": not missing_keys and not unexpected_keys,
        }
    return {"shards": shard_records, "mismatched_shards": mismatches}


def audit_tokenizer(root: Path) -> dict[str, Any]:
    try:
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, use_fast=False)
        return {
            "ok": True,
            "class": tokenizer.__class__.__name__,
            "vocab_size": len(tokenizer),
        }
    except Exception as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}


def git_value(path: Path, *args: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(path), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def audit_code_source(source: dict[str, Any], workspace: Path) -> dict[str, Any]:
    path = resolve_path(Path(source["path"]), workspace)
    revision = git_value(path, "rev-parse", "HEAD") if path.is_dir() else None
    remote = git_value(path, "remote", "get-url", "origin") if path.is_dir() else None
    changed = git_value(path, "diff", "--name-only") if path.is_dir() else None
    staged = git_value(path, "diff", "--cached", "--name-only") if path.is_dir() else None
    dirty = bool(changed or staged or source.get("known_dirty", False))
    return {
        **source,
        "exists": path.is_dir(),
        "observed_revision": revision,
        "observed_remote": remote,
        "revision_match": revision == source["revision"],
        "remote_match": remote == source["repo"],
        "tracked_worktree_dirty": dirty,
        "ready": bool(
            path.is_dir()
            and revision == source["revision"]
            and remote == source["repo"]
            and (not source.get("require_clean", False) or not dirty)
        ),
    }


def audit_archive_code_source(source: dict[str, Any], workspace: Path) -> dict[str, Any]:
    path = resolve_path(Path(source["path"]), workspace)
    lock_path = resolve_path(Path(source["lock_file"]), workspace)
    lock_payload: dict[str, Any] = {}
    lock_error = None
    try:
        lock_payload = json.loads(lock_path.read_text())
    except Exception as error:
        lock_error = f"{type(error).__name__}: {error}"
    observed_tree = code_tree_sha256(path) if path.is_dir() else None
    expected_fields = {
        "repository": source["repo"],
        "revision": source["revision"],
        "archive_url": source["archive_url"],
        "archive_sha256": source["archive_sha256"],
        "code_tree_sha256": source["code_tree_sha256"],
    }
    lock_match = all(lock_payload.get(key) == value for key, value in expected_fields.items())
    tree_match = bool(
        observed_tree and observed_tree["tree_sha256"] == source["code_tree_sha256"]
    )
    return {
        **source,
        "exists": path.is_dir(),
        "lock_exists": lock_path.is_file(),
        "lock_error": lock_error,
        "lock_match": lock_match,
        "observed_code_tree": observed_tree,
        "tree_match": tree_match,
        "ready": bool(path.is_dir() and lock_path.is_file() and lock_match and tree_match),
    }


def code_tree_sha256(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = 0
    allowed = {".py", ".sh", ".json", ".yaml", ".yml", ".toml", ".txt", ".md"}
    for file_path in sorted(path.rglob("*")):
        if not file_path.is_file() or file_path.suffix not in allowed:
            continue
        if file_path.name == "SOURCE_LOCK.json":
            continue
        if {".git", "__pycache__", "tmp_skyeyegpt_eval"} & set(file_path.parts):
            continue
        relative = file_path.relative_to(path)
        digest.update(str(relative).encode())
        digest.update(b"\0")
        digest.update(file_sha256(file_path).encode())
        digest.update(b"\n")
        count += 1
    return {"path": str(path), "file_count": count, "tree_sha256": digest.hexdigest()}


def dependency_status(dependency: dict[str, Any], workspace: Path) -> dict[str, Any]:
    candidates = [resolve_path(Path(path), workspace) for path in dependency["local_candidates"]]
    present = [str(path) for path in candidates if path.is_file() or path.is_dir()]
    ready_paths = []
    validation_errors = []
    required_files = dependency.get("required_files", [])
    expected_sha256 = dependency.get("expected_sha256", {})
    for candidate in candidates:
        if candidate.is_file() and not required_files:
            ready_paths.append(str(candidate))
            continue
        if not candidate.is_dir():
            continue
        missing = [name for name in required_files if not (candidate / name).is_file()]
        if missing:
            validation_errors.append(f"{candidate}: missing {missing}")
            continue
        mismatches = []
        for relative, expected in expected_sha256.items():
            path = candidate / relative
            if file_sha256(path) != expected:
                mismatches.append(relative)
        if mismatches:
            validation_errors.append(f"{candidate}: SHA-256 mismatch {mismatches}")
            continue
        ready_paths.append(str(candidate))
    return {
        **dependency,
        "present_paths": present,
        "ready_paths": ready_paths,
        "validation_errors": validation_errors,
        "ready": bool(ready_paths),
    }


def atomic_write_json(path: Path, payload: dict[str, Any], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    workspace = args.workspace.expanduser().resolve()
    upload_root = resolve_path(args.upload_root, workspace)
    registry_output = resolve_path(args.registry_output, workspace)
    checksum_output = resolve_path(args.checksum_output, workspace)
    if not upload_root.is_dir():
        raise FileNotFoundError(f"upload root does not exist: {upload_root}")

    artifact_owners: dict[Path, set[str]] = defaultdict(set)
    for model_id, spec in MODEL_SPECS.items():
        for path in artifact_paths(spec, upload_root):
            artifact_owners[path].add(model_id)

    previous_checksums: dict[str, dict[str, Any]] = {}
    if args.reuse_existing_checksums and checksum_output.is_file():
        previous_payload = json.loads(checksum_output.read_text())
        previous_checksums = previous_payload.get("artifacts", {})

    checksums: dict[str, dict[str, Any]] = {}
    print(f"Auditing {len(artifact_owners)} registered artifacts with low-priority I/O...")
    for number, path in enumerate(sorted(artifact_owners), start=1):
        relative = str(path.relative_to(upload_root))
        previous = previous_checksums.get(relative, {})
        size_bytes = path.stat().st_size
        if previous.get("size_bytes") == size_bytes and previous.get("sha256"):
            sha256 = str(previous["sha256"])
            hash_mode = "reused_after_size_match"
        else:
            sha256 = file_sha256(path)
            hash_mode = "computed"
        expected = EXPECTED_SHA256.get(relative)
        checksums[relative] = {
            "size_bytes": size_bytes,
            "sha256": sha256,
            "hash_mode": hash_mode,
            "expected_official_sha256": expected,
            "official_sha256_match": expected is None or sha256 == expected,
            "owners": sorted(artifact_owners[path]),
        }
        print(f"[{number:02d}/{len(artifact_owners):02d}] {relative}", flush=True)

    model_records = []
    for model_id, spec in MODEL_SPECS.items():
        missing_required = [
            relative for relative in spec["required"] if not (upload_root / relative).is_file()
        ]
        lfs_pointers = [
            relative
            for relative in spec["required"]
            if (upload_root / relative).is_file() and is_lfs_pointer(upload_root / relative)
        ]
        indexes = {}
        index_errors = []
        for relative in spec.get("index_files", []):
            path = upload_root / relative
            if not path.is_file():
                index_errors.append(f"missing index: {relative}")
                continue
            try:
                indexes[relative] = audit_index(path)
            except Exception as error:
                index_errors.append(f"{relative}: {type(error).__name__}: {error}")

        weights = {}
        weight_errors = []
        for path in artifact_paths(spec, upload_root):
            if path.suffix not in WEIGHT_SUFFIXES:
                continue
            relative = str(path.relative_to(upload_root))
            try:
                weights[relative] = inspect_weight(path)
            except Exception as error:
                weight_errors.append(f"{relative}: {type(error).__name__}: {error}")

        json_errors = []
        for path in artifact_paths(spec, upload_root):
            if path.suffix != ".json":
                continue
            try:
                json.loads(path.read_text())
            except Exception as error:
                relative = str(path.relative_to(upload_root))
                json_errors.append(f"{relative}: {type(error).__name__}: {error}")

        for relative, index_record in indexes.items():
            key_check = crosscheck_index_tensor_keys(upload_root / relative, upload_root, weights)
            index_record["tensor_key_crosscheck"] = key_check
            if key_check["mismatched_shards"]:
                index_errors.append(
                    f"{relative}: tensor key mismatch in {key_check['mismatched_shards']}"
                )

        tokenizer = None
        if spec.get("tokenizer_root"):
            tokenizer = audit_tokenizer(upload_root / spec["tokenizer_root"])
        code_sources = [
            audit_code_source(source, workspace) for source in spec.get("code_sources", [])
        ]
        archive_code_sources = [
            audit_archive_code_source(source, workspace)
            for source in spec.get("archive_code_sources", [])
        ]
        unversioned_code = [
            code_tree_sha256(upload_root / relative)
            for relative in spec.get("unversioned_code_roots", [])
            if (upload_root / relative).is_dir()
        ]
        dependencies = [
            dependency_status(dependency, workspace)
            for dependency in spec.get("runtime_dependencies", [])
        ]
        missing_core_components = [
            dependency["name"]
            for dependency in dependencies
            if dependency.get("core_component", False) and not dependency["ready"]
        ]
        owned_checksums = {
            relative: record
            for relative, record in checksums.items()
            if model_id in record["owners"]
        }
        source_hash_mismatches = [
            relative
            for relative, record in owned_checksums.items()
            if record["expected_official_sha256"] is not None
            and not record["official_sha256_match"]
        ]
        structural_ready = not (
            missing_required
            or missing_core_components
            or lfs_pointers
            or index_errors
            or json_errors
            or weight_errors
            or source_hash_mismatches
        )
        tokenizer_ready = tokenizer is None or tokenizer["ok"]
        code_ready = (
            all(source["ready"] for source in code_sources)
            and all(source["ready"] for source in archive_code_sources)
            and not unversioned_code
        )
        dependencies_ready = all(dependency["ready"] for dependency in dependencies)
        if not structural_ready or not tokenizer_ready:
            eligibility = "INVALID_OR_INCOMPLETE_UPLOAD"
        elif not code_ready:
            eligibility = "BLOCKED_CODE_PROVENANCE"
        elif not dependencies_ready:
            eligibility = "BLOCKED_RUNTIME_DEPENDENCY"
        else:
            eligibility = "READY_FOR_GPU_SMOKE"
        model_records.append(
            {
                "model_id": model_id,
                "display_name": spec["display_name"],
                "priority": spec["priority"],
                "role": spec["role"],
                "eligibility": eligibility,
                "structural_ready": structural_ready,
                "tokenizer_ready": tokenizer_ready,
                "code_ready": code_ready,
                "runtime_dependencies_ready": dependencies_ready,
                "missing_required_files": missing_required,
                "missing_core_components": missing_core_components,
                "lfs_pointer_files": lfs_pointers,
                "source_hash_mismatches": source_hash_mismatches,
                "index_errors": index_errors,
                "json_errors": json_errors,
                "weight_errors": weight_errors,
                "indexes": indexes,
                "weights": weights,
                "tokenizer": tokenizer,
                "model_sources": spec.get("model_sources", []),
                "code_sources": code_sources,
                "archive_code_sources": archive_code_sources,
                "unversioned_code": unversioned_code,
                "runtime_dependencies": dependencies,
                "artifact_count": len(owned_checksums),
                "artifact_bytes": sum(record["size_bytes"] for record in owned_checksums.values()),
            }
        )

    duplicates = []
    by_hash: dict[str, list[str]] = defaultdict(list)
    for relative, record in checksums.items():
        if Path(relative).suffix in WEIGHT_SUFFIXES:
            by_hash[record["sha256"]].append(relative)
    for sha256, paths in sorted(by_hash.items()):
        if len(paths) > 1:
            duplicates.append({"sha256": sha256, "paths": sorted(paths)})

    registry = {
        "schema_version": 1,
        "audit_type": "manual-stage2-vlm-upload-structural-and-provenance-audit",
        "gpu_used": False,
        "sealed_test_accessed": False,
        "audit_script_sha256": file_sha256(Path(__file__).resolve()),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "upload_root": str(upload_root),
        "model_count": len(model_records),
        "ready_for_gpu_smoke_count": sum(
            record["eligibility"] == "READY_FOR_GPU_SMOKE" for record in model_records
        ),
        "models": model_records,
        "duplicate_weight_groups": duplicates,
        "interpretation": {
            "READY_FOR_GPU_SMOKE": "all registered local components and source locks pass",
            "BLOCKED_RUNTIME_DEPENDENCY": (
                "uploaded domain weights pass, but a base/vision dependency is absent"
            ),
            "BLOCKED_CODE_PROVENANCE": "weights pass, but the execution code is dirty or unpinned",
            "INVALID_OR_INCOMPLETE_UPLOAD": (
                "required files, source hashes, indexes, or containers fail"
            ),
        },
    }
    checksum_payload = {
        "schema_version": 1,
        "algorithm": "sha256",
        "upload_root": str(upload_root),
        "artifact_count": len(checksums),
        "artifacts": checksums,
    }
    atomic_write_json(registry_output, registry, args.overwrite)
    atomic_write_json(checksum_output, checksum_payload, args.overwrite)
    print(
        json.dumps(
            {
                "registry": str(registry_output),
                "checksums": str(checksum_output),
                "model_statuses": {
                    record["model_id"]: record["eligibility"] for record in model_records
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
