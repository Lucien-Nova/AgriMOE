"""Isolated native serialization: one registered image has one image placeholder."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import MethodType

from scripts import run_w35_external_development as base


def single_image_prompt(prompt, *, conversation_template, use_image_start_end):
    from agrimoe.models.formal_vlm.llava import build_llava_v1_prompt

    if "<image>" in prompt.system:
        raise ValueError("Image placeholders are not allowed in the system message")
    count = prompt.user.count("<image>")
    if count == 0:
        return build_llava_v1_prompt(
            prompt, conversation_template=conversation_template,
            use_image_start_end=use_image_start_end,
        )
    if count != 1 or not prompt.user.startswith("<image>\n"):
        raise ValueError("Only one existing leading image placeholder is supported")
    conversation = conversation_template.copy()
    conversation.system = prompt.system
    user = prompt.user
    if use_image_start_end:
        user = "<im_start><image><im_end>" + user[len("<image>"):]
    conversation.append_message(conversation.roles[0], user)
    conversation.append_message(conversation.roles[1], None)
    return conversation.get_prompt()


def native_prompt(self, prompt):
    return single_image_prompt(
        prompt, conversation_template=self.conversation_template,
        use_image_start_end=bool(getattr(self.model.config, "mm_use_im_start_end", False)),
    )


def audit_cohort(config, prefix_path):
    """CPU-only real tokenization of every request; never load model weights or gold."""
    from transformers import AutoTokenizer

    from agrimoe.models.formal_vlm.llava import build_llava_v1_prompt

    requests = [json.loads(s) for s in base.checked(config["requests"]).read_text().splitlines()]
    base.validate_requests(requests)
    prefix = base.resume_rows(prefix_path, requests, base.MODELS[1])
    if len(prefix) != 1203:
        raise ValueError("Unexpected failed-run prefix length")
    reports = {}
    for model_id in base.MODELS[1:]:
        spec = config["models"][model_id]
        source = str(base.resolve(spec["source_root"]))
        if source not in sys.path:
            sys.path.insert(0, source)
        if model_id == base.MODELS[1]:
            from llava.constants import IMAGE_TOKEN_INDEX
            from llava.conversation import conv_templates
            from llava.mm_utils import tokenizer_image_token
        else:
            from geochat.constants import IMAGE_TOKEN_INDEX
            from geochat.conversation import conv_templates
            from geochat.mm_utils import tokenizer_image_token
        tokenizer = AutoTokenizer.from_pretrained(
            base.resolve(spec["path"]), use_fast=False, local_files_only=True,
        )
        mc = json.loads((base.resolve(spec["path"]) / "config.json").read_text())
        bounded = bool(mc.get("mm_use_im_start_end", False))
        changed = 0
        token_digest = hashlib.sha256()
        for index, row in enumerate(requests):
            _, prompt = base.model_input(row)
            kwargs = {"conversation_template": conv_templates["llava_v1"],
                      "use_image_start_end": bounded}
            before = build_llava_v1_prompt(prompt, **kwargs)
            after = single_image_prompt(prompt, **kwargs)
            old_ids = tokenizer_image_token(before, tokenizer, IMAGE_TOKEN_INDEX)
            new_ids = tokenizer_image_token(after, tokenizer, IMAGE_TOKEN_INDEX)
            if new_ids.count(IMAGE_TOKEN_INDEX) != 1:
                raise ValueError("Native serialization does not have exactly one image token")
            if before != after:
                changed += 1
                if old_ids.count(IMAGE_TOKEN_INDEX) != 2:
                    raise ValueError("Repair changed more than duplicate image serialization")
            elif old_ids != new_ids:
                raise ValueError("Unchanged serialization produced different tokens")
            if index < len(prefix) and (before != after or old_ids != new_ids):
                raise ValueError("Cannot inherit predictions with changed native inputs")
            token_digest.update(json.dumps([row["sample_id"], new_ids]).encode())
        if changed != 415:
            raise ValueError("Unexpected affected request cohort")
        reports[model_id] = {
            "sample_count": len(requests), "fixed_duplicate_placeholders": changed,
            "prefix_identical_native_text_and_tokens": len(prefix),
            "serialized_token_sha256": token_digest.hexdigest(),
        }
    return {"status": "SINGLE_IMAGE_FULL_COHORT_CPU_AUDIT_PASS", "models": reports,
            "runtime_sha256": base.digest(Path(__file__)),
            "requests_sha256": base.digest(base.checked(config["requests"])),
            "prefix_sha256": base.digest(prefix_path), "model_forwards": 0,
            "test_forwards": 0, "parameter_updates": 0,
            "policy": "Reuse an existing single leading image marker; no question text removed"}


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args, _ = parser.parse_known_args()
    if base.digest(args.config) != args.sha256:
        raise ValueError("Recovery config hash mismatch")
    config = json.loads(args.config.read_text())
    runtime = base.checked(config["single_image_runtime"])
    if runtime != Path(__file__).resolve():
        raise ValueError("Recovery runtime identity mismatch")
    original = base.load_adapter

    def load_adapter(model_id, specification):
        adapter = original(model_id, specification)
        if model_id in base.MODELS[1:]:
            adapter._native_prompt = MethodType(native_prompt, adapter)
        return adapter

    base.load_adapter = load_adapter
    base.main()


if __name__ == "__main__":
    main()
