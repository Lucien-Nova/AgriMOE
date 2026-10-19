from __future__ import annotations

from dataclasses import dataclass

from agrimoe.evaluation.formal_vlm import FormalPrompt
from agrimoe.models.formal_vlm.llava import (
    build_llava_v1_prompt,
    install_llava_transformers_compatibility,
    llava_user_text,
)


@dataclass
class FakeConversation:
    system: str = "native system"
    roles: tuple[str, str] = ("USER", "ASSISTANT")
    messages: list[list[str | None]] | None = None

    def copy(self) -> FakeConversation:
        return FakeConversation(self.system, self.roles, [])

    def append_message(self, role: str, message: str | None) -> None:
        assert self.messages is not None
        self.messages.append([role, message])

    def get_prompt(self) -> str:
        assert self.messages is not None
        return f"{self.system}|{self.messages!r}"


def formal_prompt() -> FormalPrompt:
    return FormalPrompt(
        system="Answer using visual evidence.",
        user="What crop is visible?",
        answer_mode="short",
        max_new_tokens=32,
    )


def test_llava_user_text_uses_exactly_one_native_image_placeholder() -> None:
    plain = llava_user_text(formal_prompt(), use_image_start_end=False)
    bounded = llava_user_text(formal_prompt(), use_image_start_end=True)

    assert plain == "<image>\nWhat crop is visible?"
    assert bounded == "<im_start><image><im_end>\nWhat crop is visible?"
    assert plain.count("<image>") == 1
    assert bounded.count("<image>") == 1


def test_llava_prompt_preserves_shared_system_and_answer_instruction() -> None:
    prompt = build_llava_v1_prompt(
        formal_prompt(),
        conversation_template=FakeConversation(),
        use_image_start_end=False,
    )

    assert prompt.startswith("Answer using visual evidence.")
    assert "<image>\\nWhat crop is visible?" in prompt
    assert "['ASSISTANT', None]" in prompt


def test_llava_transformers_compatibility_drops_only_cache_position() -> None:
    class FakeModel:
        def forward(self, value: int, *, marker: str) -> tuple[int, str]:
            return value, marker

    model = FakeModel()
    install_llava_transformers_compatibility(model)

    assert model.forward(7, marker="kept", cache_position="ignored") == (7, "kept")
