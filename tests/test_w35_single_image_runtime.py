from dataclasses import replace

import pytest
from test_llava_formal_adapter import FakeConversation, formal_prompt

from agrimoe.models.formal_vlm.llava import build_llava_v1_prompt
from scripts.aggregate_w35_recovered_comparison import completion_identity
from scripts.queue_w35_single_image_recovery import PARENT_SHA
from scripts.w35_external_single_image_runtime import single_image_prompt


@pytest.mark.parametrize("bounded", [False, True])
def test_unmarked_prompt_is_byte_identical(bounded):
    kwargs = {"conversation_template": FakeConversation(), "use_image_start_end": bounded}
    assert single_image_prompt(formal_prompt(), **kwargs) == build_llava_v1_prompt(
        formal_prompt(), **kwargs,
    )


@pytest.mark.parametrize("bounded", [False, True])
def test_existing_image_marker_is_reused_with_question_unchanged(bounded):
    prompt = replace(formal_prompt(), user="<image>\nDescribe this picture.\n\nAnswer concisely.")
    result = single_image_prompt(
        prompt, conversation_template=FakeConversation(), use_image_start_end=bounded,
    )
    assert result.count("<image>") == 1
    assert "Describe this picture.\\n\\nAnswer concisely." in result
    assert ("<im_start><image><im_end>" in result) == bounded
    assert prompt.user.startswith("<image>\n")


@pytest.mark.parametrize("user", ["<image>\n<image>\nQuestion", "Question <image>"])
def test_ambiguous_markers_fail_closed(user):
    with pytest.raises(ValueError, match="leading"):
        single_image_prompt(replace(formal_prompt(), user=user),
                            conversation_template=FakeConversation(), use_image_start_end=False)


def test_system_marker_rejected():
    with pytest.raises(ValueError, match="system"):
        single_image_prompt(replace(formal_prompt(), system="<image>"),
                            conversation_template=FakeConversation(), use_image_start_end=False)


def test_only_identified_qwen_completion_uses_parent_protocol(tmp_path):
    identity = {"model_id": "qwen2_5_vl_3b_instruct", "config_sha256": "new"}
    assert completion_identity(tmp_path, identity, qwen_output=tmp_path, protocol_sha="new") == {
        "model_id": identity["model_id"], "config_sha256": PARENT_SHA,
    }
    with pytest.raises(ValueError, match="substitution"):
        completion_identity(tmp_path / "wrong", identity,
                            qwen_output=tmp_path, protocol_sha="new")
    with pytest.raises(ValueError, match="protocol"):
        completion_identity(tmp_path, identity, qwen_output=tmp_path, protocol_sha="other")


def test_native_completion_identity_never_relabelled(tmp_path):
    for model in ("llava_v1_5_7b", "geochat_7b", "skysensegpt_7b"):
        identity = {"model_id": model, "config_sha256": "new"}
        assert completion_identity(tmp_path / model, identity,
                                   qwen_output=tmp_path, protocol_sha="new") == identity
