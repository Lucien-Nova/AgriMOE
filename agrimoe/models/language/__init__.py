"""Language-model integration modules."""

from .answer_mode_router import (
    ANSWER_MODE_NAMES,
    ANSWER_MODE_TO_ID,
    AnswerModeSpec,
    answer_mode_id,
    answer_mode_spec,
)
from .hashing import HashedTextEncoder
from .online_bridge import OnlineVisionLanguageBridge
from .qwen25_vl_agrimoe import Qwen25VLAgriMoE, Qwen25VLAgriMoEBatch
from .qwen_bridge import QwenVisionLanguageBridge
from .unified_role_gated_entity import (
    FrozenRoleGatedEntitySidecar,
    RoleGatedQuestionBatch,
    UnifiedEntityPrediction,
    resolve_role_gated_questions,
)

__all__ = [
    "FrozenRoleGatedEntitySidecar",
    "HashedTextEncoder",
    "ANSWER_MODE_NAMES",
    "ANSWER_MODE_TO_ID",
    "AnswerModeSpec",
    "answer_mode_id",
    "answer_mode_spec",
    "OnlineVisionLanguageBridge",
    "Qwen25VLAgriMoE",
    "Qwen25VLAgriMoEBatch",
    "QwenVisionLanguageBridge",
    "RoleGatedQuestionBatch",
    "UnifiedEntityPrediction",
    "resolve_role_gated_questions",
]
