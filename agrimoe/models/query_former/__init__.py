"""Agricultural semantic Query-Former modules."""

from .core import FixedQueryFormer, QueryFormerLayer
from .dynamic import QUERY_TYPE_IDS, DynamicQueryConfig, DynamicQueryGenerator
from .migration import (
    DEFAULT_SOURCE_PREFIX,
    TEXT_WIDTH_REINITIALIZED_KEYS,
    migrate_w35_query_model,
)
from .r2s_adapter import (
    R2SQuestionQueryAdapter,
    R2SVisualAnchor,
    R2SVisualConceptResidual,
    visual_anchor_alignment_loss,
)
from .semantic import AgriculturalConceptBank, TaskSemanticEncoder
from .stage2_model import Stage2QueryModel
from .training import Stage2TrainingModel

__all__ = [
    "AgriculturalConceptBank",
    "DynamicQueryConfig",
    "DynamicQueryGenerator",
    "DEFAULT_SOURCE_PREFIX",
    "FixedQueryFormer",
    "QUERY_TYPE_IDS",
    "QueryFormerLayer",
    "R2SQuestionQueryAdapter",
    "R2SVisualAnchor",
    "R2SVisualConceptResidual",
    "TaskSemanticEncoder",
    "Stage2QueryModel",
    "Stage2TrainingModel",
    "TEXT_WIDTH_REINITIALIZED_KEYS",
    "migrate_w35_query_model",
    "visual_anchor_alignment_loss",
]
