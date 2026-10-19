"""Opt-in shared Train/inference input contract; not installed in frozen models.

This is for language-objective training with auxiliary concept loss disabled.
Call this on original samples, not on a prior base.blind()/formatted output.
The future harness must replace shared preprocessing rather than stack it twice.
Concept labels, if needed for auxiliary supervision, must be supplied separately
from the model's conditioning input. Answers remain valid teacher-forcing targets.
"""
from agrimoe.data import VisionLanguageBatch,VisionLanguageCollator,VisionLanguageSample
from scripts.agrimoe_development_repair import sanitize_sample
import torch


def assert_label_blind(batch:VisionLanguageBatch)->None:
    if bool(batch.stage2.concept_mask.any()):
        raise ValueError('Ground-truth concepts must not condition model forward or routing')
    if not bool(torch.isfinite(batch.stage2.concept_targets).all()):
        raise ValueError('Nonfinite concept conditioning input')
    if bool((batch.stage2.concept_targets!=0).any()):
        raise ValueError('Concept values must be zero even when their observation mask is false')


class LabelBlindCollator:
    """Use the same explicit preprocessing for training and inference."""
    def __init__(self,collator:VisionLanguageCollator)->None:
        self.collator=collator

    def __call__(self,samples:list[VisionLanguageSample])->VisionLanguageBatch:
        clean=[sanitize_sample(s,format_question=True) for s in samples]
        batch=self.collator(clean)
        assert_label_blind(batch)
        if batch.answers!=tuple(s.answer for s in samples):
            raise ValueError('Language supervision was changed')
        if batch.stage2.sample_ids!=tuple(s.stage2.sample_id for s in samples):
            raise ValueError('Sample identity was changed')
        return batch
