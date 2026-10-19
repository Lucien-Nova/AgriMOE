"""Closed-set agricultural entity decoding from predicted concept logits."""

from __future__ import annotations

from collections.abc import Iterable

import torch


def display_entity(term: str) -> str:
    """Render one canonical vocabulary term without changing its identity."""

    return term.replace("_", " ").strip()


class CropConditionedDiseaseDecoder:
    """Fuse disease logits with a Train-only crop/disease co-occurrence prior."""

    def __init__(
        self,
        crop_terms: tuple[str, ...],
        disease_terms: tuple[str, ...],
        crop_disease_pairs: Iterable[tuple[str, str]],
        *,
        smoothing: float = 0.1,
        prior_strength: float = 1.0,
    ) -> None:
        if not crop_terms or not disease_terms:
            raise ValueError("crop and disease vocabularies must be non-empty")
        if smoothing <= 0 or prior_strength < 0:
            raise ValueError("smoothing must be positive and prior strength non-negative")
        self.crop_terms = crop_terms
        self.disease_terms = disease_terms
        self.prior_strength = float(prior_strength)
        crop_lookup = {term: index for index, term in enumerate(crop_terms)}
        disease_lookup = {term: index for index, term in enumerate(disease_terms)}
        counts = torch.full(
            (len(crop_terms), len(disease_terms)),
            float(smoothing),
            dtype=torch.float32,
        )
        observed_pairs = 0
        for crop, disease in crop_disease_pairs:
            if crop not in crop_lookup or disease not in disease_lookup:
                continue
            counts[crop_lookup[crop], disease_lookup[disease]] += 1.0
            observed_pairs += 1
        if observed_pairs == 0:
            raise ValueError("crop/disease prior requires at least one observed pair")
        self.log_prior = (counts / counts.sum(dim=1, keepdim=True)).log()
        self.observed_pairs = observed_pairs

    def scores(
        self,
        crop_logits: torch.Tensor,
        disease_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Return disease scores marginalized over the predicted crop distribution."""

        if crop_logits.ndim != 2 or crop_logits.shape[1] != len(self.crop_terms):
            raise ValueError("crop logits do not match the crop vocabulary")
        if disease_logits.ndim != 2 or disease_logits.shape[1] != len(
            self.disease_terms
        ):
            raise ValueError("disease logits do not match the disease vocabulary")
        if len(crop_logits) != len(disease_logits):
            raise ValueError("crop and disease batch sizes differ")
        crop_probabilities = crop_logits.float().softmax(dim=-1)
        log_prior = self.log_prior.to(crop_probabilities.device)
        # logsumexp performs a soft crop marginal, avoiding brittle hard masking when the
        # crop classifier is uncertain or predicts a rare class.
        conditional_log_prior = torch.logsumexp(
            crop_probabilities.clamp_min(1e-12).log()[:, :, None]
            + log_prior[None, :, :],
            dim=1,
        )
        return disease_logits.float() + self.prior_strength * conditional_log_prior

    def predict(
        self,
        crop_logits: torch.Tensor,
        disease_logits: torch.Tensor,
    ) -> torch.Tensor:
        return self.scores(crop_logits, disease_logits).argmax(dim=-1)


def closed_set_identification_answer(
    task: str,
    crop_term: str,
    disease_term: str,
    natural_answer: str,
    *,
    preserve_disease_explanation: bool,
) -> str:
    """Apply task-only entity control while leaving all open-ended tasks unchanged."""

    if task == "plant_identification":
        return display_entity(crop_term)
    if task != "disease_identification":
        return natural_answer
    anchor = f"Disease: {display_entity(disease_term)}."
    if not preserve_disease_explanation or not natural_answer.strip():
        return anchor
    return f"{anchor} {natural_answer.strip()}"


__all__ = [
    "CropConditionedDiseaseDecoder",
    "closed_set_identification_answer",
    "display_entity",
]
