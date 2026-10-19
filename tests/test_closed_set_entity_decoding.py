import torch

from agrimoe.models.language.entity_decoding import (
    CropConditionedDiseaseDecoder,
    closed_set_identification_answer,
)


def test_crop_conditioned_decoder_uses_train_only_pair_prior() -> None:
    decoder = CropConditionedDiseaseDecoder(
        ("apple", "rice"),
        ("rust", "blast"),
        [("apple", "rust")] * 10 + [("rice", "blast")] * 10,
        smoothing=0.1,
        prior_strength=1.0,
    )
    crop_logits = torch.tensor([[8.0, -8.0], [-8.0, 8.0]])
    disease_logits = torch.zeros(2, 2)
    assert decoder.predict(crop_logits, disease_logits).tolist() == [0, 1]


def test_closed_set_answers_only_modify_identification_tasks() -> None:
    natural = "The leaf has several dark lesions."
    assert (
        closed_set_identification_answer(
            "plant_identification",
            "bell_pepper",
            "bacterial_spot",
            natural,
            preserve_disease_explanation=True,
        )
        == "bell pepper"
    )
    assert closed_set_identification_answer(
        "disease_identification",
        "bell_pepper",
        "bacterial_spot",
        natural,
        preserve_disease_explanation=True,
    ).startswith("Disease: bacterial spot. The leaf")
    assert (
        closed_set_identification_answer(
            "visual_description",
            "bell_pepper",
            "bacterial_spot",
            natural,
            preserve_disease_explanation=False,
        )
        == natural
    )
