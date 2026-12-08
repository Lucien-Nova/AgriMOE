from scripts.run_cddm_text_backbone_probe_v1 import evidence_from


def test_evidence_keeps_symptoms_without_named_diagnoses():
    assert (
        evidence_from(
            "The leaf has Mosaic Virus, which is characterized by light and dark green patches. Early blight causes spots.",
            ["Mosaic Virus", "Early Blight"],
        )
        == "light and dark green patches"
    )
