from datetime import date

import torch

from agrimoe.data import SickleTemporalSample
from scripts.prepare_sickle_temporal_vlm_cache import (
    CROP_TASK_ID,
    TRANSPLANT_TASK_ID,
    TaskSelection,
    isolate_plot_acquisition,
    paired_temporal_sources,
    select_task_rows,
    task_semantics,
)


def test_selection_is_balanced_and_excludes_zero_transplant_days() -> None:
    records = []
    for crop in ("Paddy", "Banana", "Coconut"):
        for index in range(8):
            records.append(
                {
                    "UNIQUE_ID": f"{crop}-{index}",
                    "CROP": crop,
                    "TRANSPLANTING_DAY": "0.0" if index < 2 else str(20 + index),
                }
            )

    selected = select_task_rows(records, crop_count=6, transplant_count=2, seed=7)

    crops = [item.answer for item in selected if item.task == "crop"]
    transplants = [int(item.answer) for item in selected if item.task == "transplant"]
    assert {crop: crops.count(crop) for crop in set(crops)} == {
        "Paddy": 2,
        "Banana": 2,
        "Coconut": 2,
    }
    assert len(transplants) == 2 and min(transplants) > 0
    assert len({item.sample_id for item in selected}) == len(selected)


def test_plot_extraction_removes_neighbor_and_imputes_cloud() -> None:
    image = torch.tensor(
        [[[9.0, 9.0, 9.0], [9.0, 2.0, 4.0], [9.0, 6.0, 8.0]]]
    )
    labels = torch.tensor([[2, 2, 2], [2, 1, 1], [2, 1, 1]])
    valid = torch.ones(3, 3, dtype=torch.bool)
    valid[1, 2] = False

    cropped = isolate_plot_acquisition(image, valid, labels, plot_id=1, output_size=2)

    assert cropped.shape == (1, 2, 2)
    torch.testing.assert_close(cropped[0, 0, 1], torch.tensor(16.0 / 3.0))
    assert 9.0 not in cropped


def test_paired_sources_retain_dates_and_modality_contract() -> None:
    data = torch.arange(2 * 12 * 4 * 4, dtype=torch.float32).reshape(2, 12, 4, 4)
    labels = torch.ones(6, 4, 4)
    sample = SickleTemporalSample(
        sample_id="sample-1",
        split="train",
        sensor_data={"S2": data},
        dates={"S2": (date(2020, 1, 1), date(2020, 2, 1))},
        time_masks={"S2": torch.tensor([True, True])},
        pixel_valid_masks={"S2": torch.ones(2, 4, 4, dtype=torch.bool)},
        wavelengths_nm={"S2": torch.arange(12).float()},
        target={"plot_id": 1.0, "mask_layers": labels},
        metadata={},
    )
    selection = TaskSelection(0, "sample-1", "crop", "Paddy")

    rgb, msi, dates = paired_temporal_sources(sample, selection, output_size=4)

    assert dates == [date(2020, 1, 1), date(2020, 2, 1)]
    assert [item.pair_id for item in rgb] == [item.pair_id for item in msi]
    assert all(item.rgb.shape == (3, 4, 4) for item in rgb)
    assert all(item.msi.shape == (12, 4, 4) for item in msi)
    assert all(item.wavelengths["msi"].shape == (12,) for item in msi)


def test_task_semantics_do_not_contain_answer_concepts() -> None:
    for task, task_id in (("crop", CROP_TASK_ID), ("transplant", TRANSPLANT_TASK_ID)):
        semantics = task_semantics(task)
        assert semantics.task_id == task_id
        for field in ("crop", "organ", "symptom", "disease", "growth", "spatial", "spectral"):
            assert getattr(semantics, field) is None
