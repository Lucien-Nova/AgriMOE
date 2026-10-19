import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "confirm_w35_candidate_head_gpu5.py"
)
_SPEC = importlib.util.spec_from_file_location("confirm_w35_candidate_head_gpu5", _MODULE_PATH)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

SCORING_CONSUMPTION = _MODULE.SCORING_CONSUMPTION
build_wrong_pack = _MODULE.build_wrong_pack
donor_indices = _MODULE.donor_indices
exclusive = _MODULE.exclusive
validate_cohort_manifest = _MODULE.validate_cohort_manifest
validate_public_records = _MODULE.validate_public_records


def public_row(index: int, category: str = "Plant Species Identification") -> dict:
    return {
        "dataset": "PlantExpertVQA",
        "split": "train",
        "sample_id": f"sample-{index}",
        "image_path": f"/tmp/image-{index}.jpg",
        "image_sha256": f"hash-{index}",
        "question": "What plant is shown?",
        "source_category": category,
        "task_id": 1 if "Species" in category else 2,
        "answer_mode": "short",
        "pair_id": f"pair-{index}",
    }


def test_no_reference_public() -> None:
    row = public_row(0)
    row["answer"] = "tomato"
    with pytest.raises(PermissionError, match="reference/label"):
        validate_public_records([row])


def test_cohort_failed_fails_closed_before_public_use(tmp_path: Path) -> None:
    public = tmp_path / "public.json"
    references = tmp_path / "references.json"
    public.write_text(json.dumps({"records": [public_row(0), public_row(1)]}))
    references.write_text(json.dumps({"records": []}))

    def spec(path: Path) -> dict:
        return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    manifest = tmp_path / "cohort.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "W35_HEAD_CONFIRMATION_COHORT_FROZEN",
                "passed": False,
                "files": {"public": spec(public), "references": spec(references)},
            }
        )
    )
    with pytest.raises(PermissionError, match="did not explicitly pass"):
        validate_cohort_manifest({"cohort_manifest": spec(manifest)})


def test_exclusive_markers_are_one_use(tmp_path: Path) -> None:
    marker = tmp_path / SCORING_CONSUMPTION
    exclusive(marker, {"status": "started"})
    with pytest.raises(FileExistsError):
        exclusive(marker, {"status": "started"})


def test_wrong_pack_preserves_recipient_question_and_rotates_visuals() -> None:
    records = [public_row(0), public_row(1)]
    pack = {
        "records": records,
        "visual": [torch.full((2, 256), 0.0), torch.full((3, 256), 1.0)],
        "question": torch.arange(4096, dtype=torch.float32).reshape(2, 2048),
        "candidate_embeddings": {"Plant Species Identification": torch.zeros(2, 2048)},
    }
    wrong = build_wrong_pack(pack, [1, 0])
    assert torch.equal(wrong["question"], pack["question"])
    assert wrong["visual"][0].shape == (3, 256)
    assert wrong["visual"][1].shape == (2, 256)


def test_donor_rotation_is_deterministic_and_category_blind() -> None:
    rows = [
        public_row(0),
        public_row(1),
        public_row(2, "General Health Assessment"),
        public_row(3, "General Health Assessment"),
    ]
    assert donor_indices(rows) == [1, 0, 3, 2]
