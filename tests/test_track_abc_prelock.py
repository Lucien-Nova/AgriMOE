from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/validate_track_abc_prelock.py"
SPEC = importlib.util.spec_from_file_location("validate_track_abc_prelock", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_json(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return MODULE.file_sha256(path)


def test_manifest_identity_rejects_hash_drift(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"records": [{"question_id": "q1", "image_key": "x"}]})
    entry = {"path": str(manifest), "sha256": "wrong", "records": 1}

    with pytest.raises(ValueError, match="SHA mismatch"):
        MODULE._manifest_records(entry, tmp_path)


def test_question_identity_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicate question IDs"):
        MODULE._question_ids([{"question_id": "q"}, {"question_id": "q"}])


def test_prompt_contract_rejects_generation_drift(tmp_path: Path) -> None:
    implementation = tmp_path / "formal_vlm.py"
    implementation.write_text("fixture")
    contract = {
        "state": "FROZEN_TEST_SEALED",
        "sealed_test_allowed": False,
        "implementation": {
            "path": str(implementation),
            "sha256": MODULE.file_sha256(implementation),
        },
        "system_prompt": MODULE.COMMON_SYSTEM_PROMPT,
        "answer_modes": {
            "short": {
                "instruction": "Answer with only the shortest correct phrase.",
                "max_new_tokens": 32,
            }
        },
        "generation": {
            "do_sample": True,
            "num_beams": 1,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "repetition_penalty": 1.0,
            "seed_affects_greedy_decoding": False,
            "stop_policy": (
                "model-native EOS plus registered max_new_tokens; "
                "no answer-conditioned stopping"
            ),
        },
    }

    with pytest.raises(ValueError, match="generation contract drifted"):
        MODULE.verify_prompt_contract(contract, tmp_path)


def test_prelock_never_authorizes_sealed_test(tmp_path: Path) -> None:
    prelock = tmp_path / "prelock.json"
    write_json(
        prelock,
        {
            "state": "PRELOCKED_TRAINING_ALLOWED_TEST_SEALED",
            "authorization": {"sealed_test_forward_allowed": True},
            "contracts": {},
        },
    )

    with pytest.raises(PermissionError, match="must not authorize"):
        MODULE.validate_prelock(tmp_path, prelock)


def test_data_contract_rejects_scheduler_drift(tmp_path: Path) -> None:
    contract = {
        "state": "FROZEN_TEST_SEALED",
        "sealed_test_allowed": False,
        "training": {
            "manifests": [],
            "records_per_epoch": 0,
            "epochs": 4,
            "total_sample_exposures": 0,
            "optimizer_budget": {
                "effective_batch_size": 128,
                "updates_per_epoch": 0,
                "total_updates": 0,
            },
            "common_optimizer": {
                "warmup_ratio": 0.05,
                "warmup_updates": 0,
                "scheduler": "cosine",
                "scheduler_definition": "fixture",
            },
        },
        "calibration": {"manifests": []},
        "sealed_evaluation": {
            "manifests": [],
            "total_records": 0,
            "agromind_records": 0,
        },
    }

    with pytest.raises(ValueError, match="scheduler contract drifted"):
        MODULE.verify_data_contract(contract, tmp_path)
