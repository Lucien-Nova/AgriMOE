"""Process-global state isolation shared by the test suite."""

from __future__ import annotations

import pytest
from PIL import ImageFile


@pytest.fixture(autouse=True)
def isolate_registered_strict_decode_test(request: pytest.FixtureRequest):
    """Run the registered strict-decode assertion independently of import order."""
    if request.node.nodeid != (
        "tests/test_w24_full_semantic_formal.py::"
        "test_tolerant_retry_requires_exact_strict_failure_set"
    ):
        yield
        return
    previous = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        yield
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = previous


def pytest_addoption(parser):
    parser.addoption(
        "--ci-layer", choices=("all", "portable", "historical"), default="all",
        help="Run all tests (default), portable tests, or approved historical asset audits.",
    )


def pytest_collection_modifyitems(config, items):
    layer = config.getoption("--ci-layer")
    if layer == "all":
        return
    from scripts.ci_test_layers import load_manifest, partition

    try:
        portable, historical = partition([item.nodeid for item in items], load_manifest())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise pytest.UsageError(str(exc)) from None
    selected = set(portable if layer == "portable" else historical)
    retained = [item for item in items if item.nodeid in selected]
    excluded = [item for item in items if item.nodeid not in selected]
    config.hook.pytest_deselected(items=excluded)
    items[:] = retained


@pytest.fixture
def synthetic_formal_lock():
    """Build hash-checked metadata only; never open a historical selection artifact."""
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    # The production lock forbids 'test' in any output path component, including
    # pytest's usual temporary directory name. Use an independently cleaned root.
    with TemporaryDirectory(prefix="agrimoe-ci-lock-") as directory:
        root = Path(directory)

        def build(module, original_lock):
            payload = json.loads(original_lock.read_text())
            entries = [payload["data_contract"]]
            entries += [recipe["base_config"] for recipe in payload["recipes"].values()]
            for entry in entries:
                destination = root / entry["path"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((module.ROOT / entry["path"]).read_bytes())
            runner = payload["implementation"]["formal_training_runner"]
            runner["path"] = str(Path(module.__file__).resolve())
            runner["sha256"] = module.file_sha256(Path(runner["path"]))
            for model_id, recipe in payload["recipes"].items():
                winner = {"checkpoint_adapter_sha256": "0" * 64,
                          "calibration_report_sha256": "1" * 64}
                recipe["selected_winner_identity"] = winner
                selection = root / f"synthetic-selection-{model_id}.json"
                selection.write_text(json.dumps({
                    "seed": payload["tuning_seed"], "sealed_test_forward_count": 0,
                    "formal_three_seed_authorized": False,
                    "winner": {"epoch": recipe["selected_epoch"], **winner},
                }))
                recipe["calibration_selection"] = {
                    "path": str(selection), "sha256": module.file_sha256(selection),
                }
            path = root / "synthetic-lock.json"
            path.write_text(json.dumps(payload))
            return path, module.file_sha256(path), root

        yield build
