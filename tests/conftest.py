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
