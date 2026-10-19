"""CPU-only queue gates for the registered GPU0 external Test continuation."""

import pytest

from scripts.wait_skyeye_after_skysense_gpu0 import ready_to_start


@pytest.mark.parametrize(
    ("complete", "alive", "on_gpu", "free", "expected"),
    [
        (False, False, False, 30000, False),
        (True, True, True, 30000, False),
        (True, True, False, 30000, False),
        (True, False, True, 30000, False),
        (True, False, False, 25999, False),
        (True, False, False, 30000, True),
    ],
)
def test_waiter_gate(complete, alive, on_gpu, free, expected):
    assert (
        ready_to_start(
            complete=complete,
            skysense_pid_alive=alive,
            skysense_on_gpu=on_gpu,
            free_mib=free,
            minimum_free_mib=26000,
        )
        is expected
    )
