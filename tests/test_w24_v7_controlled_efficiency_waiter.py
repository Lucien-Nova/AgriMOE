from __future__ import annotations

import pytest

from scripts import wait_for_w24_v7_efficiency_gpu as waiter


def test_successful_runner_is_executed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(waiter, "run_benchmark", lambda gpu: calls.append(gpu) or 0)
    waiter.run_benchmark_once(3)
    assert calls == [3]


def test_failed_runner_is_not_silently_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    monkeypatch.setattr(waiter, "run_benchmark", lambda gpu: calls.append(gpu) or 9)
    with pytest.raises(RuntimeError, match="refusing an automatic measurement retry"):
        waiter.run_benchmark_once(7)
    assert calls == [7]
