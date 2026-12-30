"""Standalone spawn integration check launched by test_parallelmanager.py."""

from multiprocessing import get_context, get_start_method
from multiprocessing.synchronize import Barrier
import os

import pytest

_gate: Barrier


def initialize(gate: Barrier) -> None:
    """Share a rendezvous between the two workers."""
    global _gate
    _gate = gate


def identify(payload: dict[str, int]) -> tuple[int, dict[str, int]]:
    """Prevent either process from taking both tasks before the other starts."""
    assert get_start_method() == "spawn"
    _gate.wait()
    return os.getpid(), payload


if __name__ == "__main__":
    from qurry.tools import ParallelManager

    gate = get_context("spawn").Barrier(2, timeout=30)
    manager = ParallelManager(2, initializer=initialize, initargs=(gate,))
    payloads = [{"value": 1}, {"value": 2}]
    results = manager.map(identify, iter(payloads))
    pids = {pid for pid, _ in results}
    assert len(pids) == 2 and os.getpid() not in pids
    assert [payload for _, payload in results] == payloads

    with pytest.raises(ZeroDivisionError):
        manager.starmap(divmod, [(1, 2), (2, 0)])
