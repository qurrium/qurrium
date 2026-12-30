"""Worker budgets, serial dispatch and isolation of the real spawn test."""

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, Mock

import pytest

from qurry.process.classical_shadow.trace_process.nomatmul import nomatmul_trace_sum_py
from qurry.tools import parallelmanager as pm
from qurry.tools.exceptions import WrongWorkerNumReplaced


def test_worker_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apply CPU affinity, explicit requests, environment and work size together."""
    monkeypatch.setattr(pm, "cpu_count", lambda: 8)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(5)), raising=False)
    monkeypatch.delenv("QURRY_MAX_WORKERS", raising=False)
    manager = pm.ParallelManager(8)
    assert manager.workers_num == 5
    monkeypatch.setenv("QURRY_MAX_WORKERS", "4")
    assert manager.workers_num == 4
    assert pm.workers_distribution(default=3) == 3
    assert pm.workers_distribution(6, tasks_num=2) == 2
    assert pm.workers_distribution(1, tasks_num=4) == 1
    assert pm.workers_distribution(8, tasks_num=0) == 0
    monkeypatch.setattr(pm, "cpu_count", lambda: 2)
    assert manager.workers_num == 2


@pytest.mark.parametrize("value", ["", "abc", "1.5", "0", "-1"])
def test_invalid_limit(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    """An invalid limit must not accidentally enable a full CPU pool."""
    monkeypatch.setenv("QURRY_MAX_WORKERS", value)
    with pytest.warns(WrongWorkerNumReplaced, match="QURRY_MAX_WORKERS"):
        assert pm.workers_distribution(4) == 1


def test_serial_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty and single-task inputs never spawn, even with a larger worker budget."""
    monkeypatch.setattr(pm, "_available_cpu_count", lambda: 4)
    monkeypatch.setenv("QURRY_MAX_WORKERS", "4")
    monkeypatch.setattr(pm, "get_context", Mock(side_effect=AssertionError("unexpected pool")))
    manager = pm.ParallelManager(4)
    assert manager.map(abs, iter([])) == []
    assert manager.starmap(pow, []) == []
    assert manager.map(abs, iter([-3])) == [3]
    assert manager.starmap(pow, iter([(2, 3)])) == [8]
    assert nomatmul_trace_sum_py([[0], [0]], [[1], [1]], [0], multiprocessing=True) == 5

    monkeypatch.setenv("QURRY_MAX_WORKERS", "1")
    assert manager.map(abs, (x for x in [-3, 2, -1])) == [3, 2, 1]
    assert manager.starmap(pow, iter([(2, 3), (2, 3, 5)])) == [8, 3]
    with pytest.raises(ZeroDivisionError):
        manager.starmap(divmod, [(3, 1), (1, 0)])


def test_pool_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """Manager limits unsized work, while the raw factory always returns a pool."""
    monkeypatch.setattr(pm, "_available_cpu_count", lambda: 8)
    monkeypatch.setenv("QURRY_MAX_WORKERS", "4")
    context = MagicMock()
    monkeypatch.setattr(pm, "get_context", lambda method: context)
    pool = context.Pool.return_value
    pool.__enter__.return_value = pool
    pm.ParallelManager(8).map(abs, iter([-3, 2]))
    assert context.Pool.call_args.kwargs["processes"] == 2
    assert list(pool.map.call_args.args[1]) == [-3, 2]
    monkeypatch.setenv("QURRY_MAX_WORKERS", "1")
    assert pm.make_multiprocess_pool(8) is pool
    assert context.Pool.call_args.kwargs["processes"] == 1


def test_spawn_workers() -> None:
    """Use a fresh interpreter because PYTHON_CPU_COUNT is read at startup."""
    env = dict(os.environ, PYTHON_CPU_COUNT="2", QURRY_MAX_WORKERS="2")
    # Import the same source tree or installed wheel as the parent pytest process.
    env["PYTHONPATH"] = os.pathsep.join([str(Path(pm.__file__).resolve().parents[2]), *sys.path])
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("_spawn_check.py"))],
        env=env,
        check=True,
        timeout=90,
    )
