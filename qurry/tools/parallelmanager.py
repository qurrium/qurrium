"""The Parallel Tools and Chunk Distribution (:mod:`qurry.tools.parallelmanager`)

This module provides the ParallelManager class for multiprocessing
and functions for chunk size calculation and distribution.
"""

from typing import TypeVar, Any, Literal
from collections.abc import Callable, Iterable, Sized
from itertools import starmap
import os
import warnings
from multiprocessing import cpu_count, get_context

from .exceptions import WrongWorkerNumReplaced, ParallelManagerRuntimeError


CPU_COUNT_UNSAFE = cpu_count()
"""The number of CPUs available for multiprocessing.
But this number may be None in some cases.
"""

CPU_COUNT = CPU_COUNT_UNSAFE if CPU_COUNT_UNSAFE else 1
"""The number of CPUs available for multiprocessing.
This number is guaranteed to be at least 1.
"""

DEFAULT_POOL_SIZE = CPU_COUNT
"""The default number of workers for multiprocessing.
This number is guaranteed to be at least 1.
"""

DEFAULT_START_METHOD = "spawn"
"""The default start method for multiprocessing. """


def _available_cpu_count() -> int:
    """Account for process affinity even on Python versions before 3.13."""
    available = cpu_count() or 1
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            available = min(available, len(affinity(0)))
        except OSError:
            pass  # Some platforms expose the API but restrict its use.
    return max(1, available)


def workers_distribution(
    workers_num: int | None = None,
    default: int = DEFAULT_POOL_SIZE,
    *,
    tasks_num: int | None = None,
) -> int:
    """Resolve a worker budget at dispatch time, returning zero for empty work.

    The request (or default) is capped by CPU availability, QURRY_MAX_WORKERS
    and the number of tasks when known. An invalid environment limit warns
    and falls back to serial execution.
    """
    if tasks_num is not None and tasks_num <= 0:
        return 0

    if default < 1:
        warnings.warn(
            f"Invalid default worker count {default}. Using {DEFAULT_POOL_SIZE}.",
            WrongWorkerNumReplaced,
            stacklevel=2,
        )
        default = DEFAULT_POOL_SIZE

    requested = default if workers_num is None else workers_num
    if requested < 1:
        warnings.warn(
            f"Invalid worker count {requested}. Using one worker.",
            WrongWorkerNumReplaced,
            stacklevel=2,
        )
        requested = 1

    workers = min(requested, _available_cpu_count())
    limit = os.environ.get("QURRY_MAX_WORKERS")
    if limit is not None:
        try:
            cap = int(limit)
            if cap < 1:
                raise ValueError
        except ValueError:
            warnings.warn(
                f"QURRY_MAX_WORKERS must be a positive integer, got {limit!r}. Using one worker.",
                WrongWorkerNumReplaced,
                stacklevel=2,
            )
            return 1
        workers = min(workers, cap)
    return workers if tasks_num is None else min(workers, tasks_num)


def make_multiprocess_pool(
    workers_num: int | None = DEFAULT_POOL_SIZE,
    start_method: Literal["spawn", "fork", "forkserver"] = DEFAULT_START_METHOD,
    initializer: Callable[..., object] | None = None,
    initargs: Iterable[Any] = (),
    maxtasksperchild: int | None = None,
):
    """Create a multiprocessing Pool.

    Args:
        workers_num (int | None, optional):
            Desired workers number. Defaults to DEFAULT_POOL_SIZE.
        start_method (Literal["spawn", "fork", "forkserver"], optional):
            Start method for multiprocessing. Defaults to DEFAULT_START_METHOD.
        initializer (Callable[..., object] | None, optional):
            Initializer for the Pool. Defaults to None.
        initargs (Iterable[Any], optional):
            Arguments for the initializer. Defaults to ().
        maxtasksperchild (int | None, optional):
            The maximum number of tasks per child process. Defaults to None.

    Returns:
        The created Pool with the given parameters by specified start method.
    """

    return get_context(start_method).Pool(
        processes=workers_distribution(workers_num),
        initializer=initializer,
        initargs=initargs,
        maxtasksperchild=maxtasksperchild,
    )


Tmap = TypeVar("Tmap")
Ttgt = TypeVar("Ttgt")


class ParallelManager:
    """A wrapper class for multiprocessing Pool."""

    def __init__(
        self,
        workers_num: int | None = DEFAULT_POOL_SIZE,
        start_method: Literal["spawn", "fork", "forkserver"] = DEFAULT_START_METHOD,
        initializer: Callable[..., object] | None = None,
        initargs: Iterable[Any] = (),
        maxtasksperchild: int | None = None,
    ):
        """Initialize the ParallelManager.

        Args:
            workers_num (int | None, optional):
                Desired workers number. Defaults to DEFAULT_POOL_SIZE.
                If workers_num is 1, then disable multiprocessing.
                If None, use DEFAULT_POOL_SIZE.

            start_method (Literal["spawn", "fork", "forkserver"], optional):
                Start method for multiprocessing. Defaults to DEFAULT_START_METHOD.
            initializer (Callable[..., object] | None, optional):
                Initializer for the Pool. Defaults to None.
            initargs (Iterable[Any], optional):
                Arguments for the initializer. Defaults to ().
            maxtasksperchild (int | None, optional):
                The maximum number of tasks per child process. Defaults to None.
        """

        self._workers_num = workers_num
        self.start_method: Literal["spawn", "fork", "forkserver"] = start_method
        self.pool_kwargs = {
            "initializer": initializer,
            "initargs": initargs,
            "maxtasksperchild": maxtasksperchild,
        }

    @property
    def workers_num(self) -> int:
        """Resolve the current budget even if limits changed after construction."""
        return workers_distribution(self._workers_num)

    @workers_num.setter
    def workers_num(self, value: int | None) -> None:
        self._workers_num = value

    def starmap(self, func: Callable[..., Tmap], args_list: Iterable) -> list[Tmap]:
        """Apply func to each unpacked argument tuple in input order."""
        return self._map(func, args_list, unpack=True)

    def map(self, func: Callable[[Ttgt], Tmap], arg_list: Iterable[Ttgt]) -> list[Tmap]:
        """Apply func to each argument in input order."""
        return self._map(func, arg_list, unpack=False)

    def _map(self, func: Callable[..., Tmap], items: Iterable[Any], *, unpack: bool) -> list[Tmap]:
        workers = self.workers_num
        if workers > 1:
            # Pool.map also materializes unsized iterables. Do it once before spawning.
            if not isinstance(items, Sized):
                items = list(items)
            workers = min(workers, len(items))
        if workers <= 1:
            return list(starmap(func, items) if unpack else map(func, items))

        try:
            pool = make_multiprocess_pool(
                workers_num=workers,
                start_method=self.start_method,
                initializer=self.pool_kwargs["initializer"],
                initargs=self.pool_kwargs["initargs"],
                maxtasksperchild=self.pool_kwargs["maxtasksperchild"],
            )
        except RuntimeError as e:
            raise ParallelManagerRuntimeError(
                f"Failed to start a multiprocessing pool with method {self.start_method}."
            ) from e

        with pool:
            return pool.starmap(func, items) if unpack else pool.map(func, items)


def very_easy_chunk_size(
    tasks_num: int,
    num_process: int = DEFAULT_POOL_SIZE,
    max_chunk_size: int = CPU_COUNT * 4,
) -> int:
    """Calculate the chunk size for multiprocess.

    Args:
        tasks_num (int): The number of tasks.
        num_process (int, optional):
            The number of processes. Defaults to DEFAULT_POOL_SIZE.
        max_chunk_size (int, optional):
            The maximum chunk size. Defaults to CPU_COUNT * 4.

    Returns:
        int: The chunk size.
    """
    if max_chunk_size < 1:
        raise ValueError("max_chunk_size must be greater than 0")
    if max_chunk_size == 1:
        return 1

    chunks_num = tasks_num // num_process + 1
    while chunks_num > max_chunk_size:
        num_process *= 2
        chunks_num = tasks_num // num_process + 1
    return chunks_num


def very_easy_chunk_distribution(
    respect_memory_array: list[tuple[str, int]],
    num_process: int = DEFAULT_POOL_SIZE,
    max_chunk_size: int = CPU_COUNT * 4,
) -> tuple[int, list[tuple[str, int]], list[list[str]]]:
    """Distribute the chunk for multiprocess.
    The chunk distribution is based on the number of CPU cores.

    Args:
        respect_memory_array (list[tuple[str, int]]):
            The array of respect memory.
            Each element is a tuple of (id, memory).
            The id is the ID of the experiment, and the memory is the memory usage.
            The array is sorted by the memory usage.
        num_process (int, optional):
            The number of processes. Defaults to DEFAULT_POOL_SIZE.
        max_chunk_size (int, optional):
            The maximum chunk size. Defaults to CPU_COUNT * 4.

    Returns:
        tuple[int, list[tuple[str, int]], list[list[str]]]:
            The chunk distribution is a list of tuples of (id, memory).
    """
    if max_chunk_size < 1:
        raise ValueError("max_chunk_size must be greater than 0")

    chunks_num = len(respect_memory_array) // num_process + 1
    while chunks_num > max_chunk_size:
        num_process *= 2
        chunks_num = len(respect_memory_array) // num_process + 1
    chunks_sorted_list = []
    distributions = [[] for _ in range(num_process)]

    for i in range(num_process):
        for j in range(chunks_num):
            # Distribute the chunks in a round-robin fashion
            idx = j * num_process + i if j % 2 == 0 else (j + 1) * num_process - i - 1
            if idx < len(respect_memory_array):
                chunks_sorted_list.append(respect_memory_array[idx])
                distributions[i].append(idx)

    return chunks_num, chunks_sorted_list, distributions
