"""Scala's parallel collections for the solvers: tasks.par.map(f).sum().

f may be any callable, a lambda or a closure over large data included, and
the worker count is set once for the whole program with
set_default_processes, like Scala's tasksupport. With 1 or fewer, .sum()
runs in this process with no pool.

Otherwise PyFunctional's pseq runs f on a pool of worker processes. pseq
serializes the function it maps, closure and all, once per partition, in the
parent and one partition after another, which made a closure over thousands
of trees the bottleneck. So pseq maps a tiny trampoline instead, and f
reaches the workers another way, chosen by the start method:

- fork (Linux): f goes into a registry in this module before pseq creates
  its pool. The forked workers inherit it, so f and its data are never
  serialized at all.
- spawn or forkserver (macOS, Windows): f is serialized once, with dill, to a
  temporary file that each worker reads the first time it needs it.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, partial
from itertools import count
from math import ceil

import dill  # type: ignore[import-untyped]
from functional import pseq


_default_processes = 1


def set_default_processes(processes: int) -> None:
    """Make .par run on at most `processes` workers from now on; 1 or less
    runs it in this process. Set once by the CLI from -j, like Scala's
    tasksupport."""
    global _default_processes
    _default_processes = processes


def default_processes() -> int:
    """The worker count that set_default_processes set, 1 until then."""
    return _default_processes


class Tasks[T](list[T]):
    """A list with Scala's .par: tasks.par.map(f).sum()."""

    @property
    def par(self) -> ParTasks[T]:
        """These tasks, to be mapped on default_processes() workers."""
        return ParTasks(self)


@dataclass(frozen=True)
class ParTasks[T]:
    """Tasks to be mapped in parallel: nothing runs until .sum()."""

    tasks: Sequence[T]

    def map(self, f: Callable[[T], int]) -> ParMapped[T]:
        """f over every task, lazily. f may be any callable, a lambda or a
        closure over large data included."""
        return ParMapped(self.tasks, f)


@dataclass(frozen=True)
class ParMapped[T]:
    """f over every task, not yet run."""

    tasks: Sequence[T]
    f: Callable[[T], int]

    def sum(self) -> int:
        """sum(f(task) for task in tasks), 0 for no tasks, on at most
        default_processes() workers, or one per CPU this process may use if
        that is fewer.

        Tasks go out in partitions of about a quarter of a worker's share,
        which idle workers pick up as they finish, so uneven tasks even out.
        """
        workers = min(default_processes(), os.process_cpu_count() or 1)
        if workers <= 1 or len(self.tasks) <= 1:
            return sum(self.f(task) for task in self.tasks)
        partition_size = max(1, ceil(len(self.tasks) / (4 * workers)))
        with _shipped(self.f) as in_worker:
            # pseq's pool lives in an iterator that only .sum() holds, so the
            # pool is terminated as soon as .sum() returns or raises, before
            # _shipped cleans up what its workers read. Keeping a reference
            # to that iterator would break this order.
            total: int = (
                pseq(self.tasks, processes=workers, partition_size=partition_size)
                .map(in_worker)
                .sum()
            )
            return total


_registry: dict[int, Callable[[object], int]] = {}
"""The functions being mapped, by key, for workers forked while they are here."""

_keys = count()


@contextmanager
def _shipped[T](f: Callable[[T], int]) -> Iterator[Callable[[T], int]]:
    """A small picklable function that calls f in a worker process, valid
    until the block exits; see the module docstring for how f gets there."""
    if multiprocessing.get_start_method() == "fork":
        key = next(_keys)
        _registry[key] = f  # type: ignore[assignment]  # called with T only
        try:
            yield partial(_call_registered, key)
        finally:
            del _registry[key]
    else:
        with tempfile.NamedTemporaryFile(suffix=".dill", delete_on_close=False) as file:
            dill.dump(f, file, protocol=dill.HIGHEST_PROTOCOL)
            file.close()
            yield partial(_call_loaded, file.name)


def _call_registered[T](key: int, task: T) -> int:
    """f(task) in a forked worker, for the f registered under `key`."""
    _leave_ctrl_c_to_the_parent()
    return _registry[key](task)


def _call_loaded[T](path: str, task: T) -> int:
    """f(task) in a spawned worker, for the f stored in `path`."""
    _leave_ctrl_c_to_the_parent()
    return _load(path)(task)


@cache
def _load(path: str) -> Callable[[object], int]:
    """The function in `path`, read once per worker process."""
    with open(path, "rb") as f:
        loaded: Callable[[object], int] = dill.load(f)
        return loaded


@cache
def _leave_ctrl_c_to_the_parent() -> None:
    """Ignore Ctrl-C in this worker from now on. The parent gets it too and
    terminates the pool, so each worker needn't print its own traceback.

    Done on a worker's first task, so one still starting up does print.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
