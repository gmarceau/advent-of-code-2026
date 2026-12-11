"""Sum a function over many tasks, in this process or on worker processes with
PyFunctional's pseq, sending the large read-only data to each worker only once.

pseq serializes the mapped function, closure and all, once per partition,
in the parent and one partition after another. A closure holding thousands
of trees made that the bottleneck. Here the data goes to a temporary pickle
file instead, the function carries only the file's path, and each worker
loads the file the first time it needs it.

The API the solvers use is Scala's: tasks.par.map(f).sum(), with the worker
count set once for the whole program by set_default_processes (Scala's
tasksupport). Serial for now: 32l runs it on worker processes and retires
sum_over_tasks and parallel_sum.
"""

from __future__ import annotations

import os
import pickle
import signal
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, partial
from math import ceil

from functional import pseq
from plumbum import local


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
        """sum(f(task) for task in tasks); 0 for no tasks.

        Serial for now, whatever default_processes() is: 32l.
        """
        return sum(self.f(task) for task in self.tasks)


def sum_over_tasks[D, T](
    per_task: Callable[[D, T], int], data: D, tasks: Sequence[T], processes: int
) -> int:
    """sum(per_task(data, task) for task in tasks): in this process if `processes`
    is 1 or less, else with parallel_sum."""
    if processes <= 1:
        return sum(per_task(data, task) for task in tasks)
    return parallel_sum(per_task, data, tasks, processes)


def parallel_sum[D, T](
    per_task: Callable[[D, T], int], data: D, tasks: Sequence[T], processes: int
) -> int:
    """sum(per_task(data, task) for task in tasks), on `processes` workers, or on
    one per CPU that this process may use if that is fewer.

    `per_task` must be a module-level function, so that it is sent by name.
    Tasks go out in partitions of about a quarter of a worker's share, which
    idle workers pick up as they finish, so uneven tasks even out.
    """
    workers = min(processes, os.process_cpu_count() or 1)
    fd, name = tempfile.mkstemp(suffix=".pickle")
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        partition_size = max(1, ceil(len(tasks) / (4 * workers)))
        # pseq's pool lives in an iterator that only .sum() holds, so the pool
        # is terminated as soon as .sum() returns or raises, before the file
        # its workers read is deleted. Keeping a reference to that iterator
        # would break this order.
        total: int = (
            pseq(tasks, processes=workers, partition_size=partition_size)
            .map(partial(_run_task_in_worker, per_task, name))
            .sum()
        )
        return total
    finally:
        local.path(name).delete()


@cache
def _load(path: str) -> object:
    """The data in `path`, read once per worker process."""
    with open(path, "rb") as f:
        return pickle.load(f)


@cache
def _leave_ctrl_c_to_the_parent() -> None:
    """Ignore Ctrl-C in this worker from now on. The parent gets it too and
    terminates the pool, so each worker needn't print its own traceback.

    Done on a worker's first task, so one still starting up does print.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _run_task_in_worker[D, T](per_task: Callable[[D, T], int], path: str, task: T) -> int:
    """per_task(data, task) in a worker process, with the data stored in `path`."""
    _leave_ctrl_c_to_the_parent()
    data: D = _load(path)  # type: ignore[assignment]  # what parallel_sum stored
    return per_task(data, task)
