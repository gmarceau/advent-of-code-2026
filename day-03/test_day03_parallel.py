"""Tasks(...).par.map(f).sum() and parallel_sum give the same total as sum, and cleans up after itself.

The tasks use functions from `operator`, so that these tests need no geometry.
"""

import operator
import tempfile
from collections.abc import Callable, Iterator
from multiprocessing.pool import Pool
from typing import Any

import pytest
from plumbum import LocalPath, local

from day03_parallel import Tasks, default_processes, parallel_sum, set_default_processes


@pytest.fixture
def temp_dir(monkeypatch: pytest.MonkeyPatch) -> Iterator[LocalPath]:
    """An empty directory for tempfile to write to, to see what is left in it."""
    with local.tempdir() as tmp:
        monkeypatch.setattr(tempfile, "tempdir", str(tmp))
        yield tmp


@pytest.mark.parametrize("tasks", [range(0), range(1), range(7), range(1000)])
def test_parallel_sum_equals_sum(temp_dir: LocalPath, tasks: range) -> None:
    expected = sum(operator.mul(3, task) for task in tasks)
    assert parallel_sum(operator.mul, 3, tasks, processes=2) == expected
    assert temp_dir.list() == []


def test_a_raising_worker_leaves_no_file(temp_dir: LocalPath) -> None:
    with pytest.raises(ZeroDivisionError):
        parallel_sum(operator.floordiv, 1, [1, 1, 0, 1], processes=2)
    assert temp_dir.list() == []


@pytest.mark.parametrize(
    "per_task, data, error",
    [
        (operator.floordiv, 1, ZeroDivisionError),  # raised in a worker
        (operator.mul, "x", TypeError),  # raised in the parent: sum can't add str
    ],
)
def test_pool_is_terminated_before_the_file_is_deleted(
    temp_dir: LocalPath,
    monkeypatch: pytest.MonkeyPatch,
    per_task: Callable[[Any, int], int],
    data: Any,
    error: type[Exception],
) -> None:
    files_at_terminate: list[int] = []
    terminate = Pool.terminate

    def look_then_terminate(pool: Pool) -> None:
        files_at_terminate.append(len(temp_dir.list()))
        terminate(pool)

    monkeypatch.setattr(Pool, "terminate", look_then_terminate)
    with pytest.raises(error):
        parallel_sum(per_task, data, [1, 1, 0, 1], processes=2)
    assert files_at_terminate == [1]
    assert temp_dir.list() == []


@pytest.mark.parametrize("tasks", [range(0), range(1), range(7)])
def test_par_map_sum_equals_sum(tasks: range) -> None:
    assert Tasks(tasks).par.map(lambda t: 3 * t).sum() == sum(3 * t for t in tasks)


def test_par_map_sum_of_no_tasks_is_zero() -> None:
    assert Tasks[int]().par.map(lambda t: 1 // 0).sum() == 0


def test_par_map_takes_a_closure_over_local_data() -> None:
    big = set(range(10_000))
    assert Tasks([0, 5, 20_000]).par.map(lambda t: int(t in big)).sum() == 2


def test_set_default_processes_round_trips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("day03_parallel._default_processes", 1)
    assert default_processes() == 1
    set_default_processes(4)
    assert default_processes() == 4
