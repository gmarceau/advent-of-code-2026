"""parallel_sum gives the same total as sum, and cleans up after itself.

The tasks use functions from `operator`, so that these tests need no geometry.
"""

import operator
import tempfile
from collections.abc import Callable, Iterator
from multiprocessing.pool import Pool
from typing import Any

import pytest
from plumbum import LocalPath, local

from day03_parallel import parallel_sum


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
