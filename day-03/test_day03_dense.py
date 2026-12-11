"""Tests for the dense planner: plan_tasks covers every row operation once,
in tasks whose costs differ by at most one row operation."""

from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from day03_dense import Task, Vector, dense_row_ops, edge_vectors, plan_tasks


def row_ops(tasks: list[Task]) -> Counter[tuple[Vector, int]]:
    """Each (vector, top row) the tasks try, with how many times."""
    return Counter((vector, r) for task in tasks for vector, rows in task for r in rows)


def cost(task: Task) -> int:
    return sum(len(rows) for _, rows in task)


def assert_covers_every_row_op_once(height: int, width: int, tasks: list[Task]) -> None:
    expected = {
        ((dr, dc), r)
        for dr, dc in edge_vectors(height, width)
        for r in range(height - dr - dc)
    }
    ops = row_ops(tasks)
    assert set(ops) == expected
    assert all(count == 1 for count in ops.values())
    assert sum(map(cost, tasks)) == dense_row_ops(height, width)


def assert_balanced(height: int, width: int, wanted: int, tasks: list[Task]) -> None:
    if dense_row_ops(height, width) >= wanted:
        assert len(tasks) == wanted
        costs = [cost(task) for task in tasks]
        assert max(costs) - min(costs) <= 1


@pytest.mark.parametrize(
    "height, width, wanted",
    [(20, 20, 120), (100, 1000, 120), (141, 141, 24), (7, 3, 5), (3, 7, 1)],
)
def test_covers_every_row_op_exactly_once(height: int, width: int, wanted: int) -> None:
    assert_covers_every_row_op_once(height, width, plan_tasks(height, width, wanted))


@pytest.mark.parametrize(
    "height, width, wanted, low, high",
    [(20, 20, 120, 11, 12), (100, 1000, 120, 1388, 1389), (141, 141, 24, 19465, 19466)],
)
def test_balanced(height: int, width: int, wanted: int, low: int, high: int) -> None:
    tasks = plan_tasks(height, width, wanted)
    assert_balanced(height, width, wanted, tasks)
    assert {cost(task) for task in tasks} == {low, high}


def test_fewer_row_ops_than_tasks_wanted() -> None:
    tasks = plan_tasks(5, 20_000_000, 120)
    assert len(tasks) == 20
    assert all(cost(task) == 1 for task in tasks)


def test_two_rows_make_one_task() -> None:
    assert len(plan_tasks(2, 9, 8)) == 1


@pytest.mark.parametrize("height, width", [(0, 0), (1, 1), (1, 50)])
def test_no_row_ops_no_tasks(height: int, width: int) -> None:
    assert plan_tasks(height, width, 120) == []


@given(st.integers(0, 40), st.integers(0, 40), st.integers(1, 200))
def test_plan_properties(height: int, width: int, wanted: int) -> None:
    tasks = plan_tasks(height, width, wanted)
    assert_covers_every_row_op_once(height, width, tasks)
    assert_balanced(height, width, wanted, tasks)
    assert all(task for task in tasks)
