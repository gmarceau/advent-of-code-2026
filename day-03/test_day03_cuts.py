"""Tests for the cut planner: every unit in exactly one task, no empty task,
and tasks within a unit of their share."""

from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from day03_cuts import Piece, Segment, pieces_between, plan_cuts


def plan(segments: list[Segment], wanted: int) -> list[list[Piece]]:
    return [pieces_between(segments, *cut) for cut in plan_cuts(segments, wanted)]


def task_cost(segments: list[Segment], task: list[Piece]) -> float:
    return sum(segments[i][1] / segments[i][0] * len(units) for i, units in task)


def assert_covers_every_unit_once(
    segments: list[Segment], tasks: list[list[Piece]]
) -> None:
    covered = Counter((i, u) for task in tasks for i, units in task for u in units)
    expected = {(i, u) for i, (units, _) in enumerate(segments) for u in range(units)}
    assert set(covered) == expected
    assert set(covered.values()) <= {1}


any_segments = st.lists(
    st.tuples(st.integers(1, 30), st.floats(0, 1000, allow_nan=False)), max_size=40
)
unit_cost_segments = st.lists(st.integers(1, 30).map(lambda n: (n, n)), max_size=40)


@given(any_segments, st.integers(1, 30))
def test_any_costs_cover_every_unit_once_in_balanced_tasks(
    segments: list[Segment], wanted: int
) -> None:
    tasks = plan(segments, wanted)
    assert_covers_every_unit_once(segments, tasks)
    assert len(tasks) <= wanted
    assert all(tasks)
    total = sum(cost for _, cost in segments)
    n = min(wanted, sum(units for units, _ in segments))
    biggest = max((cost / units for units, cost in segments), default=0)
    # each cut within half the biggest unit of its target
    assert all(abs(task_cost(segments, t) - total / n) <= biggest + 1e-6 for t in tasks)


@given(unit_cost_segments, st.integers(1, 200))
def test_unit_costs_give_every_task_wanted_within_one_unit(
    segments: list[Segment], wanted: int
) -> None:
    tasks = plan(segments, wanted)
    assert_covers_every_unit_once(segments, tasks)
    units = sum(n for n, _ in segments)
    assert len(tasks) == min(wanted, units)
    assert all(tasks)
    costs = [task_cost(segments, t) for t in tasks]
    assert not costs or max(costs) - min(costs) <= 1


def test_fewer_units_than_tasks_wanted() -> None:
    assert plan([(2, 2.0), (1, 1.0)], 8) == [
        [(0, range(0, 1))],
        [(0, range(1, 2))],
        [(1, range(0, 1))],
    ]


@pytest.mark.parametrize(
    "segments, first_task",
    [([(1, 1.0), (1, 6.0), (1, 3.0)], [0, 1]), ([(1, 3.0), (1, 6.0), (1, 1.0)], [0])],
)
def test_an_indivisible_unit_goes_to_its_nearer_side(
    segments: list[Segment], first_task: list[int]
) -> None:
    # The target 5 falls inside the middle unit, 6 long: the cut goes to
    # whichever of its ends is nearer.
    first, _ = plan(segments, 2)
    assert [i for i, _ in first] == first_task


@pytest.mark.parametrize("segments", [[], [(1, 0.0), (3, 0.0)]])
def test_no_cost_or_no_units(segments: list[Segment]) -> None:
    tasks = plan(segments, 5)
    assert_covers_every_unit_once(segments, tasks)
    assert all(tasks)
