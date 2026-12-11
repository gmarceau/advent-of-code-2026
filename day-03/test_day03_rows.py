"""Tests for part 2 row by row: the row summary, the per-row decomposition
under any assignment of solvers, the cost model's choices, and the planner."""

import random
from collections import Counter

from hypothesis import given
from hypothesis import strategies as st

from day03 import (
    Trees,
    part2,
    part2_by_rows,
    plan_part2,
    plan_rows,
    plan_rows_as_given,
    row_summary,
)
from day03_grid import columns_by_row, extent
from day03_rows import Segment, Solver, part2_rows, pieces_between, plan_cuts
from day03_sparse import part2_sparse
from test_day03_properties import maps_of_any_density

SOLVER_NAMES: list[Solver] = ["sparse", "dense", "complement"]


def uniform(n: int, density: float, seed: int = 0) -> Trees:
    rng = random.Random(seed)
    return {(r, c) for r in range(n) for c in range(n) if rng.random() < density}


@given(maps_of_any_density())
def test_row_summary_counts_trees_and_holes(trees: Trees) -> None:
    summary = row_summary(trees)
    height, width = extent(columns_by_row(trees))
    assert (summary.height, summary.width) == (height, width)
    for r in range(height):
        in_row = sum(1 for t in trees if t[0] == r)
        below = sum(1 for t in trees if t[0] >= r)
        assert summary.trees_in_row[r] == in_row
        assert summary.trees_at_or_below[r] == below
        assert summary.holes_in_row[r] == width - in_row
        assert summary.holes_at_or_below[r] == (height - r) * width - below


@given(maps_of_any_density(), st.data())
def test_any_solver_per_row_adds_up_to_the_whole_count(
    trees: Trees, data: st.DataObject
) -> None:
    height, _ = extent(columns_by_row(trees))
    solvers = data.draw(st.lists(st.sampled_from(SOLVER_NAMES), min_size=height, max_size=height))
    costs = data.draw(st.lists(st.floats(0, 100), min_size=height, max_size=height))
    assert part2_rows(trees, solvers, costs) == part2_sparse(trees)


@given(maps_of_any_density())
def test_part2_by_rows_matches_sparse(trees: Trees) -> None:
    assert part2_by_rows(trees) == part2_sparse(trees)


def test_uniform_sparse_map_gives_sparse_on_top_and_dense_below() -> None:
    plan = plan_rows_as_given(uniform(141, 0.06))
    counts = Counter(plan.solvers)
    assert set(counts) == {"sparse", "dense"}
    assert 40 <= counts["sparse"] <= 100
    # sparse mostly above, dense mostly below
    top, bottom = plan.solvers[:40], plan.solvers[-40:]
    assert top.count("sparse") > 30 and bottom.count("dense") == 40


def test_half_full_map_is_all_dense() -> None:
    assert set(plan_rows(uniform(141, 0.5)).solvers) == {"dense"}


def test_nearly_full_map_is_mostly_complement() -> None:
    counts = Counter(plan_rows(uniform(141, 0.99)).solvers)
    assert counts["complement"] > 0.75 * 141


segment_lists = st.lists(
    st.tuples(
        st.sampled_from(SOLVER_NAMES),
        st.integers(1, 30),
        st.floats(0, 1000, allow_nan=False),
    ),
    max_size=40,
).map(
    lambda rows: [
        Segment(r, solver, units if solver == "dense" else 1, cost)
        for r, (solver, units, cost) in enumerate(rows)
    ]
)


@given(segment_lists, st.integers(1, 30))
def test_planner_covers_every_unit_once_in_balanced_tasks(
    segments: list[Segment], wanted: int
) -> None:
    cuts = plan_cuts(segments, wanted)
    tasks = [pieces_between(segments, *cut) for cut in cuts]
    assert len(tasks) <= wanted
    assert all(tasks)
    covered = Counter((p.row, u) for task in tasks for p in task for u in p.units)
    expected = {(s.row, u) for s in segments for u in range(s.units)}
    assert set(covered) == expected and set(covered.values()) <= {1}

    def unit_cost(row: int) -> float:
        s = segments[row]
        return s.cost / s.units

    total = sum(s.cost for s in segments)
    biggest = max((unit_cost(s.row) for s in segments), default=0)
    costs = [sum(unit_cost(p.row) * len(p.units) for p in task) for task in tasks]
    if len(tasks) == wanted:
        # every cut within half a unit of its target
        assert all(abs(c - total / wanted) <= biggest + 1e-6 for c in costs)


def test_part2_solves_a_clustered_map_row_by_row() -> None:
    # A crowded patch in an empty map: sparse suits the empty rows, dense the
    # patch's, and no single solver suits both.
    rng = random.Random(0)
    trees = {(r, c) for r in range(60, 120) for c in range(60, 120) if rng.random() < 0.5}
    trees |= {(0, 0), (179, 179)}
    plan = plan_part2(trees, max_processes=1)
    assert plan.algorithm == "rows"
    assert plan.rows is not None and {"sparse", "dense"} <= set(plan.rows.solvers)
    assert part2(trees) == part2_sparse(trees)
