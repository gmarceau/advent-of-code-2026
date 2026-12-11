"""Advent of Code 2026, Day 3: Foggy Forest. See problem.md."""

import multiprocessing
import os
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import accumulate, combinations

from plumbum import LocalPath, cli, local
from triefocals import map_values

from day03_complement import (
    complement_hole_rows,
    complement_squares_found,
    hole_count,
    part2_complement,
)
from day03_dense import dense_row_ops, part2_dense
from day03_grid import Columns, columns_by_row, extent
from day03_numpy import numpy_cells, part2_numpy
from day03_parallel import default_processes, set_default_processes
from day03_rows import Solver, dense_vectors_at, part2_rows
from day03_sparse import part2_sparse, sparse_pairs

HERE = local.path(__file__).dirname

type Trees = set[tuple[int, int]]  # (row, column) of every '#', never negative


def parse(text: str | bytes) -> Trees:
    assert isinstance(text, str)
    return {
        (r, c)
        for r, line in enumerate(text.splitlines())
        for c, cell in enumerate(line)
        if cell == "#"
    }


def row_pairs(
    columns: Columns,
) -> Iterator[tuple[frozenset[int], frozenset[int], int]]:
    """Every (top, bottom, k): the tree columns of two rows that hold trees,
    `bottom` lying k rows below `top`."""
    for (r, top), (r2, bottom) in combinations(sorted(columns.items()), 2):
        yield top, bottom, r2 - r


def squares_between(top: frozenset[int], bottom: frozenset[int], k: int) -> int:
    """Squares of side k with their top edge in `top` and bottom edge in
    `bottom`, k rows below.

    A column with a tree in both rows is a possible left or right side; a
    square needs two of them exactly k columns apart.
    """
    both = top & bottom
    left_sides = both & {c - k for c in both}
    return len(left_sides)


def part1(trees: Trees) -> int:
    return sum(
        squares_between(top, bottom, k)
        for top, bottom, k in row_pairs(columns_by_row(trees))
    )


# Part 2 counts squares at any rotation. Both algorithms, in day03_sparse.py
# and day03_dense.py, rest on the same fact. Walking clockwise around a square
# (right, then down), its four edges are one vector u turned by 0, 1, 2 and 3
# quarter turns, and exactly one of those four points strictly right and level
# or below (dc > 0, dr >= 0). So every square, rotated or not, has exactly one
# such edge (r, c) -> (r + dr, c + dc). (A counter-clockwise walk would pick the
# opposite, parallel side instead.) A quarter turn takes (dr, dc) to (dc, -dr),
# so the square's other two corners are
# (r + dc, c - dr) and (r + dr + dc, c + dc - dr).


# Cost model. All of it is specific to the machine: rerun the benchmarks on the
# one that runs part 2 and paste their fits here.
#
# Serial, all three algorithms, fitted by one run of bench_day03.py (limit
# 20 s, 3.5 min in all) on random maps on the 8-core M1, CPython 3.13, quiet
# (load average about 2.6). Actual over predicted: 0.85 to 1.21. Sparse is
# about 20% dearer per pair at 1% density than at 10%; this is the fit over
# both.
SPARSE_NS_PER_PAIR = 264
DENSE_NS_PER_ROW_OP = 304
DENSE_NS_PER_ROW_OP_PER_COLUMN = 0.175  # wider rows make each int op slower
#
# Complement, on nearly full maps, n = 40 to 1000. With these, complement
# beats dense below about 580 holes at n = 141 (97.1% full) and
# 9,200 at n = 740 (98.3% full).
COMPLEMENT_NS_PER_SQUARE_FOUND = 314
COMPLEMENT_NS_PER_HOLE_ROW = 514
COMPLEMENT_NS_PER_CELL = 618  # listing the holes walks the whole map
#
# Parallel, fitted by bench_day03_scaling.py --target 8 on the M1 (4
# performance and 4 efficiency cores) with load average about 2 before each
# run, once with spawn, its default, and once with fork forced. The cores give
# the same capacity either way: 3 workers at full speed (a fourth performance
# core keeps the machine itself running), then about a quarter core each.
FAST_WORKERS = 3  # workers that each run at full single-core speed
SLOW_WORKER_SPEED = 0.24  # what each worker past those adds, in cores
#
# Starting the pool depends on how its workers start: a forked worker is a
# copy of this process, a spawned one a fresh interpreter that imports the
# solvers. Forkserver is not measured; it is counted as spawn.
STARTUP_SECONDS = {"fork": 0.003, "spawn": 0.124, "forkserver": 0.124}
STARTUP_SECONDS_PER_WORKER = {"fork": 0.0019, "spawn": 0.016, "forkserver": 0.016}
#
# Getting f to the workers (see day03_parallel): free with fork, which they
# inherit; otherwise one dill dump of f's closure in the parent, then one
# load in each worker, all at once.
SHIP_NS_PER_BYTE = 218  # the dump, about 205, and one load, about 13
#
# The size of that closure, fitted on random maps: each solver closes over
# its marked cells (day03_pairs.marked), and dense over its row bitmasks
# and every edge vector.
SPARSE_BYTES_PER_TREE = 18
COMPLEMENT_BYTES_PER_HOLE = 19
DENSE_BYTES_PER_VECTOR = 11.6  # plus a bit per cell for the bitmasks


@dataclass(frozen=True)
class Plan:
    algorithm: str  # "sparse", "dense", "complement", or "rows" for each row its own
    processes: int  # 1 for serial
    seconds: float  # predicted
    transposed: bool = False  # solve the map transposed, (r, c) -> (c, r)
    rows: "RowPlan | None" = None  # for "rows": each row's solver


type Candidate = tuple[str, bool]  # an algorithm, and whether to transpose first


def dense_serial_seconds(height: int, width: int) -> float:
    """The cost model's serial time for part2_dense on a height x width map.

    Rows are tried one at a time, but a row's columns are all handled at once
    as the bits of one int, so the same map is cheaper with fewer, longer rows.
    """
    ns_per_op = DENSE_NS_PER_ROW_OP + DENSE_NS_PER_ROW_OP_PER_COLUMN * width
    return dense_row_ops(height, width) * ns_per_op / 1e9


def complement_serial_seconds(tree_count: int, height: int, width: int) -> float:
    """The cost model's serial time for part2_complement on a height x width
    map with `tree_count` trees.

    The pairs of holes dominate, and the squares they find depend on the
    map's shape (see complement_squares_found), so the same map is cheaper
    with fewer, longer rows. corner_count adds a term in holes x rows.
    """
    holes = hole_count(tree_count, height, width)
    ns = (
        COMPLEMENT_NS_PER_SQUARE_FOUND * complement_squares_found(holes, height, width)
        + COMPLEMENT_NS_PER_HOLE_ROW * complement_hole_rows(holes, height)
        + COMPLEMENT_NS_PER_CELL * height * width
    )
    return ns / 1e9


def serial_seconds(trees: Trees) -> dict[Candidate, float]:
    """The cost model's serial time for each algorithm on these trees, as
    given and, where it matters, transposed.

    part2_sparse's work depends only on the number of trees: it pairs every
    tree with every tree in its own and later rows, about T^2 / 2 pairs looked
    at whichever way the map lies. So only part2_dense and part2_complement
    get both orientations.
    """
    height, width = extent(columns_by_row(trees))
    t = len(trees)
    return {
        ("sparse", False): SPARSE_NS_PER_PAIR * sparse_pairs(t) / 1e9,
        ("dense", False): dense_serial_seconds(height, width),
        ("dense", True): dense_serial_seconds(width, height),
        ("complement", False): complement_serial_seconds(t, height, width),
        ("complement", True): complement_serial_seconds(t, width, height),
    }


def shipped_bytes(trees: Trees) -> dict[Candidate, float]:
    """The cost model's size of the closure each algorithm's .par ships to
    its workers, for the same candidates as serial_seconds."""
    height, width = extent(columns_by_row(trees))
    t = len(trees)
    side = min(height, width)
    dense = DENSE_BYTES_PER_VECTOR * side * (side - 1) / 2 + height * width / 8
    complement = COMPLEMENT_BYTES_PER_HOLE * hole_count(t, height, width)
    return {
        ("sparse", False): SPARSE_BYTES_PER_TREE * t,
        ("dense", False): dense,
        ("dense", True): dense,
        ("complement", False): complement,
        ("complement", True): complement,
    }


def startup_seconds(processes: int) -> float:
    """The cost model's time to start a pool of `processes` workers, the way
    this platform starts them."""
    method = multiprocessing.get_start_method()
    return STARTUP_SECONDS[method] + STARTUP_SECONDS_PER_WORKER[method] * processes


def ship_seconds(shipped: float) -> float:
    """The cost model's time to get a closure of `shipped` bytes to the
    workers: nothing when they are forked, since they inherit it."""
    if multiprocessing.get_start_method() == "fork":
        return 0.0
    return SHIP_NS_PER_BYTE * shipped / 1e9


def capacity(processes: int) -> float:
    """How many cores' worth of work `processes` workers do at once."""
    return min(processes, FAST_WORKERS) + SLOW_WORKER_SPEED * max(
        0, processes - FAST_WORKERS
    )


def parallel_seconds(serial: float, processes: int, shipped: float = 0.0) -> float:
    """The cost model's time for work that takes `serial` seconds in one
    process, done on `processes` workers that need a closure of `shipped`
    bytes: their startup, getting them the closure, then the work."""
    return startup_seconds(processes) + ship_seconds(shipped) + serial / capacity(processes)


def plan_part2(trees: Trees, max_processes: int | None = None) -> Plan:
    """The fastest way the cost model knows to run part 2 on these trees:
    any of the three algorithms, or each row by its own (plan_rows), serially or on 2 to `max_processes` workers (no more
    than the CPUs this process may use; default: day03_parallel's default
    worker count), on the map as given or transposed. On ties, the map as
    given.
    """
    if max_processes is None:
        max_processes = default_processes()
    usable = min(max_processes, os.process_cpu_count() or 1)
    serial = serial_seconds(trees)
    shipped = shipped_bytes(trees)
    by_rows = plan_rows(trees)
    # The row plan comes last, so that on a tie a single solver wins.
    candidates = [
        (algorithm, transposed, seconds, shipped[algorithm, transposed], None)
        for (algorithm, transposed), seconds in serial.items()
    ] + [("rows", by_rows.transposed, by_rows.seconds, by_rows.shipped, by_rows)]
    plans = [
        Plan(
            algorithm,
            p,
            seconds if p == 1 else parallel_seconds(seconds, p, ships),
            transposed,
            rows,
        )
        for algorithm, transposed, seconds, ships, rows in candidates
        for p in range(1, usable + 1)
    ]
    return min(plans, key=lambda plan: plan.seconds)


def fastest_serial_algorithm(trees: Trees) -> str:
    """The algorithm the cost model predicts is fastest on these trees,
    serially, in its better orientation."""
    serial = serial_seconds(trees)
    return min(serial, key=serial.__getitem__)[0]


def dense_is_faster(trees: Trees) -> bool:
    """Whether the cost model predicts that part2_dense beats part2_sparse on
    these trees, serially."""
    serial = serial_seconds(trees)
    dense = min(serial["dense", False], serial["dense", True])
    return dense < serial["sparse", False]


# Row by row (day03_rows.py): the same cost model, split by anchor row. The
# solvers' costs grow differently down the map: sparse and complement with
# the cells at or below the row, dense with its square, so even on a uniform
# map the bottom rows suit dense better than the top ones.


@dataclass(frozen=True)
class RowSummary:
    """Per row 0 to height - 1 of the trees' extent: the trees and holes in
    it and at or below it. O(trees) to build."""

    height: int
    width: int
    trees_in_row: list[int]
    trees_at_or_below: list[int]
    holes_in_row: list[int]
    holes_at_or_below: list[int]


def row_summary(trees: Trees) -> RowSummary:
    columns = columns_by_row(trees)
    height, width = extent(columns)
    counts = map_values(columns, len)
    in_row = [counts.get(r, 0) for r in range(height)]
    holes = [width - t for t in in_row]
    return RowSummary(
        height, width, in_row, suffix_sums(in_row), holes, suffix_sums(holes)
    )


def suffix_sums(xs: list[int]) -> list[int]:
    """sums[r] = xs[r] + xs[r + 1] + ... ."""
    return list(accumulate(reversed(xs)))[::-1]


def row_costs(summary: RowSummary) -> dict[Solver, list[float]]:
    """Each solver's predicted ns for the squares anchored at each row.

    sparse pairs the trees of the row with those at or below it and keeps
    half. dense tries each vector that fits below the row once.

    complement walks every hole at or below the row, plus O(h) per hole of
    the row (see complement_hole_rows), and finds squares from pairs of
    holes, by complement_squares_from_row. Listing the holes is left out, as
    it is paid once, from the first complement row down
    (complement_listing_seconds).
    """
    h, w = summary.height, summary.width
    dense_ns_per_op = DENSE_NS_PER_ROW_OP + DENSE_NS_PER_ROW_OP_PER_COLUMN * w
    return {
        "sparse": [
            SPARSE_NS_PER_PAIR * t * below / 2
            for t, below in zip(summary.trees_in_row, summary.trees_at_or_below)
        ],
        "dense": [dense_ns_per_op * dense_vectors_at(r, h, w) for r in range(h)],
        "complement": [
            COMPLEMENT_NS_PER_SQUARE_FOUND * complement_squares_from_row(summary, r)
            + COMPLEMENT_NS_PER_HOLE_ROW
            * (summary.holes_at_or_below[r] + summary.holes_in_row[r] * (h - r))
            for r in range(h)
        ],
    }


# Squares that pair_squares finds per pair of holes, by where the pair is
# (measured on uniform 80 x 80 and 120 x 30 maps 97% full, and on a 60 x 60
# map with its top half full; per row within a factor of about 2):
COMPLEMENT_SQUARES_PER_PAIR_FROM_ROW = 1.2  # T in the row, partner at or below
COMPLEMENT_SQUARES_PER_PAIR_BELOW = 1.1  # R or B below, partner on its line


def complement_squares_from_row(summary: RowSummary, r: int) -> float:
    """About how many squares pair_squares yields anchored at row r, fitting
    or not.

    The row's e holes pair with the E holes at or below it, as T. The other
    pairs (R with B, R with L, B with L) have neither corner in the row: R
    or B is any hole at or below, and its partner one of the holes on a line
    through it, one per row, within the w rows a square can span, about
    E_w / w of them for the E_w holes in rows r to r + w - 1. So a row with
    no holes still costs as much as the holes below it. On a square map the
    two terms sum to 1.2 + 1.1 * 2/3, about the 1.93 per pair that
    complement_squares_found was fitted to.
    """
    w = summary.width
    e, below = summary.holes_in_row[r], summary.holes_at_or_below[r]
    past_reach = summary.holes_at_or_below[r + w] if r + w < summary.height else 0
    within_reach = below - past_reach
    return (
        COMPLEMENT_SQUARES_PER_PAIR_FROM_ROW * e * below
        + COMPLEMENT_SQUARES_PER_PAIR_BELOW * below * within_reach / w
    )


def complement_listing_seconds(summary: RowSummary, first_row: int) -> float:
    """Listing the holes from `first_row` down, once for all complement rows."""
    return COMPLEMENT_NS_PER_CELL * (summary.height - first_row) * summary.width / 1e9


@dataclass(frozen=True)
class RowPlan:
    solvers: list[Solver]  # per anchor row
    costs: list[float]  # predicted ns per anchor row
    seconds: float  # predicted serial seconds, listing the holes included
    shipped: float  # predicted bytes .par ships to its workers
    transposed: bool = False

    def __repr__(self) -> str:
        """The solvers by how many rows each takes, not row by row."""
        mix = ", ".join(f"{s} {n}" for s, n in sorted(Counter(self.solvers).items()))
        return f"RowPlan({mix}, seconds={self.seconds:.3g}, transposed={self.transposed})"


def plan_rows_as_given(trees: Trees, transposed: bool = False) -> RowPlan:
    """The cheapest solver for each row, as the cost model sees it.

    Complement rows share the cost of listing the holes, so the plan with
    them is weighed whole against the best plan with sparse and dense only.
    """
    summary = row_summary(trees)
    costs = row_costs(summary)

    def cheapest(allowed: tuple[Solver, ...]) -> RowPlan:
        solvers = [
            min(allowed, key=lambda s: costs[s][r]) for r in range(summary.height)
        ]
        per_row = [costs[s][r] for r, s in enumerate(solvers)]
        seconds = sum(per_row) / 1e9
        shipped = 0.0
        if "sparse" in solvers:
            shipped += SPARSE_BYTES_PER_TREE * summary.trees_at_or_below[0]
        if "dense" in solvers:
            side = min(summary.height, summary.width)
            shipped += DENSE_BYTES_PER_VECTOR * side * (side - 1) / 2
            shipped += summary.height * summary.width / 8
        if "complement" in solvers:
            first = solvers.index("complement")
            seconds += complement_listing_seconds(summary, first)
            shipped += COMPLEMENT_BYTES_PER_HOLE * summary.holes_at_or_below[first]
        return RowPlan(solvers, per_row, seconds, shipped, transposed)

    return min(
        cheapest(("sparse", "dense")),
        cheapest(("sparse", "dense", "complement")),
        key=lambda plan: plan.seconds,
    )


def plan_rows(trees: Trees) -> RowPlan:
    """plan_rows_as_given in the cheaper orientation; on ties, as given."""
    return min(
        plan_rows_as_given(trees),
        plan_rows_as_given(transpose(trees), transposed=True),
        key=lambda plan: plan.seconds,
    )


def part2_by_rows(trees: Trees) -> int:
    """Count the squares with each row's solver as plan_rows picks it, on
    day03_parallel's default worker count."""
    plan = plan_rows(trees)
    if plan.transposed:
        trees = transpose(trees)
    return part2_rows(trees, plan.solvers, plan.costs)


SOLVERS = {"sparse": part2_sparse, "dense": part2_dense, "complement": part2_complement}


def transpose(trees: Trees) -> Trees:
    """The trees reflected across the diagonal, (r, c) -> (c, r), which
    leaves the count of squares unchanged."""
    return {(c, r) for r, c in trees}


# NumPy, fitted on 30 x 30 to 450 x 450, wide and tall maps, 30% full, on the
# M1, best of 3: actual over predicted 0.93 to 1.04, 1.27 on 60 x 600.
NUMPY_NS_PER_VECTOR = 3499  # Python's overhead: five NumPy calls per vector
NUMPY_NS_PER_CELL = 0.289  # one top corner tested by one vector


def numpy_seconds(height: int, width: int) -> float:
    """The cost model's time for part2_numpy on a height x width map, laid
    wider than tall as part2_numpy lays it (the counts are the same either
    way; the time is not)."""
    side = min(height, width)
    vectors = side * (side - 1) / 2
    cells = numpy_cells(height, width)
    return (NUMPY_NS_PER_VECTOR * vectors + NUMPY_NS_PER_CELL * cells) / 1e9


def part2(trees: Trees) -> int:
    """Count the squares at any rotation, with NumPy (day03_numpy.py), or
    with sparse when the cost model says the map has so few trees for its
    size that pairing them is cheaper.

    NumPy's time depends on the map's size only and sparse's on its trees
    only, so on a very sparse map sparse wins by any margin: a 10,000 x
    10,000 map with 1,000 trees takes it about 0.1 s. Both run serially.
    """
    height, width = extent(columns_by_row(trees))
    sparse = SPARSE_NS_PER_PAIR * sparse_pairs(len(trees)) / 1e9
    if sparse < numpy_seconds(height, width):
        return part2_sparse(trees)
    return part2_numpy(trees)


def part2_planned(trees: Trees) -> int:
    """Count the squares at any rotation, the way plan_part2 predicts is
    fastest with at most day03_parallel's default worker count, transposing
    the map first when the plan says so.

    The plan's worker count reaches the solver as the default worker count,
    for the duration of the call.
    """
    most = default_processes()
    plan = plan_part2(trees, most)
    if plan.transposed:
        trees = transpose(trees)
    set_default_processes(plan.processes)
    try:
        if plan.rows is not None:
            return part2_rows(trees, plan.rows.solvers, plan.rows.costs)
        return SOLVERS[plan.algorithm](trees)
    finally:
        set_default_processes(most)


class Day03(cli.Application):
    """Solve Day 3 for INPUT_FILE (default: input.txt next to this script)."""

    @cli.positional(cli.ExistingFile)
    def main(self, input_file: LocalPath = HERE / "input.txt") -> None:
        data = parse(input_file.read())
        print("Part 1:", part1(data))
        print("Part 2:", part2(data))


if __name__ == "__main__":
    Day03.run()
