"""Advent of Code 2026, Day 3: Foggy Forest. See problem.md."""

import multiprocessing
import os
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations

from plumbum import LocalPath, cli, local

from day03_complement import (
    complement_hole_rows,
    complement_squares_found,
    hole_count,
    part2_complement,
)
from day03_dense import dense_row_ops, part2_dense
from day03_grid import Columns, columns_by_row, extent
from day03_parallel import default_processes, set_default_processes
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
# Serial, fitted by bench_day03.py on random maps up to 38 s (8-core M1,
# CPython 3.13); the dense constants then got 15% added for the more readable
# version of part2_dense.
SPARSE_NS_PER_PAIR = 478
DENSE_NS_PER_ROW_OP = 344
DENSE_NS_PER_ROW_OP_PER_COLUMN = 0.54  # wider rows make each int op slower
#
# Complement, fitted by bench_day03.py --only complement on nearly full
# random maps, n = 40 to 850, runs up to 20 s, on the same M1 while busy
# (load average about 17), so expect 0.7x to 1.4x on single runs. With these,
# complement beats dense below about 450 holes at n = 141 (97.8% full) and
# 7,900 at n = 740 (98.6% full).
COMPLEMENT_NS_PER_SQUARE_FOUND = 804
COMPLEMENT_NS_PER_HOLE_ROW = 227
COMPLEMENT_NS_PER_CELL = 1371  # listing the holes walks the whole map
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
    algorithm: str  # "sparse", "dense" or "complement"
    processes: int  # 1 for serial
    seconds: float  # predicted
    transposed: bool = False  # solve the map transposed, (r, c) -> (c, r)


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
    any of the three algorithms, serially or on 2 to `max_processes` workers (no more
    than the CPUs this process may use; default: day03_parallel's default
    worker count), on the map as given or transposed. On ties, the map as
    given.
    """
    if max_processes is None:
        max_processes = default_processes()
    usable = min(max_processes, os.process_cpu_count() or 1)
    serial = serial_seconds(trees)
    shipped = shipped_bytes(trees)
    plans = [
        Plan(algorithm, 1, seconds, transposed)
        for (algorithm, transposed), seconds in serial.items()
    ] + [
        Plan(
            algorithm,
            p,
            parallel_seconds(seconds, p, shipped[algorithm, transposed]),
            transposed,
        )
        for (algorithm, transposed), seconds in serial.items()
        for p in range(2, usable + 1)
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


SOLVERS = {"sparse": part2_sparse, "dense": part2_dense, "complement": part2_complement}


def transpose(trees: Trees) -> Trees:
    """The trees reflected across the diagonal, (r, c) -> (c, r), which
    leaves the count of squares unchanged."""
    return {(c, r) for r, c in trees}


def part2(trees: Trees) -> int:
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
        return SOLVERS[plan.algorithm](trees)
    finally:
        set_default_processes(most)


class Day03(cli.Application):
    """Solve Day 3 for INPUT_FILE (default: input.txt next to this script)."""

    processes = cli.SwitchAttr(
        ["-j", "--processes"],
        int,
        default=os.process_cpu_count() or 1,
        help="Most worker processes part 2 may use; the cost model decides",
    )
    verbose = cli.Flag(["-v", "--verbose"], help="Print the plan part 2 follows")

    @cli.positional(cli.ExistingFile)
    def main(self, input_file: LocalPath = HERE / "input.txt") -> None:
        set_default_processes(self.processes)
        data = parse(input_file.read())
        print("Part 1:", part1(data))
        if self.verbose:
            print("Part 2 plan:", plan_part2(data))
        print("Part 2:", part2(data))


if __name__ == "__main__":
    Day03.run()
