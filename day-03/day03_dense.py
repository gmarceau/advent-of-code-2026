"""Day 3 part 2, dense: try every edge vector on row bitmasks.

The unit of work is one row operation: an edge vector tried at one top row.
They all cost about the same, so the work is cut into tasks of nearly equal
cost in one pass: lay the row operations end to end and cut at every
multiple of total / tasks. A cut can fall inside a vector's rows, so a task
is a few pieces, each a vector and a range of its top rows.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator
from itertools import accumulate, pairwise, takewhile
from typing import TYPE_CHECKING

from day03_grid import columns_by_row, extent
from day03_parallel import Tasks, default_processes

if TYPE_CHECKING:
    from day03 import Trees
    from day03_grid import Columns

type Vector = tuple[int, int]
type Piece = tuple[Vector, range]  # an edge vector, and the top rows to try it at
type Task = list[Piece]

TASKS_PER_WORKER = 3
"""Tasks per worker process: a worker that finishes early picks up another
task, instead of waiting while a second round runs on part of the cores."""


def part2_dense(trees: Trees) -> int:
    """Try every edge vector, checking all positions at once with bitmasks.

    O(n^3) operations on n-bit ints for an n x n map, whatever the number of
    trees. The tasks run on day03_parallel's default worker count.
    """
    columns = columns_by_row(wider_than_tall(trees))
    height, width = extent(columns)
    masks = row_bitmasks(columns, height)
    tasks_wanted = max(1, default_processes()) * TASKS_PER_WORKER
    return (
        plan_tasks(height, width, tasks_wanted)
        .par.map(lambda task: squares_in_task(masks, task))
        .sum()
    )


def wider_than_tall(trees: Trees) -> Trees:
    """The trees, transposed if their map is taller than it is wide, which
    leaves the count of squares unchanged.

    Rows are tried one at a time, but a row's columns are all handled at
    once as the bits of one int, so fewer, longer rows are cheaper.
    """
    height, width = extent(columns_by_row(trees))
    return trees if height <= width else {(c, r) for r, c in trees}


def plan_tasks(height: int, width: int, tasks_wanted: int) -> Tasks[Task]:
    """Every row operation, cut into `tasks_wanted` tasks of nearly equal cost.

    The row operations, in order, are each vector of edge_vectors at each of
    its top rows 0 .. height - (dr + dc) - 1. Cuts fall at the multiples of
    total / tasks_wanted, not at target past the previous cut, so rounding to
    whole rows never adds up: no task is more than one row operation off.
    With fewer row operations than `tasks_wanted`, there is one task per row
    operation, so fewer tasks than wanted.
    """
    vectors = list(edge_vectors(height, width))
    starts = [0, *accumulate(height - dr - dc for dr, dc in vectors)]
    total = starts[-1]
    n = min(tasks_wanted, total)
    # With n <= total the integer cuts are strictly increasing: no empty task.
    cuts = [k * total // n for k in range(n + 1)] if n else []
    return Tasks(
        pieces_between(vectors, starts, lo, hi) for lo, hi in pairwise(cuts)
    )


def pieces_between(
    vectors: list[Vector], starts: list[int], lo: int, hi: int
) -> Task:
    """The row operations numbered lo .. hi - 1 on the number line where vector
    i holds the numbers starts[i] .. starts[i + 1] - 1, as pieces."""
    first = bisect_right(starts, lo) - 1
    overlaps = (
        (vectors[i], range(max(lo, starts[i]), min(hi, starts[i + 1])), starts[i])
        for i in takewhile(lambda i: starts[i] < hi, range(first, len(vectors)))
    )
    return [
        (vector, range(numbers.start - start, numbers.stop - start))
        for vector, numbers, start in overlaps
        if numbers
    ]


def squares_in_task(masks: list[int], task: Task) -> int:
    """The squares whose right-and-down edge is one of the task's vectors, with
    its top corner on one of that vector's rows."""
    return sum(
        corners_at(masks, r, dr, dc).bit_count()
        for (dr, dc), rows in task
        for r in rows
    )


def row_bitmasks(columns: Columns, height: int) -> list[int]:
    """For each row from 0 to height - 1, an int with bit c set when (row, c)
    is a tree."""
    # Each column appears once, so adding the bits is the same as or-ing them.
    return [sum(1 << c for c in columns.get(r, ())) for r in range(height)]


def corners_at(masks: list[int], r: int, dr: int, dc: int) -> int:
    """An int with bit c set when all four corners of the square on the edge
    (r, c) -> (r + dr, c + dc) are trees."""
    return (
        masks[r]
        & read_from(masks[r + dr], dc)
        & read_from(masks[r + dc], -dr)
        & read_from(masks[r + dr + dc], dc - dr)
    )


def read_from(mask: int, offset: int) -> int:
    """`mask` read from `offset` columns over: bit c of the result is bit
    c + offset of `mask`."""
    return mask >> offset if offset >= 0 else mask << -offset


def edge_vectors(height: int, width: int) -> Iterator[tuple[int, int]]:
    """Every right-and-down edge (dr, dc) of a square that fits the map: the
    square spans dr + dc rows and dr + dc columns."""
    for dr in range(min(height, width)):
        for dc in range(1, min(height, width) - dr):
            yield dr, dc


def dense_row_ops(height: int, width: int) -> int:
    """How many row operations part2_dense does: each of the s edge vectors
    with dr + dc = s is tried at each of the height - s top rows."""
    return sum(s * (height - s) for s in range(1, min(height, width)))
