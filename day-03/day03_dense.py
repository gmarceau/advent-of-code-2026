"""Day 3 part 2, dense: try every edge vector on row bitmasks.

The unit of work is one row operation: an edge vector tried at one top row.
They all cost about the same, so each vector is a segment for day03_cuts,
one unit and one unit of cost per top row, and a piece of a task is a
vector and a range of its top rows.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

from day03_cuts import Cut, Segment, pieces_between, plan_cuts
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
    trees. Fewer, longer rows are cheaper, but the map is solved as given:
    day03.part2 transposes it first when the cost model says so. The tasks
    run on day03_parallel's default worker count.
    """
    columns = columns_by_row(trees)
    height, width = extent(columns)
    masks = row_bitmasks(columns, height)
    vectors = list(edge_vectors(height, width))
    segments = vector_segments(vectors, height)
    tasks_wanted = max(1, default_processes()) * TASKS_PER_WORKER
    # Only the (lo, hi) pairs are sent per partition; masks, vectors and
    # segments travel with the closure, which .par ships once per process.
    return (
        plan_cuts(segments, tasks_wanted)
        .par.map(lambda cut: squares_in_task(masks, task_at(vectors, segments, cut)))
        .sum()
    )


def plan_tasks(height: int, width: int, tasks_wanted: int) -> list[Task]:
    """Every row operation, cut into `tasks_wanted` tasks of nearly equal cost,
    each expanded into its pieces, as part2_dense's workers see them."""
    vectors = list(edge_vectors(height, width))
    segments = vector_segments(vectors, height)
    cuts = plan_cuts(segments, tasks_wanted)
    return [task_at(vectors, segments, cut) for cut in cuts]


def vector_segments(vectors: list[Vector], height: int) -> list[Segment]:
    """Each vector as a segment: one unit per top row 0 .. height - (dr + dc) - 1,
    each costing one."""
    return [(height - dr - dc, height - dr - dc) for dr, dc in vectors]


def task_at(vectors: list[Vector], segments: list[Segment], cut: Cut) -> Task:
    """The row operations between the cut's two positions, as pieces."""
    return [(vectors[i], rows) for i, rows in pieces_between(segments, *cut)]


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
