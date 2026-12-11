"""Day 3 part 2, row by row: each anchor row with its own solver.

Every solver can count exactly the squares anchored at one row (the row of
the top corner, see day03_pairs) while reading the whole map, so a map can
be solved with sparse on some rows, dense on others and complement on the
rest, and the counts add up. day03.py's cost model picks the solver of each
row; this module runs the choice.

The work is cut into tasks by day03_cuts, as day03_dense's is, with each
row a segment of its predicted cost. A sparse or complement row is one
indivisible unit, so a cut snaps to its nearer end; a dense row is one unit
per edge vector, so a cut can fall between two of its vectors.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple

from day03_complement import squares_from_row
from day03_cuts import Cut, Segment as Span, pieces_between, plan_cuts
from day03_dense import corners_at, row_bitmasks
from day03_grid import columns_by_row, extent
from day03_pairs import Marked, full_squares, marked
from day03_parallel import default_processes

if TYPE_CHECKING:
    from day03 import Trees

type Solver = Literal["sparse", "dense", "complement"]
type Vector = tuple[int, int]

TASKS_PER_WORKER = 3
"""As in day03_dense: a worker that finishes early picks up another task."""


class Segment(NamedTuple):
    """One anchor row's work on the number line."""

    row: int
    solver: Solver
    units: int  # 1 for sparse and complement, the edge vectors for dense
    cost: float  # predicted, in any unit, the same for all segments


class Piece(NamedTuple):
    """Part of a segment: its whole row, or for dense, some of its vectors."""

    row: int
    solver: Solver
    units: range  # vector numbers for dense, range(1) otherwise


class Maps(NamedTuple):
    """What the workers read, each built only if some row needs it."""

    trees: Marked | None  # sparse
    holes: Marked | None  # complement, holes from the first complement row down
    masks: list[int]  # dense
    vectors: list[Vector]  # dense, by span: a row uses a prefix of them
    height: int
    width: int


def part2_rows(trees: Trees, solvers: Sequence[Solver], costs: Sequence[float]) -> int:
    """Count the squares, anchor row r by solvers[r], `costs[r]` its predicted
    cost, as tasks on day03_parallel's default worker count.

    solvers and costs cover the map's rows, 0 to height - 1.
    """
    maps = build_maps(trees, solvers)
    height, width = maps.height, maps.width
    segments = row_segments(solvers, costs, height, width)
    spans = [(s.units, s.cost) for s in segments]
    tasks_wanted = max(1, default_processes()) * TASKS_PER_WORKER
    return (
        plan_cuts(spans, tasks_wanted)
        .par.map(lambda cut: squares_in_task(maps, task_at(segments, spans, cut)))
        .sum()
    )


def build_maps(trees: Trees, solvers: Sequence[Solver]) -> Maps:
    columns = columns_by_row(trees)
    height, width = extent(columns)
    first_complement = next(
        (r for r, s in enumerate(solvers) if s == "complement"), None
    )
    holes = None
    if first_complement is not None:
        # Every lookup from anchor row r reads rows r and below only.
        cells = {
            (r, c) for r in range(first_complement, height) for c in range(width)
        } - trees
        holes = marked(cells, height, width)
    dense = "dense" in solvers
    return Maps(
        marked(trees, height, width) if "sparse" in solvers else None,
        holes,
        row_bitmasks(columns, height) if dense else [],
        vectors_by_span(height, width) if dense else [],
        height,
        width,
    )


def vectors_by_span(height: int, width: int) -> list[Vector]:
    """Every right-and-down edge (dr, dc) of a square that fits the map, by
    span s = dr + dc: anchor row r uses the first dense_vectors_at(r) of them."""
    return [(dr, s - dr) for s in range(1, min(height, width)) for dr in range(s)]


def dense_vectors_at(row: int, height: int, width: int) -> int:
    """The edge vectors of squares anchored at `row` that fit the map: s of
    each span s, while the span leaves the map's rows and columns."""
    m = max(0, min(height - row, width) - 1)
    return m * (m + 1) // 2


def row_segments(
    solvers: Sequence[Solver], costs: Sequence[float], height: int, width: int
) -> list[Segment]:
    """The rows as segments, top to bottom, leaving out the dense rows too
    low for any square."""
    segments = [
        Segment(
            r,
            solver,
            dense_vectors_at(r, height, width) if solver == "dense" else 1,
            cost,
        )
        for r, (solver, cost) in enumerate(zip(solvers, costs, strict=True))
    ]
    return [s for s in segments if s.units]


def task_at(segments: list[Segment], spans: list[Span], cut: Cut) -> list[Piece]:
    """The units between the cut's two positions, as pieces of their rows."""
    return [
        Piece(segments[i].row, segments[i].solver, units)
        for i, units in pieces_between(spans, *cut)
    ]


def squares_in_task(maps: Maps, pieces: list[Piece]) -> int:
    return sum(squares_in_piece(maps, piece) for piece in pieces)


def squares_in_piece(maps: Maps, piece: Piece) -> int:
    """The squares anchored at the piece's row, by its solver: for dense,
    only those whose right-and-down edge is one of the piece's vectors."""
    row = piece.row
    match piece.solver:
        case "sparse":
            assert maps.trees is not None
            return full_squares(maps.trees, row)
        case "complement":
            assert maps.holes is not None
            return squares_from_row(maps.holes, row)
        case "dense":
            # The innermost loop: a slice and a local, as in part2_dense;
            # indexing maps.vectors per vector made it 35% slower.
            masks = maps.masks
            vectors = maps.vectors[piece.units.start : piece.units.stop]
            return sum(corners_at(masks, row, dr, dc).bit_count() for dr, dc in vectors)
