"""Day 3 part 2's pair engine: the squares that pairs of marked cells fix.

Both part 2 solvers that look at cells rather than at whole rows run on it:
day03_sparse marks the trees and counts the squares with four marked corners,
day03_complement marks the holes (the cells of the map with no tree) and
counts the squares with at least one.

Everything is counted by anchor row, so that a caller can mix solvers row by
row: a square is anchored at the row of its top corner, and a whole-map count
is the sum over the rows.

A square's corners, walking clockwise from the top one, are

    top    T = (r, c)
    right  R = (r + a, c + b)
    bottom B = (r + a + b, c + b - a)
    left   L = (r + b, c - a)

for an edge vector u = T -> R = (a, b) with a >= 0 and b >= 1, the one edge
that points strictly right and level or below (see the note in day03.py).
Each corner sits on its own side of the square's bounding box, rows r to
r + s and columns c - a to c + b, where s = a + b is the span. Anchored at a
given row r, a square is its (c, a, b).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, NamedTuple

from triefocals import group_by, map_values

from day03_grid import columns_by_row

if TYPE_CHECKING:
    from immutables import Map

    from day03 import Trees
    from day03_grid import Columns

type Square = tuple[int, int, int]  # (c, a, b) of a square anchored at a known row
type Lines = Map[int, list[int]]  # a line's number -> the rows of its marked cells, sorted

PAIRS_TO_CORNERS = {1: 2, 3: 3, 6: 4}
"""k marked corners make C(k, 2) pairs of them, so a square that k pairs
found has this many marked corners."""


class Marked(NamedTuple):
    """The marked cells of an h x w map, indexed by every line that a pair of
    a square's corners can share."""

    cells: Trees
    columns: Columns  # row -> the columns of its marked cells
    rows: list[int]  # the rows that hold marked cells, top to bottom
    by_column: Lines  # column c -> rows
    by_antidiagonal: Lines  # r + c -> rows
    height: int
    width: int


def marked(cells: Trees, height: int, width: int) -> Marked:
    """`cells`, marked on an h x w map that holds them all."""
    columns = columns_by_row(cells)
    return Marked(
        cells,
        columns,
        sorted(columns),
        rows_by_line(cells, lambda r, c: c),
        rows_by_line(cells, lambda r, c: r + c),
        height,
        width,
    )


def rows_by_line(cells: Trees, line: Callable[[int, int], int]) -> Lines:
    """The sorted rows of the cells on each line, `line(r, c)` naming a cell's line."""
    groups = group_by(cells, lambda cell: line(*cell))
    return map_values(groups, lambda line_cells: sorted(r for r, _ in line_cells))


def full_squares(m: Marked, row: int) -> int:
    """The squares anchored at `row` with all four corners marked.

    The fast path for the sparse solver: every pair of marked cells as T -> R,
    T in `row`, and a look at the other two corners. Only rows that hold
    marked cells are visited, so empty space costs nothing.
    """
    cells = m.cells
    return sum(
        {(r + b, c - a), (r + a + b, c + b - a)} <= cells
        for r, c, a, b in right_and_down_pairs_from_row(m, row)
    )


def right_and_down_pairs_from_row(m: Marked, r: int) -> Iterator[tuple[int, int, int, int]]:
    """Every (r, c, a, b): a marked cell at (r, c), in row r, and another at
    (r + a, c + b) with b > 0 and a >= 0, i.e. strictly right and level or
    below."""
    starts = m.columns.get(r, ())
    for r2 in m.rows[bisect_left(m.rows, r) :]:
        ends = m.columns[r2]
        for c in starts:
            for c2 in ends:
                if c2 > c:
                    yield r, c, r2 - r, c2 - c


def squares_by_marked_corners(m: Marked, row: int) -> Counter[int]:
    """k -> how many squares anchored at `row` that fit the map have exactly k
    marked corners, for k = 2, 3, 4 (missing when there are none).

    pair_squares finds a square once per pair of its marked corners, so
    C(k, 2) times. Counted with collections.Counter, whose C loop is several
    times faster here than triefocals' count_by, which calls back into
    Python per square and builds an immutable Map: this is the complement
    solver's innermost loop.
    """
    pairs_found = Counter(pair_squares(m, row))
    return Counter(PAIRS_TO_CORNERS[n] for n in pairs_found.values())


def pair_squares(m: Marked, r: int) -> Iterator[Square]:
    """Each square anchored at row r that fits the map, once per pair of its
    marked corners.

    Two corners in known roles fix the square, and the pair's first corner,
    in the order T, R, B, L, finds its partner: T anywhere at or below row r
    (as R, B or L), R in its column below it (as B) or on its antidiagonal
    (as L), and B on its antidiagonal (as L).
    """
    for square in pairs_from_top(m, r):
        if fits(m, r, square):
            yield square
    for square in pairs_from_right(m, r):
        if fits(m, r, square):
            yield square
    for square in pairs_from_bottom(m, r):
        if fits(m, r, square):
            yield square


def fits(m: Marked, r: int, square: Square) -> bool:
    """Whether the square anchored at row r lies inside the map."""
    c, a, b = square
    return r + a + b < m.height and c - a >= 0 and c + b < m.width


def pairs_from_top(m: Marked, r: int) -> Iterator[Square]:
    """The squares with a marked T = (r, c) and a marked R, B or L."""
    starts = m.columns.get(r, ())
    for r2 in m.rows[bisect_left(m.rows, r) :]:
        dr = r2 - r
        for c in starts:
            for c2 in m.columns[r2]:
                dc = c2 - c
                if dc >= 1:  # (r2, c2) as R
                    yield c, dr, dc
                if (dr + dc) % 2 == 0 and dr >= dc and dr + dc >= 2:  # as B
                    yield c, (dr - dc) // 2, (dr + dc) // 2
                if dr >= 1 and dc <= 0:  # as L
                    yield c, -dc, dr


def pairs_from_right(m: Marked, r: int) -> Iterator[Square]:
    """The squares with a marked R = (r + a, c + b) and a marked B or L."""
    for rr in m.rows[bisect_left(m.rows, r) :]:
        a = rr - r
        for cr in m.columns[rr]:
            # B = (rr + b, cr - a), in R's column less a, below R
            below = m.by_column.get(cr - a, [])
            for rb in below[bisect_right(below, rr) :]:
                b = rb - rr
                yield cr - b, a, b
            # L = (r + b, cr - a - b), on the antidiagonal r + cr - a, below row r
            diagonal = m.by_antidiagonal.get(r + cr - a, [])
            for rl in diagonal[bisect_right(diagonal, r) :]:
                b = rl - r
                yield cr - b, a, b


def pairs_from_bottom(m: Marked, r: int) -> Iterator[Square]:
    """The squares with a marked B = (r + s, c + b - a) and a marked L."""
    for rb in m.rows[bisect_right(m.rows, r) :]:
        s = rb - r
        for cb in m.columns[rb]:
            # L = (r + b, cb - b), on the antidiagonal r + cb, rows r + 1 to rb
            diagonal = m.by_antidiagonal.get(r + cb, [])
            for rl in diagonal[bisect_right(diagonal, r) : bisect_right(diagonal, rb)]:
                b = rl - r
                a = s - b
                yield cb - b + a, a, b


def corner_count(m: Marked, row: int) -> int:
    """The marked corners of all the squares anchored at `row` that fit the
    map, i.e. the sum over marked cells of the squares they are a corner of.

    O(1) per marked cell in or below `row`, and O(h) more for one in `row`.
    """
    r, h, w = row, m.height, m.width
    total = 0
    for p in m.rows[bisect_left(m.rows, r) :]:
        d = p - r
        for pc in m.columns[p]:
            # as R: a = d, b from 1 up to the column and the rows below
            total += interval(d + 1, min(pc, h - 1 - r))  # over s = a + b
            if d == 0:  # as T: (c, a) = (pc, a) for every span and a
                total += sum(
                    interval(max(0, pc - (w - 1 - s)), min(s - 1, pc))
                    for s in range(1, h - r)
                )
            else:
                # as B: s = d, the left column c - a = pc - s + a in [0, w - 1 - s]
                total += interval(max(0, d - pc), min(d - 1, w - 1 - pc))
                # as L: b = d, left column pc, s = a + b from d up
                total += interval(d, min(w - 1 - pc, h - 1 - r))
    return total


def interval(lo: int, hi: int) -> int:
    """How many integers lie in [lo, hi]."""
    return max(0, hi - lo + 1)


def fitting_squares(height: int, width: int, row: int) -> int:
    """The squares anchored at `row` that fit an h x w map: s of each span s
    (one per a), at w - s columns, while the span leaves the map's rows."""
    return sum(s * (width - s) for s in range(1, min(height - row, width)))
