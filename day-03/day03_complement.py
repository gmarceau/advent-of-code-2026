"""Day 3 part 2, complement: for nearly full maps, count the squares that the
holes spoil.

A hole is a cell of the map's extent, h x w from row and column 0, with no
tree. The squares with four trees are all the squares that fit the map less
those with at least one hole corner. Anchored at a row (see day03_pairs):

    squares = fitting - (N1 + N2 + N3 + N4)

with N_k the squares with exactly k hole corners. Summing, over the holes,
the squares each is a corner of counts every square k times, so

    N1 + N2 + N3 + N4 = corners - (N2 + 2 N3 + 3 N4)

and only the squares with two holes or more need pairs of holes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from day03_grid import columns_by_row, extent
from day03_pairs import (
    Marked,
    corner_count,
    fitting_squares,
    marked,
    squares_by_marked_corners,
)
from day03_parallel import Tasks

if TYPE_CHECKING:
    from day03 import Trees


def part2_complement(trees: Trees) -> int:
    """Count the squares from the holes, with day03_pairs' engine, the holes
    marked.

    O(e^2) in the number of holes e, plus O(e h) for an h-row map. Every row
    of the map runs as a task on day03_parallel's default worker count.
    """
    m = holes(trees)
    return Tasks(range(m.height)).par.map(lambda row: squares_from_row(m, row)).sum()


def holes(trees: Trees) -> Marked:
    """The holes of the trees' extent, marked."""
    height, width = extent(columns_by_row(trees))
    cells = {(r, c) for r in range(height) for c in range(width)} - trees
    return marked(cells, height, width)


def squares_from_row(m: Marked, row: int) -> int:
    """The squares anchored at `row` with no hole corner, `m` marking the holes."""
    with_two_or_more = squares_by_marked_corners(m, row)
    with_any = corner_count(m, row) - sum((k - 1) * n for k, n in with_two_or_more.items())
    return fitting_squares(m.height, m.width, row) - with_any


def hole_count(tree_count: int, height: int, width: int) -> int:
    """The holes of an h x w map that holds `tree_count` trees."""
    return height * width - tree_count


def complement_squares_found(hole_count: int, height: int, width: int) -> float:
    """About how many squares pair_squares yields, fitting or not, for
    `hole_count` holes scattered over an h x w map: the pairs of holes times
    how many squares a pair finds on average.

    That average depends on the map's shape: a hole finds its partners for
    B and L below it, so tall maps give more. Measured on random maps from
    8:1 wide to 1:8 tall, it rises from 1.19 to 2.41 (1.93 when square), and
    the quadratic in the rows' share of the perimeter, t = h / (h + w),
    fits those within 1.5%.
    """
    t = height / (height + width) if height + width else 0.5
    per_pair = 0.913 + 2.442 * t - 0.846 * t * t
    return hole_count * (hole_count - 1) / 2 * per_pair


def complement_hole_rows(hole_count: int, height: int) -> int:
    """About how many (hole, anchor row) steps corner_count takes over the
    whole map: each hole is visited from every anchor row at or above it,
    h / 2 rows on average, and costs O(h) once more from its own row."""
    return hole_count * height
