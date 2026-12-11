"""Day 3 part 2, sparse: try every pair of trees as a square's edge."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

from day03_grid import columns_by_row
from day03_parallel import sum_over_tasks

if TYPE_CHECKING:
    from day03 import Trees
    from day03_grid import Columns


class SparseData(NamedTuple):
    """What `squares_from_row` reads: the trees, by position and by row."""

    trees: Trees  # to look up a square's far corners
    columns: Columns  # the same trees, by row
    rows: list[int]  # the rows that hold trees, top to bottom


def part2_sparse(trees: Trees, processes: int = 1) -> int:
    """Try every pair of trees as the square's right-and-down edge.

    O(T^2) in the number of trees T, whatever the size of the map. With
    processes > 1, the rows are shared out among worker processes.
    """
    data, rows = data_and_rows(trees)
    return sum_over_tasks(squares_from_row, data, rows, processes)


def data_and_rows(trees: Trees) -> tuple[SparseData, list[int]]:
    """The data for `squares_from_row`, and its tasks: every row that holds trees."""
    columns = columns_by_row(trees)
    rows = sorted(columns)
    return SparseData(trees, columns, rows), rows


def squares_from_row(data: SparseData, row: int) -> int:
    """The squares whose right-and-down edge starts in `row`."""
    trees = data.trees
    return sum(
        far_corners_have_trees(trees, r, c, dr, dc)
        for r, c, dr, dc in right_and_down_pairs_from_row(data, row)
    )


def right_and_down_pairs_from_row(
    data: SparseData, r: int
) -> Iterator[tuple[int, int, int, int]]:
    """Every (r, c, dr, dc): a tree at (r, c), in row r, and another at
    (r + dr, c + dc) with dc > 0 and dr >= 0, i.e. strictly right and level or
    below.

    Only rows that hold trees are visited, so empty space costs nothing.
    """
    starts = data.columns[r]
    for r2 in data.rows[bisect_left(data.rows, r) :]:
        ends = data.columns[r2]
        for c in starts:
            for c2 in ends:
                if c2 > c:
                    yield r, c, r2 - r, c2 - c


def far_corners_have_trees(trees: Trees, r: int, c: int, dr: int, dc: int) -> bool:
    """Whether the square on the edge (r, c) -> (r + dr, c + dc) has trees
    at its other two corners."""
    return {(r + dc, c - dr), (r + dr + dc, c + dc - dr)} <= trees


def sparse_pairs(tree_count: int) -> float:
    """About how many pairs part2_sparse keeps and tests for far corners: a
    quarter of the ordered pairs point right and level or below.

    It looks at about twice that many to find them; the fitted cost per pair
    absorbs that.
    """
    return tree_count**2 / 4
