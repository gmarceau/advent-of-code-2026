"""Day 3 part 2, dense: try every edge vector on row bitmasks."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

from day03_grid import columns_by_row, extent
from day03_parallel import sum_over_tasks

if TYPE_CHECKING:
    from day03 import Trees
    from day03_grid import Columns


def part2_dense(trees: Trees, processes: int = 1) -> int:
    """Try every edge vector, checking all positions at once with bitmasks.

    O(n^3) operations on n-bit ints for an n x n map, whatever the number of
    trees. With processes > 1, the vectors are shared out among worker
    processes.
    """
    masks, vectors = masks_and_vectors(trees)
    return sum_over_tasks(squares_with_edge, masks, vectors, processes)


def masks_and_vectors(trees: Trees) -> tuple[list[int], list[tuple[int, int]]]:
    """The data for `squares_with_edge`, which is the map as row bitmasks, and its tasks:
    every edge vector that fits the map."""
    columns = columns_by_row(trees)
    height, width = extent(columns)
    return row_bitmasks(columns, height), list(edge_vectors(height, width))


def squares_with_edge(masks: list[int], vector: tuple[int, int]) -> int:
    """The squares whose right-and-down edge is `vector`, anywhere on the map."""
    dr, dc = vector
    return sum(
        corners_at(masks, r, dr, dc).bit_count()
        for r in range(len(masks) - dr - dc)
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
