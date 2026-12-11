"""Day 3 part 2 with NumPy: the map as a boolean array, and for each edge
vector, its four corners as four shifted views ANDed together.

That is a convolution with a four-point kernel, multiply-add replaced by
AND. NumPy runs each AND and count over the whole map in compiled SIMD
loops, so Python only loops over the edge vectors, about n^2 / 2 of them.

Deskewing the rotated squares is not needed: a vector's corners are fixed
offsets, so plain slices line them up. Deskewing all of a span's vectors at
once with strided 3-D views was tried: faster at 141 x 141 (25 ms against
42 ms), but twice as slow at 300 x 300, and its temporaries take gigabytes
at 740 x 740.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from day03_grid import columns_by_row, extent

if TYPE_CHECKING:
    from day03 import Trees

type Grid = npt.NDArray[np.bool_]


def part2_numpy(trees: Trees) -> int:
    """Count the squares at any rotation: every right-and-down edge vector,
    at every top corner at once, on the map made wider than tall."""
    grid = wider_than_tall(as_grid(trees))
    height, width = grid.shape
    return sum(
        squares_with_edge(grid, dr, span - dr)
        for span in range(1, min(height, width))
        for dr in range(span)
    )


def wider_than_tall(grid: Grid) -> Grid:
    """The grid, transposed if it is taller than wide, which leaves the count
    of squares unchanged.

    NumPy stores a row's cells next to each other and steps through a slice
    row by row, so fewer, longer rows are cheaper: 400 x 100 took 1.8x as
    long as 100 x 400.
    """
    height, width = grid.shape
    return grid if height <= width else np.ascontiguousarray(grid.T)


def numpy_cells(height: int, width: int) -> int:
    """How many top corners part2_numpy tests: each of the s edge vectors with
    dr + dc = s, at each of (height - s) x (width - s) top corners."""
    return sum(s * (height - s) * (width - s) for s in range(1, min(height, width)))


def as_grid(trees: Trees) -> Grid:
    """The smallest map that holds the trees, counting from row 0 and column
    0, True where a tree is."""
    height, width = extent(columns_by_row(trees))
    grid = np.zeros((height, width), dtype=np.bool_)
    if trees:
        rows, columns = zip(*trees)
        grid[list(rows), list(columns)] = True
    return grid


def squares_with_edge(grid: Grid, dr: int, dc: int) -> int:
    """The squares whose right-and-down edge is (r, c) -> (r + dr, c + dc).

    Their other corners are (r + dc, c - dr) and (r + dr + dc, c + dc - dr)
    (see day03.py). The top corners whose squares fit the map are r in
    0 .. height - s - 1 and c in dr .. dr + width - s - 1, s = dr + dc; each
    slice is one corner, read at all of them.
    """
    height, width = grid.shape
    s = dr + dc
    rows, cols = height - s, width - s
    top = grid[0:rows, dr : dr + cols]  # (r, c)
    right = grid[dr : dr + rows, s : s + cols]  # (r + dr, c + dc)
    left = grid[dc : dc + rows, 0:cols]  # (r + dc, c - dr)
    bottom = grid[s : s + rows, dc : dc + cols]  # (r + s, c + dc - dr)
    return int(np.count_nonzero(top & right & left & bottom))
